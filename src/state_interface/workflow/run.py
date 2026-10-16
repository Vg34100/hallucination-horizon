"""Matched-state cells and closed-loop episodes for ``workflow_env/v1`` (``wf_runner/v1``).

The design mirrors rollout v1 (docs/rollout_v1/EXPERIMENT_SPEC.md §3):

* **Pools.** Each observation (start state, serializer, current state) has a pool of independently
  seeded samples, refilled ``refill`` at a time in one batch. Seed of sample i:
  ``sha256("{seed}|wf|{model}|{start}|{serializer}|{state}|{i}")[:8] & 0x7FFFFFFF``.
* **Single-step matched-state data** are the first ``samples_per_cell`` pool samples at each start
  state.
* **Episodes** consume pool samples in order (episode 0, then 1, ...). The agent is memoryless: each
  step is a fresh single-turn prompt with the full current state.
* **Rules** (``wf_episode_rules/v1``): a legal action is applied deterministically. An illegal action or
  a parse failure consumes a step and changes nothing. Reaching the goal ends the episode as a success;
  reaching the step cap ``2*d0 + 4`` ends it as a failure. Entering a dead end (goal unreachable) is
  recorded but does not end the episode.
* **Resume.** ``samples.jsonl`` is append-only. Re-running replays every stored sample and generates
  only missing pool blocks. Episode records are recomputed deterministically from the samples.

Agents are callables ``(state, serializer_id, prompt_text, seeds) -> list[(raw_output, metadata)]``.
``hf_agent`` wraps the frozen Hugging Face batched sampler, and the ``fake_*`` agents test the pipeline.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from state_interface.workflow.env import WorkflowState, apply, distances, ground_truth, is_legal
from state_interface.workflow.render import INTERFACES, LEGACY_IDENTITY_INTERFACES, PARSER_ID, parse_final

RUNNER_VERSION = "wf_runner/v1"
RULES_VERSION = "wf_episode_rules/v1"
Agent = Callable[[WorkflowState, str, str, list[int]], list[tuple[str | None, dict[str, Any]]]]


def pool_seed(seed: int, model_id: str, start_id: str, serializer: str, state_id: str, i: int) -> int:
    key = f"{seed}|wf|{model_id}|{start_id}|{serializer}|{state_id}|{i}".encode()
    return int(hashlib.sha256(key).hexdigest()[:8], 16) & 0x7FFFFFFF


def classify(s: WorkflowState, action: str | None) -> str:
    """Decision-quality category: optimal / suboptimal / dead_end / illegal / parse_failure."""
    if action is None:
        return "parse_failure"
    if not is_legal(s, action):
        return "illegal"
    gt = ground_truth(s)
    if action in gt.optimal_actions:
        return "optimal"
    return "dead_end" if action in gt.dead_end_actions else "suboptimal"


# -------------------------------------------------------------------------------- agents --
def fake_oracle(epsilon: float = 0.2, parse_fail: float = 0.0, per_serializer_bias: dict[str, float] | None = None) -> Agent:
    """Optimal action with probability 1 - eps' (eps' = epsilon + per-serializer bias), otherwise a uniform
    catalogue action (possibly illegal). Deterministic given the seed."""
    from state_interface.workflow.env import all_actions  # noqa: PLC0415

    def agent(s, ser, text, seeds):
        out = []
        for sd in seeds:
            r = random.Random(sd)
            if r.random() < parse_fail:
                out.append(("I am not sure.", {"fake": True}))
                continue
            eps = epsilon + (per_serializer_bias or {}).get(ser, 0.0)
            gt = ground_truth(s)
            a = r.choice(list(gt.optimal_actions)) if (gt.optimal_actions and r.random() >= eps) else r.choice(all_actions(s))
            out.append((f"Reasoning omitted.\nFINAL: {a}", {"fake": True}))
        return out
    return agent


def fake_first_legal() -> Agent:
    from state_interface.workflow.env import legal_actions  # noqa: PLC0415

    return lambda s, ser, text, seeds: [(f"FINAL: {legal_actions(s)[0]}", {"fake": True}) for _ in seeds]


def hf_agent(spec: Any) -> tuple[Agent, Any]:
    """The frozen per-row-seeded batched HF sampler (same decoding path as POC v2). Returns (agent, provider)."""
    from state_interface.models.huggingface import HuggingFaceProvider  # noqa: PLC0415

    prov = HuggingFaceProvider(spec)
    prov.preflight()

    def agent(s, ser, text, seeds):
        res = prov.generate_batch(text, seeds)
        return [(r.raw_output, {"error": r.error, **(r.metadata or {})}) for r in res]
    return agent, prov


# -------------------------------------------------------------------------------- runner --
@dataclass(frozen=True)
class RunConfig:
    name: str
    bank_path: str
    serializers: tuple[str, ...]
    samples_per_cell: int
    episodes_per_cell: int
    seed: int
    model_id: str
    refill: int = 5
    cap_mult: int = 2
    cap_offset: int = 4
    n_states: int | None = None
    interface: str = "wf1"  # serializer/prompt version (render.INTERFACES); wf1 identities are unchanged
    generation: tuple[tuple[str, Any], ...] | None = None  # decoding settings; part of the identity from wf3 on

    def identity(self, bank_sha: str) -> dict[str, Any]:
        ident = self._identity(bank_sha)
        if self.interface not in LEGACY_IDENTITY_INTERFACES:
            if self.generation is None:
                raise ValueError(f"interface {self.interface} requires generation settings in the run identity")
            ident["generation"] = dict(self.generation)
        return ident

    def _identity(self, bank_sha: str) -> dict[str, Any]:
        return {"runner": RUNNER_VERSION, "rules": RULES_VERSION, "template": INTERFACES[self.interface]["template"],
                "parser": PARSER_ID, "serializers": [f"{s}@{self.interface}" for s in self.serializers],
                "bank_sha256": bank_sha, "seed": self.seed,
                "model_id": self.model_id, "samples_per_cell": self.samples_per_cell,
                "episodes_per_cell": self.episodes_per_cell, "refill": self.refill,
                "cap": [self.cap_mult, self.cap_offset], "n_states": self.n_states}


class Pools:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.store: dict[tuple, dict[int, dict[str, Any]]] = {}
        if path.exists():
            for line in path.read_text().splitlines():
                r = json.loads(line)
                self.store.setdefault(tuple(r["pool_key"]), {})[r["index"]] = r

    def get(self, key: tuple, i: int, refill: int, make: Callable[[list[int]], list[dict[str, Any]]]) -> dict[str, Any]:
        pool = self.store.setdefault(key, {})
        if i not in pool:
            lo = (i // refill) * refill
            missing = [j for j in range(lo, lo + refill) if j not in pool]
            with self.path.open("a") as f:
                for rec in make(missing):
                    pool[rec["index"]] = rec
                    f.write(json.dumps(rec) + "\n")
        return pool[i]


def run(cfg: RunConfig, agent: Agent, out_root: str | Path, provider_meta: Callable[[], dict] | None = None) -> Path:
    bank_bytes = Path(cfg.bank_path).read_bytes()
    bank_sha = hashlib.sha256(bank_bytes).hexdigest()
    ident = cfg.identity(bank_sha)
    ihash = hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()
    out = Path(out_root) / f"{cfg.name}-{ihash[:10]}"
    out.mkdir(parents=True, exist_ok=True)
    cfg_path = out / "config.json"
    if cfg_path.exists():
        if json.loads(cfg_path.read_text())["identity_hash"] != ihash:
            raise RuntimeError("run directory identity mismatch")
    else:
        cfg_path.write_text(json.dumps({"identity": ident, "identity_hash": ihash, "config": cfg.__dict__}, indent=2, default=list))
    records = [json.loads(l) for l in bank_bytes.decode().splitlines() if l.strip()][: cfg.n_states]
    pools = Pools(out / "samples.jsonl")
    t0 = time.time()

    def maker(start_id, ser, s: WorkflowState):
        def make(idx: list[int]) -> list[dict[str, Any]]:
            text = INTERFACES[cfg.interface]["prompt"](s, ser)
            seeds = [pool_seed(cfg.seed, cfg.model_id, start_id, ser, s.state_id(), i) for i in idx]
            outs = agent(s, ser, text, seeds)
            recs = []
            for i, sd, (raw, meta) in zip(idx, seeds, outs):
                if meta.get("error"):
                    raise RuntimeError(f"provider error: {meta['error']}")  # not a model outcome; resume replays
                act, why = parse_final(raw, s)
                recs.append({"pool_key": [start_id, ser, s.state_id()], "index": i, "seed": sd,
                             "state": s.to_dict(), "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
                             "raw_output": raw, "parsed_action": act, "parse_failure_reason": why,
                             "category": classify(s, act),
                             "meta": {k: v for k, v in meta.items() if k != "new_token_ids"},
                             "created_at": time.time()})
            return recs
        return make

    episodes = []
    for rec in records:
        start = WorkflowState.from_dict(rec["state"])
        sid = start.state_id()
        d0 = rec["ground_truth"]["shortest_distance"]
        cap = cfg.cap_mult * d0 + cfg.cap_offset
        for ser in cfg.serializers:
            # matched single-step samples (= first pool samples at the start state)
            for k in range(cfg.samples_per_cell):
                pools.get((sid, ser, sid), k, cfg.refill, maker(sid, ser, start))
            used: dict[str, int] = {}
            for e in range(cfg.episodes_per_cell):
                s, steps, entered_dead = start, [], None
                dist = distances(start)
                while not s.is_goal() and len(steps) < cap:
                    key = (sid, ser, s.state_id())
                    i = used.get(s.state_id(), 0)
                    used[s.state_id()] = i + 1
                    smp = pools.get(key, i, cfg.refill, maker(sid, ser, s))
                    act, cat = smp["parsed_action"], smp["category"]
                    nxt = apply(s, act) if cat not in ("illegal", "parse_failure") else s
                    nd = dist.get(nxt.dynamic_key())
                    if nd is None and entered_dead is None:
                        entered_dead = len(steps)
                    steps.append({"t": len(steps), "state_id": s.state_id(), "action": act, "category": cat,
                                  "pool_index": i, "dist_after": nd})
                    s = nxt
                episodes.append({"start_id": sid, "serializer": ser, "episode": e, "d0": d0, "cap": cap,
                                 "success": s.is_goal(), "n_steps": len(steps), "entered_dead_end_at": entered_dead,
                                 "final_distance": dist.get(s.dynamic_key()), "steps": steps})
    (out / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in episodes))
    with (out / "sessions.jsonl").open("a") as f:
        f.write(json.dumps({"finished_at": time.time(), "seconds": round(time.time() - t0, 1),
                            "n_samples": sum(len(p) for p in pools.store.values()),
                            "provider": provider_meta() if provider_meta else None}, default=str) + "\n")
    return out
