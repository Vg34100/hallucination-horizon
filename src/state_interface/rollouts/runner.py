"""Closed-loop rollout runner with per-observation sample pools.

Design (``rollout_runner/v1``):

* A *family* is ``(model, start state, serializer)``. Its episodes run one
  after another, in index order, under ``episode_rules/v1``
  (``rollouts.engine``).
* The agent's policy is memoryless: the prompt depends only on the current
  canonical state and the serializer. Decisions are therefore drawn from a
  per-observation **pool** of independent samples keyed by
  ``(model, start state, serializer, current state)``. Sample ``i`` of a pool
  has its own seed (``pool_seed``). Each sample is consumed by at most one
  step, in pool order; when a pool runs out, ``pool_refill`` new samples are
  generated together. With the HF ``per_row_seeded_batch/v2`` sampler at
  batch size 5 and ``pool_refill`` 5, every refill is exactly the decoding
  path of the frozen POC v2 run (one prompt, five independently seeded rows).
* Why this is the same law as live querying: pool samples are i.i.d. draws
  from the model's policy at that observation, and which index a step
  consumes depends only on earlier consumption, never on unconsumed samples.
  The consumed sequence is therefore i.i.d. per observation, and episodes are
  independent realisations of the closed-loop chain.
* Unconsumed samples are kept in ``samples.jsonl`` and flagged as such by the
  analysis. They are never used for episode outcomes.
* Resume: ``samples.jsonl`` (append-only) is the only expensive state. On
  restart, every episode is replayed deterministically from the stored
  samples, each replayed step is checked against ``steps.jsonl``, and new
  samples are generated only where a pool runs out.

Files in the run directory: ``config.json`` (identity), ``states.jsonl``
(start states), ``prompts.jsonl`` (every rendered observation),
``samples.jsonl`` (one record per generated sample, the generation record
schema plus rollout keys), ``steps.jsonl`` (one record per episode step),
``episodes.jsonl`` (one summary per finished episode) and ``sessions.jsonl``.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from state_interface.config import ModelSpec
from state_interface.evaluators.matched_state import (
    EquivalenceFailure,
    ProviderFactory,
    RunConfigMismatch,
    _git_info,
    _now,
    _write_json,
    _write_jsonl,
    build_record,
    identity_hash,
    resolve_models,
    stratified_subset,
)
from state_interface.models import ModelProvider, make_provider
from state_interface.optimal_actions import compute_ground_truth
from state_interface.prompts import RenderedObservation, render_observation
from state_interface.renderers import get_renderer
from state_interface.results import GenerationLog, read_jsonl
from state_interface.rollouts.config import RolloutConfig
from state_interface.rollouts.engine import Draw, SuspendEpisode, run_episode, step_cap, summarize_episode
from state_interface.state import CanonicalGridState
from state_interface.state_bank import StateRecord, describe_state, load_state_bank
from state_interface.verification import verify_states

RUNNER_VERSION = "rollout_runner/v1"
SAMPLE_SCHEMA = "rollout_sample_record/v1"
STEP_SCHEMA = "rollout_step_record/v1"
EPISODE_SCHEMA = "rollout_episode_record/v1"
SEED_FORMULA = "sha256('{seed}|rollout|{model_id}|{start_state_id}|{serializer_id}|{state_id}|{pool_index}')[:8] & 0x7FFFFFFF"

PoolKey = tuple[str, str, str, str]  # (model_id, start_state_id, serializer_id, state_id)


class ReplayMismatch(RuntimeError):
    """A replayed step differs from the logged one (code or data changed)."""


def pool_seed(run_seed: int, model_id: str, start_state_id: str, serializer_id: str, state_id: str,
              pool_index: int) -> int:
    key = f"{run_seed}|rollout|{model_id}|{start_state_id}|{serializer_id}|{state_id}|{pool_index}".encode()
    return int(hashlib.sha256(key).hexdigest()[:8], 16) & 0x7FFFFFFF


def sample_key(r: dict[str, Any]) -> tuple[PoolKey, int]:
    ro = r["rollout"]
    return (r["model_id"], ro["start_state_id"], r["serializer_id"], r["state_id"]), ro["pool_index"]


def rollout_identity(cfg: RolloutConfig, models: tuple[ModelSpec, ...], bank_manifest: dict[str, Any]) -> dict[str, Any]:
    b = cfg.base
    return {
        "record_schema": SAMPLE_SCHEMA,
        "runner": RUNNER_VERSION,
        "name": b.name,
        "state_bank": {"name": bank_manifest["bank_name"], "jsonl_sha256": bank_manifest["jsonl_sha256"],
                       "n_states": bank_manifest["n_states"]},
        "max_states": b.max_states,
        "serializers": [{"id": get_renderer(s).serializer_id, "version": get_renderer(s).version}
                        for s in b.serializers],
        "prompt_template": b.prompt_template,
        "parser": b.parser,
        "seed": b.seed,
        "seed_formula": SEED_FORMULA,
        "rollout": cfg.rollout.to_dict(),
        "models": [m.to_dict() for m in models],
    }


@dataclass
class RolloutSummary:
    run_id: str
    run_dir: Path
    planned_episodes: int
    complete_episodes: int = 0
    new_episodes: int = 0
    new_samples: int = 0
    new_errors: int = 0
    suspended_families: list[str] = field(default_factory=list)
    preflight: dict[str, Any] = field(default_factory=dict)


class ObservationCache:
    """Renders and certifies every observation the agent can see. A state is
    verified with all configured serializers the first time it is reached."""

    def __init__(self, cfg: RolloutConfig, prompts_path: Path) -> None:
        self.cfg = cfg
        self.renderers = [get_renderer(s) for s in cfg.base.serializers]
        self.by_id = {r.serializer_id: r for r in self.renderers}
        self.path = prompts_path
        self.logged = {(p["state_id"], p["serializer_id"]) for p in read_jsonl(prompts_path)}
        self.cache: dict[tuple[str, str], RenderedObservation] = {}
        self.records: dict[str, StateRecord] = {}

    def state_record(self, state: CanonicalGridState) -> StateRecord:
        sid = state.state_id()
        if sid not in self.records:
            gt = compute_ground_truth(state)
            self.records[sid] = StateRecord(sid, -1, state, state.state_hash(), gt, describe_state(state, gt),
                                            {"generator": RUNNER_VERSION, "reached_in_rollout": True})
        return self.records[sid]

    def get(self, state: CanonicalGridState, serializer_id: str) -> RenderedObservation:
        sid = state.state_id()
        key = (sid, serializer_id)
        if key not in self.cache:
            if not any((sid, s) in self.cache for s in self.by_id):
                report = verify_states([state], self.renderers, self.cfg.base.prompt_template)
                if not report.ok:
                    details = [f.describe() for f in report.failures[:5]] + report.wrapper_errors[:5]
                    raise EquivalenceFailure(f"rollout state {sid} failed equivalence:\n" + "\n".join(details))
            obs = render_observation(state, self.by_id[serializer_id], self.cfg.base.prompt_template, sid)
            self.cache[key] = obs
            if key not in self.logged:
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(obs.to_dict(), sort_keys=True) + "\n")
                self.logged.add(key)
        return self.cache[key]


def _family_label(model_id: str, start_id: str, ser: str) -> str:
    return f"{model_id}|{start_id}|{ser}"


def run_rollouts(
    cfg: RolloutConfig,
    provider_mode: str = "config",
    run_id: str | None = None,
    limit_states: int | None = None,
    provider_factory: ProviderFactory = make_provider,
    log: Callable[[str], None] = print,
) -> RolloutSummary:
    b = cfg.base
    bank, manifest = load_state_bank(b.state_bank.path)
    if manifest["config"] != b.state_bank.to_dict():
        raise RunConfigMismatch(f"state bank at {b.state_bank.path} was generated from a different config")
    starts = order_start_states(cfg, bank)
    models = resolve_models(b, provider_mode)
    identity = rollout_identity(cfg, models, manifest)
    ihash = identity_hash(identity)
    run_id = run_id or f"{b.name}-{provider_mode}-{ihash[:10]}"
    run_dir = Path(b.output_dir) / run_id
    providers = [provider_factory(spec, b.ollama) for spec in models]
    preflight = {p.model_id: p.preflight() for p in providers}

    config_path = run_dir / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8"))["identity_hash"] != ihash:
            raise RunConfigMismatch(f"{run_dir} was created with a different identity; refusing to mix results")
        log(f"Resuming rollout run {run_id}")
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
        _write_json(config_path, {
            "run_id": run_id, "identity": identity, "identity_hash": ihash, "provider_mode": provider_mode,
            "source_config": b.source_path, "state_bank_path": b.state_bank.path,
            "state_bank_manifest": manifest, "analysis": b.analysis.to_dict(), "created_at": _now(),
        })
        # states.jsonl lists start states in run order ("run_order" = position in that order)
        _write_jsonl(run_dir / "states.jsonl", [{**r.to_json_dict(), "run_order": i} for i, r in enumerate(starts)])
        log(f"Created rollout run {run_id}")

    serializers = [get_renderer(s).serializer_id for s in b.serializers]
    session_starts = starts[:limit_states] if limit_states is not None else starts
    E = cfg.rollout.episodes_per_cell
    summary = RolloutSummary(run_id, run_dir, len(providers) * len(session_starts) * len(serializers) * E,
                             preflight=preflight)

    obs_cache = ObservationCache(cfg, run_dir / "prompts.jsonl")
    sample_log = GenerationLog(run_dir / "samples.jsonl")
    pools: dict[PoolKey, dict[int, dict[str, Any]]] = {}
    for r in sample_log.records():
        if r.get("status") == "ok":
            k, i = sample_key(r)
            pools.setdefault(k, {}).setdefault(i, r)
    logged_steps = {(r["model_id"], r["start_state_id"], r["serializer_id"], r["episode_index"], r["step_index"]): r
                    for r in read_jsonl(run_dir / "steps.jsonl")}
    logged_eps = {(r["model_id"], r["start_state_id"], r["serializer_id"], r["episode_index"]): r
                  for r in read_jsonl(run_dir / "episodes.jsonl")}
    summary.complete_episodes = sum(
        (p.model_id, s.state_id, ser, e) in logged_eps
        for p in providers for s in session_starts for ser in serializers for e in range(E))
    log(f"Episodes planned this session: {summary.planned_episodes}; already complete: {summary.complete_episodes}")

    session = {"started_at": _now(), "provider_mode": provider_mode, "limit_states": limit_states,
               "planned_episodes": summary.planned_episodes, "already_complete": summary.complete_episodes,
               "preflight": preflight, "git": _git_info(), "python": sys.version, "platform": platform.platform()}
    t0 = time.monotonic()
    current: ModelProvider | None = None
    batch_ms: list[float] = []

    def append_jsonl(name: str, rec: dict[str, Any]) -> None:
        with (run_dir / name).open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")

    try:
        for provider in providers:
            for start in session_starts:
                for ser in serializers:
                    label = _family_label(provider.model_id, start.state_id, ser)
                    keys = [(provider.model_id, start.state_id, ser, e) for e in range(E)]
                    if all(k in logged_eps for k in keys):
                        continue  # finished family: no replay needed
                    if provider is not current:
                        if current is not None:
                            current.close()
                        current = provider
                        log(f"Model {provider.model_id} ({provider.provider_name}: {provider.spec.model})")
                    pointer: dict[PoolKey, int] = {}

                    def refill(key: PoolKey, state: CanonicalGridState, first: int) -> None:
                        obs = obs_cache.get(state, ser)
                        rec = obs_cache.state_record(state)
                        # refill blocks are aligned ([0, R), [R, 2R), ...) so a resumed run generates exactly the
                        # same samples as an uninterrupted one, even after a partly failed batch
                        block = (first // cfg.rollout.pool_refill) * cfg.rollout.pool_refill
                        need = [j for j in range(block, block + cfg.rollout.pool_refill) if j not in pools.get(key, {})]
                        size = provider.max_batch_size()
                        for c in range(0, len(need), size):
                            chunk = need[c : c + size]
                            seeds = [pool_seed(b.seed, provider.model_id, start.state_id, ser, rec.state_id, j)
                                     for j in chunk]
                            results = (provider.generate_batch(obs.prompt_text, seeds) if len(chunk) > 1
                                       else [provider.generate(obs.prompt_text, seeds[0])])
                            for j, seed, res in zip(chunk, seeds, results):
                                r = build_record(run_id=run_id, rec=rec, obs=obs, provider=provider, sample_index=j,
                                                 seed=seed, result=res, parser_id=b.parser, task=b.task)
                                r["record_schema"] = SAMPLE_SCHEMA
                                r["rollout"] = {"start_state_id": start.state_id, "pool_index": j,
                                                "agent": list(state.agent)}
                                sample_log.append(r)
                                if r["status"] == "ok":
                                    pools.setdefault(key, {})[j] = r
                                    summary.new_samples += 1
                                else:
                                    summary.new_errors += 1
                                    log(f"  transport error [{label} {rec.state_id} #{j}]: {res.error}")
                            if results and results[0].metadata.get("batch_latency_ms") is not None:
                                batch_ms.append(results[0].metadata["batch_latency_ms"])
                        if first not in pools.get(key, {}):
                            raise SuspendEpisode(f"no sample for {key} #{first}")

                    def draw(state: CanonicalGridState, t: int) -> Draw:
                        key = (provider.model_id, start.state_id, ser, state.state_id())
                        i = pointer.get(key, 0)
                        if i not in pools.get(key, {}):
                            refill(key, state, i)
                        r = pools[key][i]
                        pointer[key] = i + 1
                        return Draw(r["parsed_action"] if r["parse_ok"] else None,
                                    {"state_id": r["state_id"], "pool_index": i, "generation_seed": r["generation_seed"]})

                    cap = step_cap(start.ground_truth.shortest_distance, cfg.rollout.step_cap_multiplier,
                                   cfg.rollout.step_cap_offset)
                    try:
                        for e in range(E):
                            head = {"record_schema": STEP_SCHEMA, "run_id": run_id, "model_id": provider.model_id,
                                    "start_state_id": start.state_id, "serializer_id": ser, "episode_index": e}

                            def on_step(step: dict[str, Any], head: dict[str, Any] = head) -> None:
                                rec = {**head, **step}
                                k = (head["model_id"], head["start_state_id"], ser, head["episode_index"],
                                     step["step_index"])
                                if k in logged_steps:
                                    if logged_steps[k] != rec:
                                        raise ReplayMismatch(f"replayed step differs from log at {k}")
                                else:
                                    append_jsonl("steps.jsonl", rec)
                                    logged_steps[k] = rec

                            res = run_episode(start.state, cap, draw, on_step)
                            ep = {"record_schema": EPISODE_SCHEMA, "run_id": run_id, "model_id": provider.model_id,
                                  "start_state_id": start.state_id, "bank_index": start.bank_index,
                                  "serializer_id": ser, "episode_index": e, "rules": cfg.rollout.rules,
                                  "start_metadata": start.metadata, **summarize_episode(res)}
                            k = (provider.model_id, start.state_id, ser, e)
                            if k in logged_eps:
                                if logged_eps[k] != ep:
                                    raise ReplayMismatch(f"replayed episode differs from log at {k}")
                            else:
                                append_jsonl("episodes.jsonl", ep)
                                logged_eps[k] = ep
                                summary.new_episodes += 1
                                summary.complete_episodes += 1
                    except SuspendEpisode as s:
                        summary.suspended_families.append(label)
                        log(f"  suspended {label}: {s}")
                    el = time.monotonic() - t0
                    log(f"  done {label}: episodes {summary.complete_episodes}/{summary.planned_episodes}, "
                        f"new samples {summary.new_samples} ({el / 60:.1f} min)")
    except KeyboardInterrupt:
        session["interrupted"] = True
        raise
    finally:
        runtime = {}
        for p in providers:
            runtime[p.model_id] = p.runtime_metadata()
            p.close()
        session.update(finished_at=_now(), new_episodes=summary.new_episodes, new_samples=summary.new_samples,
                       new_errors=summary.new_errors, suspended_families=summary.suspended_families,
                       mean_batch_latency_ms=(sum(batch_ms) / len(batch_ms)) if batch_ms else None,
                       n_batches=len(batch_ms), provider_runtime=runtime)
        with (run_dir / "sessions.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(session, sort_keys=True, default=str) + "\n")
    log(f"Session done: {summary.new_episodes} new episodes, {summary.new_samples} new samples, "
        f"{summary.new_errors} errors, {len(summary.suspended_families)} suspended families")
    return summary


INTERIM_STRATA = ("difficulty_class", "has_tied_optimal")


def order_start_states(cfg: RolloutConfig, bank: list[StateRecord]) -> list[StateRecord]:
    """Start states in run order (see ``RolloutSettings.interim_states``)."""
    starts = bank[: cfg.base.max_states] if cfg.base.max_states is not None else list(bank)
    k = cfg.rollout.interim_states
    if k is None:
        return starts
    if k > len(starts):
        raise ValueError(f"interim_states={k} exceeds the {len(starts)} start states")
    first = stratified_subset(starts, k, INTERIM_STRATA)
    ids = {r.state_id for r in first}
    return first + [r for r in starts if r.state_id not in ids]


def planned_bounds(cfg: RolloutConfig, n_start_states: int, start_distances: list[int]) -> dict[str, int]:
    """Episode count and a worst-case decision count (every episode hits its cap)."""
    E, S = cfg.rollout.episodes_per_cell, len(cfg.base.serializers)
    caps = [step_cap(d, cfg.rollout.step_cap_multiplier, cfg.rollout.step_cap_offset) for d in start_distances]
    return {"episodes": n_start_states * S * E, "max_decisions": S * E * sum(caps)}
