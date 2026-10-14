"""Closed-loop rollout infrastructure: transitions, termination, pools, resume, metrics."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from helpers import HAND_STATE, tiny_bank_cfg
from state_interface.cli import main
from state_interface.config import ConfigError
from state_interface.models.base import GenerationResult, ModelProvider
from state_interface.models.fake import FakeProvider
from state_interface.rollouts.analysis import analyze_rollouts
from state_interface.rollouts.config import RolloutConfig
from state_interface.rollouts.engine import (
    GOAL,
    ILLEGAL,
    MOVED,
    PARSE_FAILURE,
    STEP_CAP,
    Draw,
    apply_action,
    run_episode,
    step_cap,
    summarize_episode,
)
from state_interface.rollouts.runner import ReplayMismatch, pool_seed, run_rollouts
from state_interface.rollouts.stats import format_effect_statistic, format_effect_test, success_excess_test
from state_interface.state import CanonicalGridState
from state_interface.state_bank import generate_state_bank, write_state_bank

# HAND_STATE (canonical y-down frame):
#   y\x 0 1 2 3
#   0   . . # G
#   1   A . # .
#   2   . . . .
# shortest path from (0,1): E? (1,1) -> S (1,2) -> E (2,2) -> E (3,2) -> N (3,1) -> N (3,0): d = 6 via
# (0,1)->(1,1)->(1,2)->(2,2)->(3,2)->(3,1)->(3,0), or S first: (0,2)->(1,2)->... also 6.


def scripted(actions):
    it = iter(actions)
    return lambda state, t: Draw(next(it))


# ---------------------------------------------------------------- transitions
def test_apply_action_move_wall_boundary_parse_failure():
    s, k = apply_action(HAND_STATE, "E")
    assert k == MOVED and s.agent == (1, 1) and s.walls == HAND_STATE.walls and s.goal == HAND_STATE.goal
    s2, k2 = apply_action(s, "E")  # (2,1) is a wall
    assert k2 == ILLEGAL and s2 == s
    s3, k3 = apply_action(HAND_STATE, "W")  # outside the grid
    assert k3 == ILLEGAL and s3 == HAND_STATE
    s4, k4 = apply_action(HAND_STATE, None)  # unparseable output: no fallback move
    assert k4 == PARSE_FAILURE and s4 == HAND_STATE
    with pytest.raises(ValueError):
        apply_action(HAND_STATE, "X")


def test_step_cap_formula():
    assert step_cap(6, 2, 4) == 16 and step_cap(3, 2, 4) == 10 and step_cap(5, 1, 0) == 5


def test_optimal_episode_reaches_goal_in_d_steps():
    res = run_episode(HAND_STATE, 16, scripted(["E", "S", "E", "E", "N", "N"]))
    assert res.success and res.termination == GOAL and res.n_steps == 6 == res.start_distance
    assert all(s["optimal"] for s in res.steps) and res.steps[-1]["terminal"]
    assert [s["distance_after"] for s in res.steps] == [5, 4, 3, 2, 1, 0]
    summ = summarize_episode(res)
    assert summ["spl"] == 1.0 and summ["extra_steps"] == 0 and summ["n_moves"] == 6


def test_illegal_and_parse_failure_consume_steps_without_moving():
    res = run_episode(HAND_STATE, 16, scripted(["W", None, "E", "E", None, "S", "E", "E", "N", "N"]))
    kinds = [s["kind"] for s in res.steps]
    assert kinds == [ILLEGAL, PARSE_FAILURE, MOVED, ILLEGAL, PARSE_FAILURE, MOVED, MOVED, MOVED, MOVED, MOVED]
    assert res.steps[0]["agent_after"] == res.steps[0]["agent_before"]
    assert res.success and res.n_steps == 10
    summ = summarize_episode(res)
    assert summ["n_illegal"] == 2 and summ["n_parse_failures"] == 2 and summ["extra_steps"] == 4
    assert summ["spl"] == pytest.approx(6 / 10) and summ["longest_stall"] == 2
    assert summ["action_sequence"][1] == "<parse_failure>"


def test_loop_until_step_cap():
    res = run_episode(HAND_STATE, 7, scripted(["E", "W"] * 10))
    assert not res.success and res.termination == STEP_CAP and res.n_steps == 7
    summ = summarize_episode(res)
    assert summ["n_revisits"] == 6 and summ["spl"] == 0.0 and summ["steps_to_goal"] is None
    assert summ["final_distance"] == 5  # ends on (1,1) after 7 alternating moves
    assert [s["terminal"] for s in res.steps] == [False] * 6 + [True]


def test_goal_terminates_immediately_and_never_queries_again():
    calls = []

    def draw(state, t):
        calls.append(t)
        return Draw(["E", "S", "E", "E", "N", "N"][t])

    res = run_episode(HAND_STATE, 30, draw)
    assert res.success and calls == list(range(6))


def test_stuck_parse_failures_never_move():
    res = run_episode(HAND_STATE, 10, lambda s, t: Draw(None))
    assert not res.success and {s["kind"] for s in res.steps} == {PARSE_FAILURE}
    assert all(s["agent_after"] == [0, 1] for s in res.steps)
    assert summarize_episode(res)["longest_stall"] == 10


def test_transitions_are_deterministic():
    seq = ["S", "E", "N", "E", "W", "N", "S"]
    a = run_episode(HAND_STATE, 7, scripted(seq))
    b = run_episode(HAND_STATE, 7, scripted(seq))
    assert a.steps == b.steps


# ---------------------------------------------------------------- statistics
def test_format_effect_statistic_and_tests():
    sers = ["a", "b"]
    out = [{"a": [True, True], "b": [False, False]} for _ in range(6)]
    assert format_effect_statistic(out, sers) == pytest.approx(0.5)  # means 1 and 0 around 0.5
    p = format_effect_test(out, sers, 200, random.Random(0))["p_value"]
    assert p < 0.05
    null = [{"a": [True, False], "b": [True, False]} for _ in range(6)]
    assert format_effect_statistic(null, sers) == 0.0
    ex = success_excess_test(out, sers, 50, random.Random(0))
    # same-serializer disagreement 0; cross 1 -> excess 1 = (1/(2*C(2,2)))... per-state value 1
    assert ex["statistic"] == pytest.approx(1.0)


def test_success_excess_expectation_matches_formula():
    # binary outcome: E[excess] = (1/6) * sum_{a<b} (s_a - s_b)^2 with four serializers
    rng = random.Random(1)
    probs = {"a": 0.9, "b": 0.6, "c": 0.6, "d": 0.3}
    from itertools import combinations

    from state_interface.rollouts.stats import excess_by_state, labels

    target = sum((probs[x] - probs[y]) ** 2 for x, y in combinations(probs, 2)) / 6
    outs = [{s: [rng.random() < p for _ in range(2)] for s, p in probs.items()} for _ in range(40000)]
    pairs = excess_by_state(labels(outs, lambda v: "S" if v else "F"), list(probs))
    est = sum(c - s for s, c in pairs) / len(pairs)
    assert est == pytest.approx(target, abs=0.004)


# ---------------------------------------------------------------- runner
def rollout_cfg(tmp_path: Path, n_states: int = 3, episodes: int = 2, fake: dict | None = None, **over) -> RolloutConfig:
    bank_cfg = tiny_bank_cfg(tmp_path / "bank.jsonl", n_states=n_states, min_distance=3)
    recs, stats = generate_state_bank(bank_cfg)
    write_state_bank(bank_cfg, recs, stats)
    raw = {
        "name": "test_rollout",
        "state_bank": bank_cfg.to_dict(),
        "serializers": ["natural_language@v2", "json@v2", "key_value@v2", "predicates@v2"],
        "prompt_template": "brief_reasoning_final/v1",
        "parser": "final_line/v1",
        "seed": 5,
        "generation": {"temperature": 0.7, "top_p": 0.95, "max_tokens": 64},
        "rollout": {"episodes_per_cell": episodes, "pool_refill": 5},
        "fake_models": [{"model_id": "fake-r", "provider": "fake", "model": "oracle",
                         "fake": fake or {"behavior": "oracle", "epsilon": 0.3, "malformed_rate": 0.1,
                                          "prompt_template": "brief_reasoning_final/v1",
                                          "answer_format": "final_line"}}],
        "output_dir": str(tmp_path / "runs"),
        "analysis": {"bootstrap_samples": 50, "permutation_samples": 30, "min_samples_for_js": 5},
    }
    raw.update(over)
    return RolloutConfig.from_dict(json.loads(json.dumps(raw)))


def part_dir(summary) -> Path:
    return summary.run_dir


def read(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def strip_times(rows: list[dict]) -> list[dict]:
    return [{k: v for k, v in r.items() if k != "created_at"} for r in rows]


def test_config_validation(tmp_path):
    cfg = rollout_cfg(tmp_path)
    assert cfg.base.samples_per_cell == 5 and cfg.rollout.episodes_per_cell == 2
    raw = {"name": "x", "state_bank": cfg.base.state_bank.to_dict(), "seed": 1, "samples_per_cell": 5,
           "rollout": {"episodes_per_cell": 2}}
    with pytest.raises(ConfigError):
        RolloutConfig.from_dict(raw)
    raw.pop("samples_per_cell")
    raw["rollout"] = {"episodes_per_cell": 2, "rules": "episode_rules/v9"}
    with pytest.raises(ConfigError):
        RolloutConfig.from_dict(raw)


def test_oracle_rollouts_succeed_optimally(tmp_path):
    cfg = rollout_cfg(tmp_path, fake={"behavior": "oracle", "epsilon": 0.0, "prompt_template": "brief_reasoning_final/v1",
                                      "answer_format": "final_line"})
    s = run_rollouts(cfg, provider_mode="fake", log=lambda m: None)
    eps = read(s.run_dir / "episodes.jsonl")
    assert len(eps) == 3 * 4 * 2 and s.complete_episodes == 24
    assert all(e["success"] and e["n_steps"] == e["start_distance"] and e["spl"] == 1.0 for e in eps)
    steps = read(s.run_dir / "steps.jsonl")
    assert len(steps) == sum(e["n_steps"] for e in eps)
    # every consumed sample is used at most once
    refs = [(r["start_state_id"], r["serializer_id"], r["sample_ref"]["state_id"], r["sample_ref"]["pool_index"])
            for r in steps]
    assert len(refs) == len(set(refs))
    # every reached observation was rendered and logged once per serializer
    prompts = read(s.run_dir / "prompts.jsonl")
    assert len({(p["state_id"], p["serializer_id"]) for p in prompts}) == len(prompts)
    assert {(r["sample_ref"]["state_id"], r["serializer_id"]) for r in steps} <= {(p["state_id"], p["serializer_id"]) for p in prompts}


def test_pool_refills_are_whole_batches_with_distinct_seeds(tmp_path):
    cfg = rollout_cfg(tmp_path, n_states=2, episodes=3)
    s = run_rollouts(cfg, provider_mode="fake", log=lambda m: None)
    samples = read(s.run_dir / "samples.jsonl")
    pools: dict = {}
    for r in samples:
        pools.setdefault((r["rollout"]["start_state_id"], r["serializer_id"], r["state_id"]), []).append(r["rollout"]["pool_index"])
    assert all(sorted(v) == list(range(len(v))) and len(v) % 5 == 0 for v in pools.values())
    seeds = [r["generation_seed"] for r in samples]
    assert len(seeds) == len(set(seeds))
    assert all(r["record_schema"] == "rollout_sample_record/v1" and r["status"] == "ok" for r in samples)


def test_pool_seed_formula():
    a = pool_seed(1, "m", "gs_a", "json", "gs_x", 0)
    assert a == pool_seed(1, "m", "gs_a", "json", "gs_x", 0)
    others = {pool_seed(1, "m", "gs_a", "json", "gs_x", 1), pool_seed(1, "m", "gs_a", "predicates", "gs_x", 0),
              pool_seed(1, "m", "gs_b", "json", "gs_x", 0), pool_seed(2, "m", "gs_a", "json", "gs_x", 0)}
    assert a not in others and len(others) == 4 and 0 <= a < 2**31


def test_constant_illegal_or_malformed_policy_hits_cap_without_fallback(tmp_path):
    cfg = rollout_cfg(tmp_path, n_states=2, episodes=1,
                      fake={"behavior": "constant", "output": "no idea", "prompt_template": "brief_reasoning_final/v1"})
    s = run_rollouts(cfg, provider_mode="fake", log=lambda m: None)
    eps = read(s.run_dir / "episodes.jsonl")
    assert all(not e["success"] and e["termination"] == "step_cap" and e["n_steps"] == e["step_cap"] for e in eps)
    assert all(e["n_parse_failures"] == e["n_steps"] and e["n_moves"] == 0 for e in eps)
    assert all(e["position_sequence"] == [e["position_sequence"][0]] * (e["n_steps"] + 1) for e in eps)


class FlakyProvider(ModelProvider):
    """Fake provider that raises transport errors for the first ``fail`` calls."""

    provider_name = "fake"

    def __init__(self, spec, fail: int, start: int = 0) -> None:
        super().__init__(spec)
        self.inner = FakeProvider(spec)
        self.window = range(start, start + fail)
        self.calls = 0

    def generate(self, prompt, seed):
        self.calls += 1
        if self.calls - 1 in self.window:
            return GenerationResult(None, None, error="simulated outage")
        return self.inner.generate(prompt, seed)


@pytest.mark.parametrize("outage_start", [0, 12])  # 12: outage in the middle of an episode
def test_resume_after_interruption_matches_uninterrupted_run(tmp_path, outage_start):
    full = rollout_cfg(tmp_path / "a")
    s_full = run_rollouts(full, provider_mode="fake", log=lambda m: None)
    part = rollout_cfg(tmp_path / "b")
    run_rollouts(part, provider_mode="fake", limit_states=1, log=lambda m: None)  # staged
    s1 = run_rollouts(part, provider_mode="fake", provider_factory=lambda spec, o: FlakyProvider(spec, 7, outage_start),
                      log=lambda m: None)  # outage mid-way: families suspended
    assert s1.suspended_families
    if outage_start:  # some suspended episode already has logged steps that the resume must replay
        logged = {(r["start_state_id"], r["serializer_id"], r["episode_index"]) for r in read(part_dir(s1) / "steps.jsonl")}
        done = {(r["start_state_id"], r["serializer_id"], r["episode_index"]) for r in read(part_dir(s1) / "episodes.jsonl")}
        assert logged - done
    s2 = run_rollouts(part, provider_mode="fake", log=lambda m: None)
    assert s2.complete_episodes == s2.planned_episodes == 24
    for name in ("steps.jsonl", "episodes.jsonl"):
        assert read(s_full.run_dir / name) and sorted(map(json.dumps, read(s_full.run_dir / name))) == \
            sorted(map(json.dumps, read(s2.run_dir / name)))
    ok = lambda rows: sorted(json.dumps(r, sort_keys=True) for r in strip_times(rows) if r["status"] == "ok")  # noqa: E731
    assert ok(read(s_full.run_dir / "samples.jsonl")) == ok(read(s2.run_dir / "samples.jsonl"))
    errors = [r for r in read(s2.run_dir / "samples.jsonl") if r["status"] == "error"]
    assert len(errors) == 7  # transport errors are logged, never turned into moves


def test_replay_detects_tampered_trajectory_log(tmp_path):
    cfg = rollout_cfg(tmp_path, n_states=1, episodes=2)
    s = run_rollouts(cfg, provider_mode="fake", log=lambda m: None)
    steps = read(s.run_dir / "steps.jsonl")
    steps[1]["parsed_action"] = "W" if steps[1]["parsed_action"] != "W" else "E"
    (s.run_dir / "steps.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in steps))
    (s.run_dir / "episodes.jsonl").write_text("")  # force replay
    with pytest.raises(ReplayMismatch):
        run_rollouts(cfg, provider_mode="fake", log=lambda m: None)


def test_identity_mismatch_refused(tmp_path):
    cfg = rollout_cfg(tmp_path, n_states=1, episodes=1)
    s = run_rollouts(cfg, provider_mode="fake", log=lambda m: None)
    other = rollout_cfg(tmp_path, n_states=1, episodes=2)
    from state_interface.evaluators.matched_state import RunConfigMismatch

    with pytest.raises(RunConfigMismatch):
        run_rollouts(other, provider_mode="fake", run_id=s.run_id, log=lambda m: None)


class BatchSpy(ModelProvider):
    provider_name = "fake"

    def __init__(self, spec) -> None:
        super().__init__(spec)
        self.inner = FakeProvider(spec)
        self.batches: list[tuple[str, list[int]]] = []

    def max_batch_size(self) -> int:
        return 5

    def generate(self, prompt, seed):
        raise AssertionError("a full refill must use generate_batch")

    def generate_batch(self, prompt, seeds):
        self.batches.append((prompt, list(seeds)))
        return [self.inner.generate(prompt, s) for s in seeds]


def test_refill_uses_one_fixed_size_batch_per_prompt(tmp_path):
    cfg = rollout_cfg(tmp_path, n_states=2, episodes=2)
    spies = []

    def factory(spec, o):
        spies.append(BatchSpy(spec))
        return spies[-1]

    s = run_rollouts(cfg, provider_mode="fake", provider_factory=factory, log=lambda m: None)
    batches = spies[0].batches
    assert batches and all(len(seeds) == 5 and len(set(seeds)) == 5 for _, seeds in batches)
    assert len(read(s.run_dir / "samples.jsonl")) == 5 * len(batches)


def test_reached_states_are_certified_equivalent(tmp_path):
    cfg = rollout_cfg(tmp_path, n_states=2, episodes=2)
    s = run_rollouts(cfg, provider_mode="fake", log=lambda m: None)
    from state_interface.renderers import get_renderer
    from state_interface.renderers.base import legal_observation_facts

    seen = {}
    for p in read(s.run_dir / "prompts.jsonl"):
        r = get_renderer(f"{p['serializer_id']}@v2")
        seen.setdefault(p["state_id"], set()).add(r.decode(p["state_text"]))
    starts = {json.loads(l)["state_id"]: json.loads(l) for l in (s.run_dir / "states.jsonl").read_text().splitlines()}
    for sid, facts in seen.items():
        assert len(facts) == 1  # all four serializers decode to the same fact set
    for sid, st in starts.items():
        state = CanonicalGridState.from_dict(st["state"])
        assert seen[sid] == {legal_observation_facts(state)}


# ---------------------------------------------------------------- analysis + CLI
def test_analysis_on_fake_run(tmp_path):
    cfg = rollout_cfg(tmp_path, n_states=4, episodes=2,
                      fake={"behavior": "oracle", "epsilon": {"predicates": 0.9, "default": 0.0},
                            "prompt_template": "brief_reasoning_final/v1", "answer_format": "final_line"})
    s = run_rollouts(cfg, provider_mode="fake", log=lambda m: None)
    out = tmp_path / "analysis"
    summ = analyze_rollouts(s.run_dir, out)
    m = summ["models"]["fake-r"]
    eps = read(s.run_dir / "episodes.jsonl")
    for ser in ("natural_language", "predicates"):
        cells = {}
        for e in eps:
            if e["serializer_id"] == ser:
                cells.setdefault(e["start_state_id"], []).append(e["success"])
        manual = sum(sum(v) / len(v) for v in cells.values()) / len(cells)
        assert m["PRIMARY_format_effect_on_success"]["success_rate_by_serializer"][ser]["estimate"] == pytest.approx(manual)
    assert m["PRIMARY_format_effect_on_success"]["success_rate_by_serializer"]["natural_language"]["estimate"] == 1.0
    assert m["S9_single_step_replication_on_start_states"]["n_states"] == 4
    assert m["pool_usage"]["samples_consumed_by_episodes"] == sum(e["n_steps"] for e in eps)
    assert (out / "episodes.csv").exists() and "FAKE PROVIDER" in (out / "report.md").read_text()
    assert not (s.run_dir / "analysis").exists()  # analysis kept outside the raw run when --out is given


def test_cli_rollout_end_to_end(tmp_path, capsys):
    cfg = rollout_cfg(tmp_path, n_states=2, episodes=1)
    raw_cfg = {"name": cfg.name, "state_bank": cfg.base.state_bank.to_dict(),
               "serializers": list(cfg.base.serializers), "prompt_template": cfg.base.prompt_template,
               "parser": cfg.base.parser, "seed": 5, "generation": {"temperature": 0.7, "top_p": 0.95, "max_tokens": 64},
               "rollout": {"episodes_per_cell": 1}, "output_dir": str(tmp_path / "cli_runs"),
               "fake_models": [{"model_id": "fake-r", "provider": "fake", "model": "oracle",
                                "fake": {"behavior": "oracle", "epsilon": 0.2, "prompt_template": "brief_reasoning_final/v1",
                                         "answer_format": "final_line"}}],
               "analysis": {"bootstrap_samples": 20, "permutation_samples": 10}}
    p = tmp_path / "rollout.json"
    p.write_text(json.dumps(raw_cfg))
    assert main(["rollout-run", "--config", str(p), "--provider", "fake"]) == 0
    run_dir = next((tmp_path / "cli_runs").iterdir())
    assert main(["rollout-analyze", "--run", str(run_dir), "--out", str(tmp_path / "an")]) == 0
    assert main(["validate", "--config", str(p)]) == 0  # bank commands accept rollout configs
    assert "PRIMARY" in capsys.readouterr().out


# ---------------------------------------------------------------- frozen rollout_v1 config
def test_rollout_v1_config_reuses_frozen_poc_v2_interface():
    poc = json.loads(Path("configs/poc_v2/poc_v2_qwen14b.json").read_text())
    ro = json.loads(Path("configs/rollout_v1/rollout_v1_qwen14b.json").read_text())
    for k in ("serializers", "prompt_template", "parser", "generation", "models"):
        assert ro[k] == poc[k], k
    cfg = RolloutConfig.from_dict(ro)
    assert cfg.rollout.episodes_per_cell == 2 and cfg.rollout.pool_refill == 5
    assert cfg.base.models[0].hf.batch_size == 5 and cfg.base.models[0].hf.sampler == "per_row_seeded_batch/v2"
    assert "data/state_banks/poc_v2.jsonl" in ro["state_bank"]["exclude_banks"]
    from state_interface.state_bank import load_state_bank

    recs, _ = load_state_bank(ro["state_bank"]["path"])
    hashes = {r.state_hash for r in recs}
    for other in ro["state_bank"]["exclude_banks"]:
        assert not hashes & {json.loads(l)["canonical_state_hash"] for l in Path(other).read_text().splitlines()}
    assert all(3 <= r.ground_truth.shortest_distance <= 6 for r in recs)


def test_interim_order_is_stratified_prefix(tmp_path):
    from state_interface.rollouts.runner import order_start_states
    from state_interface.state_bank import load_state_bank

    ro = json.loads(Path("configs/rollout_v1/rollout_v1_qwen14b.json").read_text())
    cfg = RolloutConfig.from_dict(ro)
    bank, _ = load_state_bank(ro["state_bank"]["path"])
    order = order_start_states(cfg, bank)
    assert sorted(r.state_id for r in order) == sorted(r.state_id for r in bank)
    first = order[:20]
    detour = sum(r.metadata["difficulty_class"] == "detour" for r in first)
    tied = sum(r.metadata["has_tied_optimal"] for r in first)
    all_detour = sum(r.metadata["difficulty_class"] == "detour" for r in bank)
    all_tied = sum(r.metadata["has_tied_optimal"] for r in bank)
    assert abs(detour - all_detour / 2) <= 1 and abs(tied - all_tied / 2) <= 1
    assert order == order_start_states(cfg, bank)  # deterministic
