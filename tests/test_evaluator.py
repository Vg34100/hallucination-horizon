"""Integration tests with the fake provider (no Ollama/GPU needed)."""

import json
from collections import Counter

import pytest
from helpers import experiment_cfg

from state_interface.analysis.run_analysis import analyze_run
from state_interface.cli import main as cli_main
from state_interface.config import ModelSpec, OllamaConfig
from state_interface.evaluators.matched_state import RunConfigMismatch, run_experiment
from state_interface.models import make_provider
from state_interface.models.base import GenerationResult, ModelProvider
from state_interface.models.fake import FakeProvider
from state_interface.prompts import sha256_text
from state_interface.results import GenerationLog, read_jsonl
from state_interface.state_bank import load_state_bank

QUIET = lambda *_: None  # noqa: E731


def _records(run_dir):
    return list(read_jsonl(run_dir / "generations.jsonl"))


def test_end_to_end_fake_run_and_analysis(tmp_path):
    cfg = experiment_cfg(tmp_path, n_states=4, samples=3)
    s = run_experiment(cfg, provider_mode="fake", log=QUIET)
    recs = _records(s.run_dir)
    assert s.planned_cells == 4 * 4 * 3 == len(recs) == s.new_ok
    keys = Counter((r["state_id"], r["serializer_id"], r["model_id"], r["sample_index"]) for r in recs)
    assert set(keys.values()) == {1}

    required = {"run_id", "state_id", "canonical_state_hash", "serializer_id", "serializer_version", "model_id",
                "sample_index", "generation_seed", "prompt_hash", "raw_output", "parsed_action", "parse_ok",
                "valid_action", "optimal_action", "latency_ms", "error"}
    for r in recs:
        assert required <= set(r)

    # Every prompt is reconstructible and hashed correctly.
    prompts = {p["prompt_hash"]: p for p in read_jsonl(s.run_dir / "prompts.jsonl")}
    assert len(prompts) == 16
    for r in recs:
        p = prompts[r["prompt_hash"]]
        assert sha256_text(p["prompt_text"]) == r["prompt_hash"]
        assert p["serializer_id"] == r["serializer_id"] and p["state_id"] == r["state_id"]

    # Same latent state across serializers.
    by_state = {}
    for r in recs:
        by_state.setdefault(r["state_id"], set()).add(r["canonical_state_hash"])
    assert all(len(v) == 1 for v in by_state.values())

    # Seeds differ across samples within a cell group.
    seeds = Counter(r["generation_seed"] for r in recs)
    assert max(seeds.values()) == 1

    summary = analyze_run(s.run_dir)
    m = summary["models"]["fake-a"]
    assert m["n_states"] == 4 and m["n_generations"] == 48
    for f in ("summary.json", "report.md", "state_level.csv", "cell_level.csv", "pairwise.csv",
              "action_distributions.jsonl"):
        assert (s.run_dir / "analysis" / f).exists()
    assert "FAKE PROVIDER RUN" in (s.run_dir / "analysis" / "report.md").read_text()
    sub = m["subgroups"]
    assert set(sub) <= {"unique_optimal", "tied_optimal", "detour", "direct", "greedy_misleading_EXPLORATORY"}
    assert sum(sub[k]["n_states"] for k in ("unique_optimal", "tied_optimal") if k in sub) == 4
    assert sum(sub[k]["n_states"] for k in ("detour", "direct") if k in sub) == 4
    assert "by_branching_factor" in m["exploratory"] and "by_distance_bin" in m["exploratory"]


def test_no_random_fallback_on_malformed_output(tmp_path):
    fake = [{"model_id": "garbage", "provider": "fake", "model": "c",
             "fake": {"behavior": "constant", "output": "I think going north is best"}}]
    cfg = experiment_cfg(tmp_path, n_states=3, samples=2, fake_models=fake)
    s = run_experiment(cfg, provider_mode="fake", log=QUIET)
    recs = _records(s.run_dir)
    assert recs and all(r["status"] == "ok" for r in recs)
    for r in recs:
        assert r["raw_output"] == "I think going north is best"
        assert r["parse_ok"] is False
        assert r["parsed_action"] is None
        assert r["valid_action"] is None and r["optimal_action"] is None
        assert r["parse_failure_reason"] == "not_exact_label"
    m = analyze_run(s.run_dir)["models"]["garbage"]
    assert m["rates"]["overall"]["parse_failure_rate"]["estimate"] == 1.0
    assert m["rates"]["overall"]["optimal_action_rate"]["estimate"] == 0.0
    assert m["rates"]["overall"]["invalid_action_rate"]["estimate"] == 0.0


def test_ground_truth_flags_in_records(tmp_path):
    fake = [{"model_id": "perfect", "provider": "fake", "model": "o", "fake": {"behavior": "oracle"}},
            {"model_id": "alwaysN", "provider": "fake", "model": "c", "fake": {"behavior": "constant", "output": "N"}}]
    cfg = experiment_cfg(tmp_path, n_states=5, samples=2, fake_models=fake)
    s = run_experiment(cfg, provider_mode="fake", log=QUIET)
    for r in _records(s.run_dir):
        assert r["parse_ok"]
        assert r["valid_action"] == (r["parsed_action"] in r["valid_actions"])
        assert r["optimal_action"] == (r["parsed_action"] in r["optimal_actions"])
        if r["model_id"] == "perfect":
            assert r["optimal_action"]
    m = analyze_run(s.run_dir)["models"]["perfect"]
    assert m["rates"]["overall"]["optimal_action_rate"]["estimate"] == 1.0
    # A perfect policy has zero *quality* disagreement even where it splits ties.
    assert m["quality_disagreement"]["excess"]["estimate"] == 0.0
    assert m["quality_disagreement"]["cross_serializer"]["estimate"] == 0.0


def test_serializer_sensitive_fake_shows_positive_excess(tmp_path):
    fake = [{"model_id": "invariant", "provider": "fake", "model": "o",
             "fake": {"behavior": "constant", "output": "E"}},
            {"model_id": "sensitive", "provider": "fake", "model": "o",
             "fake": {"behavior": "oracle", "epsilon": {"default": 0.0, "json": 1.0}}}]
    cfg = experiment_cfg(tmp_path, n_states=8, samples=4, fake_models=fake)
    s = run_experiment(cfg, provider_mode="fake", log=QUIET)
    res = analyze_run(s.run_dir)["models"]
    assert res["invariant"]["exact_action_disagreement"]["excess"]["estimate"] == 0.0
    # JSON is uniform noise, which raises *both* same- and cross-serializer
    # disagreement; the excess is positive but well below 1 by construction.
    sens = res["sensitive"]
    assert sens["exact_action_disagreement"]["excess"]["estimate"] > 0.05
    assert sens["exact_action_disagreement"]["excess"]["ci_low"] > 0
    assert sens["exact_action_disagreement"]["permutation_test"]["excess_p_value_one_sided"] < 0.05
    assert sens["quality_disagreement"]["excess"]["estimate"] > 0
    assert sens["rates"]["by_serializer"]["json"]["optimal_action_rate"]["estimate"] < \
        sens["rates"]["by_serializer"]["key_value"]["optimal_action_rate"]["estimate"] == 1.0
    js_row = res["sensitive"]["pairwise_exact_disagreement"]["json"]
    assert js_row["key_value"]["estimate"] > res["sensitive"]["pairwise_exact_disagreement"]["key_value"][
        "predicates"]["estimate"]


class _Interrupting(ModelProvider):
    provider_name = "fake"

    def __init__(self, spec, stop_after):
        super().__init__(spec)
        self.inner = FakeProvider(spec)
        self.stop_after = stop_after
        self.calls = 0

    def generate(self, prompt, seed):
        if self.calls >= self.stop_after:
            raise KeyboardInterrupt
        self.calls += 1
        return self.inner.generate(prompt, seed)


def test_resume_after_interrupt_without_duplicates(tmp_path):
    cfg = experiment_cfg(tmp_path, n_states=3, samples=2)
    total = 3 * 4 * 2
    with pytest.raises(KeyboardInterrupt):
        run_experiment(cfg, provider_mode="fake", log=QUIET,
                       provider_factory=lambda spec, oc: _Interrupting(spec, stop_after=7))
    run_dir = next((tmp_path / "runs").iterdir())
    assert len(_records(run_dir)) == 7

    counting = []

    def factory(spec, oc):
        p = FakeProvider(spec)
        counting.append(p)
        return p

    s = run_experiment(cfg, provider_mode="fake", log=QUIET, provider_factory=factory)
    assert s.run_dir == run_dir
    assert s.already_complete == 7 and s.new_ok == total - 7
    assert counting[0].calls == total - 7
    recs = _records(run_dir)
    assert len(recs) == total
    assert len({(r["state_id"], r["serializer_id"], r["model_id"], r["sample_index"]) for r in recs}) == total

    # Third run: nothing to do.
    s3 = run_experiment(cfg, provider_mode="fake", log=QUIET)
    assert s3.new_ok == 0 and len(_records(run_dir)) == total
    sessions = list(read_jsonl(run_dir / "sessions.jsonl"))
    assert [x["interrupted"] for x in sessions] == [True, False, False]


def test_interrupted_run_matches_uninterrupted_run(tmp_path):
    cfg_a = experiment_cfg(tmp_path / "a", n_states=3, samples=2)
    cfg_b = experiment_cfg(tmp_path / "b", n_states=3, samples=2)
    with pytest.raises(KeyboardInterrupt):
        run_experiment(cfg_a, provider_mode="fake", log=QUIET,
                       provider_factory=lambda spec, oc: _Interrupting(spec, stop_after=5))
    sa = run_experiment(cfg_a, provider_mode="fake", log=QUIET)
    sb = run_experiment(cfg_b, provider_mode="fake", log=QUIET)

    def outputs(d):
        return sorted((r["state_id"], r["serializer_id"], r["sample_index"], r["raw_output"]) for r in _records(d))

    assert outputs(sa.run_dir) == outputs(sb.run_dir)


class _Flaky(ModelProvider):
    provider_name = "fake"

    def __init__(self, spec, fail_first):
        super().__init__(spec)
        self.inner = FakeProvider(spec)
        self.fail_first = fail_first
        self.calls = 0

    def generate(self, prompt, seed):
        self.calls += 1
        if self.calls <= self.fail_first:
            return GenerationResult(None, None, error="connection refused",
                                    attempts=[{"attempt": 0, "error": "connection refused"}])
        return self.inner.generate(prompt, seed)


def test_error_cells_are_logged_and_retried_on_resume(tmp_path):
    cfg = experiment_cfg(tmp_path, n_states=2, samples=1)
    s1 = run_experiment(cfg, provider_mode="fake", log=QUIET,
                        provider_factory=lambda spec, oc: _Flaky(spec, fail_first=3))
    assert s1.new_errors == 3 and s1.remaining == 3
    errs = [r for r in _records(s1.run_dir) if r["status"] == "error"]
    assert len(errs) == 3 and all(r["raw_output"] is None and r["parse_ok"] is None for r in errs)
    s2 = run_experiment(cfg, provider_mode="fake", log=QUIET)
    assert s2.new_ok == 3 and s2.remaining == 0
    summary = analyze_run(s2.run_dir)
    assert summary["record_counts"]["error_records"] == 3
    assert summary["record_counts"]["cells_with_only_errors"] == 0
    assert summary["models"]["fake-a"]["n_generations"] == 8


def test_truncated_tail_is_quarantined(tmp_path):
    cfg = experiment_cfg(tmp_path, n_states=2, samples=1)
    s = run_experiment(cfg, provider_mode="fake", log=QUIET)
    gen = s.run_dir / "generations.jsonl"
    lines = gen.read_text().splitlines(keepends=True)
    gen.write_text("".join(lines[:-1]) + lines[-1][:40])  # simulate crash mid-write
    log = GenerationLog(gen)
    assert log.recovered_tail is not None
    assert gen.read_text().endswith("\n")
    assert (s.run_dir / "generations.jsonl.partial_tail").exists()
    s2 = run_experiment(cfg, provider_mode="fake", log=QUIET)
    assert s2.new_ok == 1
    assert len(_records(s.run_dir)) == 8


def test_changed_config_cannot_append_to_existing_run(tmp_path):
    cfg = experiment_cfg(tmp_path, n_states=2, samples=1)
    s = run_experiment(cfg, provider_mode="fake", log=QUIET)
    cfg2 = experiment_cfg(tmp_path, n_states=2, samples=2)
    with pytest.raises(RunConfigMismatch):
        run_experiment(cfg2, provider_mode="fake", run_id=s.run_id, log=QUIET)
    # Default (content-addressed) run id simply creates a separate run.
    s2 = run_experiment(cfg2, provider_mode="fake", log=QUIET)
    assert s2.run_dir != s.run_dir


def test_states_snapshot_matches_bank(tmp_path):
    cfg = experiment_cfg(tmp_path, n_states=3, samples=1)
    s = run_experiment(cfg, provider_mode="fake", log=QUIET)
    bank, _ = load_state_bank(cfg.state_bank.path)
    snap = list(read_jsonl(s.run_dir / "states.jsonl"))
    assert snap == [r.to_json_dict() for r in bank[:3]]
    conf = json.loads((s.run_dir / "config.json").read_text())
    assert conf["identity"]["parser"] == "strict_exact_label/v1"
    assert [x["id"] for x in conf["identity"]["serializers"]] == list(cfg.serializers)


def test_make_provider_dispatch():
    gen = {"temperature": 0.5, "top_p": 1.0, "max_tokens": 4}
    assert make_provider(ModelSpec.from_dict({"model_id": "f", "provider": "fake", "model": "x"}, gen),
                         OllamaConfig()).provider_name == "fake"
    assert make_provider(ModelSpec.from_dict({"model_id": "o", "provider": "ollama", "model": "x"}, gen),
                         OllamaConfig()).provider_name == "ollama"


def test_cli_end_to_end(tmp_path, capsys):
    cfg_path = tmp_path / "cfg.json"
    raw = json.loads(open("configs/state_interface_tiny.json").read())
    raw["state_bank"]["path"] = str(tmp_path / "bank.jsonl")
    raw["output_dir"] = str(tmp_path / "runs")
    cfg_path.write_text(json.dumps(raw))
    assert cli_main(["generate-states", "--config", str(cfg_path)]) == 0
    assert cli_main(["validate", "--config", str(cfg_path)]) == 0
    assert "VALIDATION PASSED" in capsys.readouterr().out
    assert cli_main(["run", "--config", str(cfg_path), "--provider", "fake"]) == 0
    run_dir = next((tmp_path / "runs").iterdir())
    assert cli_main(["analyze", "--run", str(run_dir), "--bootstrap", "50", "--permutations", "20"]) == 0
    assert "Representation sensitivity" in capsys.readouterr().out
    # No ollama models in the tiny config: refusing is the right behavior.
    with pytest.raises(ValueError):
        cli_main(["run", "--config", str(cfg_path), "--provider", "ollama"])


def test_cli_large_real_run_requires_yes(tmp_path, capsys):
    cfg_path = tmp_path / "cfg.json"
    raw = json.loads(open("configs/state_interface_poc.json").read())
    raw["state_bank"].update(path=str(tmp_path / "bank.jsonl"), n_states=30)
    raw["output_dir"] = str(tmp_path / "runs")
    cfg_path.write_text(json.dumps(raw))
    assert cli_main(["generate-states", "--config", str(cfg_path)]) == 0
    assert cli_main(["run", "--config", str(cfg_path), "--provider", "ollama"]) == 2
    assert cli_main(["run", "--config", str(cfg_path), "--provider", "hf"]) == 2
    assert "--yes" in capsys.readouterr().out
    assert not (tmp_path / "runs").exists()


def test_failed_preflight_creates_no_run_dir(tmp_path):
    from state_interface.models.base import ProviderError

    class Unreachable(FakeProvider):
        def preflight(self):
            raise ProviderError("cannot reach")

    cfg = experiment_cfg(tmp_path, n_states=2, samples=1)
    with pytest.raises(ProviderError):
        run_experiment(cfg, provider_mode="fake", log=QUIET, provider_factory=lambda s, o: Unreachable(s))
    assert not (tmp_path / "runs").exists()


def test_stratified_subset_is_deterministic_and_proportional(tmp_path):
    from helpers import tiny_bank_cfg

    from state_interface.config import ConfigError, ExperimentConfig
    from state_interface.evaluators.matched_state import stratified_subset
    from state_interface.state_bank import generate_state_bank

    records, _ = generate_state_bank(tiny_bank_cfg(tmp_path / "b.jsonl", n_states=40, base_seed=5))
    keys = ("difficulty_class", "has_tied_optimal", "branching_3plus")
    a = stratified_subset(records, 10, keys)
    assert [r.state_id for r in a] == [r.state_id for r in stratified_subset(records, 10, keys)]
    assert len(a) == 10 and len({r.state_id for r in a}) == 10
    assert [r.bank_index for r in a] == sorted(r.bank_index for r in a)
    # Each stratum gets floor or ceil of its proportional share.
    full = Counter(tuple((r.metadata["difficulty_class"], r.metadata["has_tied_optimal"],
                          r.metadata["branching_factor"] >= 3)) for r in records)
    sub = Counter(tuple((r.metadata["difficulty_class"], r.metadata["has_tied_optimal"],
                         r.metadata["branching_factor"] >= 3)) for r in a)
    for k, c in full.items():
        share = 10 * c / 40
        assert int(share) <= sub.get(k, 0) <= int(share) + 1
    # Within a stratum: earliest bank states first.
    for k in sub:
        members = [r.bank_index for r in records if (r.metadata["difficulty_class"], r.metadata["has_tied_optimal"],
                                                      r.metadata["branching_factor"] >= 3) == k]
        chosen = [r.bank_index for r in a if (r.metadata["difficulty_class"], r.metadata["has_tied_optimal"],
                                              r.metadata["branching_factor"] >= 3) == k]
        assert chosen == members[: len(chosen)]
    with pytest.raises(ValueError):
        stratified_subset(records, 41, keys)
    raw = json.loads(open("configs/state_interface_tiny.json").read())
    raw["state_subset"] = {"n_states": 4, "stratify_by": ["nonexistent"]}
    with pytest.raises(ConfigError):
        ExperimentConfig.from_dict(raw)
    raw["state_subset"] = {"n_states": 4, "stratify_by": ["difficulty_class"]}
    raw["max_states"] = 3
    with pytest.raises(ConfigError):
        ExperimentConfig.from_dict(raw)


def test_subset_run_identity_records_selected_states(tmp_path):
    cfg = experiment_cfg(tmp_path, n_states=8, samples=1,
                         state_subset={"n_states": 4, "stratify_by": ["difficulty_class"]})
    s = run_experiment(cfg, provider_mode="fake", log=QUIET)
    conf = json.loads((s.run_dir / "config.json").read_text())
    assert conf["identity"]["state_subset"]["n_states"] == 4
    assert len(list(read_jsonl(s.run_dir / "states.jsonl"))) == 4
    assert len({r["state_id"] for r in _records(s.run_dir)}) == 4


def test_state_blind_baselines_and_competence_gate(tmp_path):
    fake = [{"model_id": "always-E", "provider": "fake", "model": "c", "fake": {"behavior": "constant", "output": "E"}},
            {"model_id": "oracle", "provider": "fake", "model": "o", "fake": {"behavior": "oracle"}}]
    cfg = experiment_cfg(tmp_path, n_states=8, samples=3, fake_models=fake)
    s = run_experiment(cfg, provider_mode="fake", log=QUIET)
    res = analyze_run(s.run_dir)["models"]
    states = [json.loads(l) for l in open(s.run_dir / "states.jsonl")]

    e = res["always-E"]["state_blind_baselines"]
    # A constant-E model equals the constant-E and marginal-matched baselines exactly.
    exp_opt = sum("E" in st["ground_truth"]["optimal_actions"] for st in states) / 8
    exp_inv = sum("E" not in st["ground_truth"]["valid_actions"] for st in states) / 8
    assert e["baselines"]["constant_E"]["optimal_rate"]["estimate"] == pytest.approx(exp_opt)
    assert e["baselines"]["constant_E"]["invalid_rate"]["estimate"] == pytest.approx(exp_inv)
    assert e["baselines"]["constant_E"]["model_minus_baseline_optimal"]["estimate"] == pytest.approx(0)
    assert e["baselines"]["marginal_matched"]["model_minus_baseline_optimal"]["estimate"] == pytest.approx(0)
    assert e["model_marginal"] == {"E": 1.0}
    assert e["state_dependent_competence"] is False
    assert e["action_conditional_choice"]["E"]["when_optimal"]["p_choose"] in (1.0, None)

    uv = sum(len(st["ground_truth"]["optimal_actions"]) / len(st["ground_truth"]["valid_actions"]) for st in states) / 8
    o = res["oracle"]["state_blind_baselines"]
    assert o["baselines"]["uniform_valid"]["optimal_rate"]["estimate"] == pytest.approx(uv)
    assert o["baselines"]["uniform_valid"]["invalid_rate"]["estimate"] == 0.0
    assert o["beats_all_state_blind_baselines"] is True
    assert o["choice_tracks_state"] is True and o["state_dependent_competence"] is True
    report = (s.run_dir / "analysis" / "report.md").read_text()
    assert "Competence gate not met" in report  # printed for always-E
    assert res["always-E"]["action_distribution"]["overall"] == {"E": 8 * 4 * 3}


def test_compare_runs(tmp_path):
    from state_interface.analysis.compare import compare_runs

    a = experiment_cfg(tmp_path / "a", n_states=4, samples=2, state_subset={"n_states": 3, "stratify_by": ["difficulty_class"]})
    b = experiment_cfg(tmp_path / "b", n_states=4, samples=2, state_subset={"n_states": 3, "stratify_by": ["difficulty_class"]},
                       fake_models=[{"model_id": "fake-b", "provider": "fake", "model": "u", "fake": {"behavior": "uniform"}}])
    ra = run_experiment(a, provider_mode="fake", log=QUIET).run_dir
    rb = run_experiment(b, provider_mode="fake", log=QUIET).run_dir
    analyze_run(ra, bootstrap_samples=50, permutation_samples=20)
    analyze_run(rb, bootstrap_samples=50, permutation_samples=20)
    md = compare_runs([ra, rb])
    assert "| metric | fake-a | fake-b |" in md
    assert "Identical state set across runs: **True**" in md
    assert "Subgroup: detour" in md and "model − marginal_matched (optimal)" in md


class _BatchingFake(FakeProvider):
    """Fake that supports batching; outputs depend only on (prompt, seed), like the real sampler."""

    def __init__(self, spec, size=5, stop_after=None):
        super().__init__(spec)
        self.size, self.stop_after, self.batch_calls = size, stop_after, []

    def max_batch_size(self):
        return self.size

    def generate_batch(self, prompt, seeds):
        if self.stop_after is not None and len(self.batch_calls) >= self.stop_after:
            raise KeyboardInterrupt
        self.batch_calls.append(len(seeds))
        return [self.generate(prompt, s) for s in seeds]


def _strip(r):
    return {k: v for k, v in r.items() if k not in ("created_at", "run_id")}


def test_batched_evaluation_matches_sequential_records(tmp_path):
    cfg_a = experiment_cfg(tmp_path / "a", n_states=3, samples=5)
    cfg_b = experiment_cfg(tmp_path / "b", n_states=3, samples=5)
    seq = run_experiment(cfg_a, provider_mode="fake", log=QUIET)
    made = []

    def factory(spec, _o):
        made.append(_BatchingFake(spec, size=5))
        return made[-1]

    bat = run_experiment(cfg_b, provider_mode="fake", log=QUIET, provider_factory=factory)
    assert made[0].batch_calls == [5] * (3 * 4)  # one batch per (state, serializer)
    a = sorted((_strip(r) for r in _records(seq.run_dir)), key=lambda r: (r["state_id"], r["serializer_id"], r["sample_index"]))
    b = sorted((_strip(r) for r in _records(bat.run_dir)), key=lambda r: (r["state_id"], r["serializer_id"], r["sample_index"]))
    assert [r["generation_seed"] for r in a] == [r["generation_seed"] for r in b]
    assert [r["raw_output"] for r in a] == [r["raw_output"] for r in b]


def test_batched_resume_completes_partial_groups(tmp_path):
    cfg = experiment_cfg(tmp_path, n_states=2, samples=5)
    # interrupt a sequential run part-way through a (state, serializer) group
    with pytest.raises(KeyboardInterrupt):
        run_experiment(cfg, provider_mode="fake", log=QUIET,
                       provider_factory=lambda spec, oc: _Interrupting(spec, stop_after=7))
    made = []

    def factory(spec, _o):
        made.append(_BatchingFake(spec, size=5))
        return made[-1]

    s = run_experiment(cfg, provider_mode="fake", log=QUIET, provider_factory=factory)
    assert s.already_complete == 7 and s.remaining == 0
    assert made[0].batch_calls[0] == 3  # the partially-done group only regenerates its missing samples
    recs = _records(s.run_dir)
    assert len(recs) == 2 * 4 * 5
    assert len({(r["state_id"], r["serializer_id"], r["sample_index"]) for r in recs}) == 40


def test_hf_sampler_config_validation():
    from state_interface.config import ConfigError, ModelSpec

    gen = {"temperature": 0.7, "top_p": 0.95, "max_tokens": 8}
    with pytest.raises(ConfigError):
        ModelSpec.from_dict({"model_id": "m", "provider": "huggingface", "model": "x", "hf": {"batch_size": 5}}, gen)
    with pytest.raises(ConfigError):
        ModelSpec.from_dict({"model_id": "m", "provider": "huggingface", "model": "x", "hf": {"sampler": "magic"}}, gen)
    ok = ModelSpec.from_dict({"model_id": "m", "provider": "huggingface", "model": "x",
                              "hf": {"sampler": "per_row_seeded_batch/v2", "batch_size": 5}}, gen)
    assert ok.to_dict()["hf"]["sampler"] == "per_row_seeded_batch/v2"
    default = ModelSpec.from_dict({"model_id": "m", "provider": "huggingface", "model": "x"}, gen)
    assert "sampler" not in default.to_dict()["hf"] and "batch_size" not in default.to_dict()["hf"]
