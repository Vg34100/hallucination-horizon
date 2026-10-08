"""Calibration-protocol components (ASCII serializer, reasoning templates,
final-line parser, bank options, calibration criterion, decision report)."""

import json

import pytest
from helpers import HAND_STATE, tiny_bank_cfg

from state_interface.analysis.calibration import calibration_report
from state_interface.analysis.run_analysis import analyze_run
from state_interface.config import ExperimentConfig, load_config
from state_interface.evaluators.matched_state import run_experiment
from state_interface.parsing import parse_action_final_line, parse_action_lenient_final
from state_interface.prompts import TEMPLATES, build_prompt, extract_state_block, render_observation
from state_interface.renderers import PRIMARY_SERIALIZERS, get_renderer
from state_interface.state import CanonicalGridState
from state_interface.state_bank import generate_state_bank, write_state_bank
from state_interface.verification import verify_rendering, verify_text

QUIET = lambda *_: None  # noqa: E731


# ------------------------------------------------------------ ASCII grid --
def test_ascii_is_not_a_primary_serializer():
    assert "ascii_grid" not in PRIMARY_SERIALIZERS


@pytest.mark.parametrize("state", [
    HAND_STATE,
    CanonicalGridState(3, 3, (0, 0), (2, 2)),
    CanonicalGridState(12, 3, (11, 2), (0, 0), ((5, 1), (10, 0))),
])
def test_ascii_round_trip(state):
    assert verify_rendering(state, get_renderer("ascii_grid")).ok


def test_ascii_golden_map_rows():
    text = get_renderer("ascii_grid").render(HAND_STATE)
    assert text.endswith("x:   0 1 2 3\ny=0: . . # G\ny=1: A . # .\ny=2: . . . .")


@pytest.mark.parametrize("old,new", [
    ("y=0: . . # G", "y=0: . . . G"),          # drop a wall
    ("y=2: . . . .", "y=2: . # . ."),          # add a wall
    ("y=1: A . # .", "y=1: . A # ."),          # move agent
    ("y=1: A . # .", "y=1: A . # A"),          # two agents
    ("y=0: . . # G", "y=0: . . # ."),          # no goal
    ("y=2: . . . .", "y=2: . . ."),            # short row
    ("y = 2 (south, bottom)", "y = 3 (south, bottom)"),  # orientation inconsistent
    ("y increases toward the south", "y increases toward the north"),
    ("Action E moves one cell east (x increases by 1)", "Action E moves one cell west (x decreases by 1)"),
    ("y=2: . . . .", "y=2: . . . .\nHint: go south"),
])
def test_ascii_mutations_fail_verification(old, new):
    r = get_renderer("ascii_grid")
    text = r.render(HAND_STATE)
    assert old in text
    assert not verify_text(HAND_STATE, r, text.replace(old, new, 1)).ok


# ----------------------------------------------------------- templates --
def test_existing_templates_unchanged():
    # The primary template text is frozen; calibration templates are additions.
    assert TEMPLATES["minimal_action_only/v1"][1].endswith(
        "Reply with exactly one action label (N, S, E, or W) and nothing else.")


def test_reasoning_template_shares_task_text_and_requires_final_line():
    p_min = build_prompt("STATE", "minimal_action_only/v1")
    p_rsn = build_prompt("STATE", "brief_reasoning_final/v1")
    assert p_min.split("STATE")[0] == p_rsn.split("STATE")[0]
    assert "FINAL: <action>" in p_rsn and "Legal moves" not in p_rsn
    assert extract_state_block(p_rsn, "brief_reasoning_final/v1") == "STATE"


def test_valid_actions_template_lists_legal_moves_in_fixed_order():
    obs = render_observation(HAND_STATE, get_renderer("natural_language"), "brief_reasoning_final_valid_actions/v1")
    assert "Legal moves from the agent's current position: N, S, E\n" in obs.prompt_text
    assert extract_state_block(obs.prompt_text, "brief_reasoning_final_valid_actions/v1") == obs.state_text
    with pytest.raises(ValueError):
        build_prompt("STATE", "brief_reasoning_final_valid_actions/v1")  # needs the state


# --------------------------------------------------------------- parser --
@pytest.mark.parametrize("raw,action", [
    ("The goal is east.\nFINAL: E", "E"),
    ("reasoning\n\nFINAL: S\n  ", "S"),
    ("FINAL: W", "W"),
])
def test_final_line_parser_accepts(raw, action):
    r = parse_action_final_line(raw)
    assert r.ok and r.action == action


@pytest.mark.parametrize("raw", [
    None, "", "E", "FINAL: E\nThat is my answer.", "**FINAL: E**", "FINAL: east", "final: E", "FINAL:E",
    "FINAL: E or S", "FINAL: X",
])
def test_final_line_parser_rejects_without_fallback(raw):
    r = parse_action_final_line(raw)
    assert not r.ok and r.action is None


def test_lenient_final_is_diagnostic_only():
    assert parse_action_lenient_final("**FINAL: E**") == "E"
    assert parse_action_lenient_final("Final answer: north") == "N"
    assert parse_action_lenient_final("no answer") is None


# ----------------------------------------------------------- bank options --
def test_calibration_bank_options(tmp_path):
    poc_like = tiny_bank_cfg(tmp_path / "poc.jsonl", n_states=30, base_seed=1, grid_sizes=[[4, 4]])
    write_state_bank(poc_like, *generate_state_bank(poc_like))
    cfg = tiny_bank_cfg(tmp_path / "cal.jsonl", n_states=20, base_seed=1, grid_sizes=[[4, 4]],
                        max_branching_factor=3, tied_fraction=0.25, detour_fraction=0.25,
                        exclude_banks=[str(tmp_path / "poc.jsonl")], purpose="calibration")
    records, stats = generate_state_bank(cfg)
    poc_hashes = {json.loads(l)["canonical_state_hash"] for l in open(tmp_path / "poc.jsonl")}
    assert not poc_hashes & {r.state_hash for r in records}
    assert stats["rejections"]["in_excluded_bank"] > 0  # same seed => overlaps were actually found and rejected
    assert all(2 <= r.metadata["branching_factor"] <= 3 for r in records)
    counts = stats["difficulty_class_counts"]
    assert sum(counts.values()) == 20 and counts["direct|unique"] >= counts["direct|tied"]
    assert cfg.to_dict()["purpose"] == "calibration"


def test_unset_bank_options_do_not_change_old_config_dicts():
    d = load_config("configs/state_interface_poc.json").state_bank.to_dict()
    assert not {"max_branching_factor", "tied_fraction", "exclude_banks", "purpose"} & set(d)


# ------------------------------------------------- criterion and report --
def _cal_cfg(tmp_path, name, serializer, template, parser, fake):
    bank = tiny_bank_cfg(tmp_path / "bank.jsonl", n_states=12, base_seed=9, grid_sizes=[[4, 4], [5, 5]],
                         max_branching_factor=3)
    if not (tmp_path / "bank.jsonl").exists():
        write_state_bank(bank, *generate_state_bank(bank))
    return ExperimentConfig.from_dict(json.loads(json.dumps({
        "name": name, "state_bank": bank.to_dict(), "serializers": [serializer], "prompt_template": template,
        "parser": parser, "samples_per_cell": 4, "seed": 3,
        "generation": {"temperature": 0.7, "top_p": 0.95, "max_tokens": 64},
        "fake_models": [{"model_id": "fake", "provider": "fake", "model": "x", "fake": fake}],
        "output_dir": str(tmp_path / "runs"),
        "analysis": {"bootstrap_samples": 300, "permutation_samples": 20},
    })))


def test_end_to_end_fake_calibration_and_decision(tmp_path):
    conds = {
        "CURRENT": ("natural_language", "minimal_action_only/v1", "strict_exact_label/v1",
                    {"behavior": "constant", "output": "E"}),
        "REASONING": ("natural_language", "brief_reasoning_final/v1", "final_line/v1",
                      {"behavior": "oracle", "prompt_template": "brief_reasoning_final/v1", "answer_format": "final_line"}),
        "ASCII": ("ascii_grid", "brief_reasoning_final/v1", "final_line/v1",
                  {"behavior": "oracle", "epsilon": 0.5, "prompt_template": "brief_reasoning_final/v1",
                   "answer_format": "final_line"}),
        "EXPLICIT_VALID": ("natural_language", "brief_reasoning_final_valid_actions/v1", "final_line/v1",
                           {"behavior": "constant", "output": "no idea"}),
    }
    runs = {}
    for cond, (ser, tpl, parser, fake) in conds.items():
        s = run_experiment(_cal_cfg(tmp_path, cond.lower(), ser, tpl, parser, fake), provider_mode="fake", log=QUIET)
        summary = analyze_run(s.run_dir)
        runs[cond] = s.run_dir
        m = summary["models"]["fake"]
        cc = m["state_blind_baselines"]["calibration_competence"]
        if cond == "CURRENT":       # constant policy: never competent, T == 0
            assert cc["calibration_competent"] is False
            assert cc["tracking_index"]["estimate"] == pytest.approx(0)
        if cond == "REASONING":     # perfect oracle through the final-line path
            assert m["rates"]["overall"]["parse_failure_rate"]["estimate"] == 0
            assert m["rates"]["overall"]["optimal_action_rate"]["estimate"] == 1
            assert cc["calibration_competent"] is True
            # single serializer: sensitivity metrics are undefined, not crashing
            assert m["exact_action_disagreement"]["excess"]["estimate"] is None
        if cond == "EXPLICIT_VALID":  # malformed output: parse failures, no fallback
            assert m["rates"]["overall"]["parse_failure_rate"]["estimate"] == 1
            assert cc["checks"]["parse_failure_rate_le_0.10"] is False
    text, result = calibration_report(runs, n_boot=200)
    assert result["identical_states"] is True
    assert result["competent"]["REASONING"] is True
    assert result["effects"]["A"]["optimal_rate_gain"]["estimate"] > 0
    assert result["effects"]["B"]["optimal_rate_gain"]["estimate"] < 0
    assert result["decision"] == "A"
    assert "NOT paper-evaluation data" in text


def test_all_incompetent_gives_D(tmp_path):
    runs = {}
    for cond in ("CURRENT", "REASONING"):
        tpl = "minimal_action_only/v1" if cond == "CURRENT" else "brief_reasoning_final/v1"
        parser = "strict_exact_label/v1" if cond == "CURRENT" else "final_line/v1"
        s = run_experiment(_cal_cfg(tmp_path, cond.lower(), "natural_language", tpl, parser,
                                    {"behavior": "constant", "output": "E" if cond == "CURRENT" else "FINAL: E"}),
                           provider_mode="fake", log=QUIET)
        analyze_run(s.run_dir)
        runs[cond] = s.run_dir
    assert calibration_report(runs, n_boot=100)[1]["decision"] == "D"


@pytest.mark.parametrize("cond", ["current", "reasoning", "ascii", "explicit_valid"])
def test_repo_calibration_configs(cond):
    cfg = load_config(f"configs/calibration/calib_{cond}.json")
    assert cfg.state_bank.purpose.startswith("CALIBRATION ONLY")
    assert len(cfg.serializers) == 1 and cfg.models[0].model == "Qwen/Qwen2.5-7B-Instruct"
    assert cfg.models[0].hf.revision == "a09a35458c702b33eeacc393d103063234e8bc28"
    assert cfg.output_dir.endswith("calibration")
