"""Capability-decomposition calibration components."""

import json

import pytest
from helpers import HAND_STATE, tiny_bank_cfg

from state_interface.analysis.capability import capability_report
from state_interface.analysis.run_analysis import analyze_run
from state_interface.config import ConfigError, ExperimentConfig, load_config
from state_interface.evaluators.matched_state import run_experiment
from state_interface.optimal_actions import compute_ground_truth
from state_interface.parsing import parse_legal_set, parse_legal_set_lenient
from state_interface.prompts import build_prompt
from state_interface.renderers import PRIMARY_SERIALIZERS, get_renderer
from state_interface.state import CanonicalGridState
from state_interface.state_bank import generate_state_bank, write_state_bank
from state_interface.verification import verify_rendering, verify_text

QUIET = lambda *_: None  # noqa: E731
FRAMES = ("natural_language_rowcol", "natural_language_yup")


# -------------------------------------------------- coordinate interfaces --
def test_frames_are_calibration_only():
    assert not set(FRAMES) & set(PRIMARY_SERIALIZERS)


@pytest.mark.parametrize("sid", FRAMES)
def test_frames_round_trip_on_many_states(tmp_path, sid):
    records, _ = generate_state_bank(tiny_bank_cfg(tmp_path / "b.jsonl", n_states=40, base_seed=4,
                                                   grid_sizes=[[3, 6], [6, 3], [5, 5], [12, 11]]))
    for r in records + [type(records[0])(**{**records[0].__dict__})]:
        assert verify_rendering(r.state, get_renderer(sid)).ok
    assert verify_rendering(CanonicalGridState(3, 3, (0, 0), (2, 2)), get_renderer(sid)).ok  # no walls
    assert verify_rendering(CanonicalGridState(3, 2, (0, 0), (2, 1), ((1, 0),)), get_renderer(sid)).ok


def test_yup_coordinates_are_mechanically_flipped():
    text = get_renderer("natural_language_yup").render(HAND_STATE)  # height 3
    assert "The agent is at (0, 1)." in text          # (0,1) -> (0, 3-1-1)
    assert "The goal is at (3, 2)." in text           # (3,0) -> (3, 2)
    assert "Position (0, 0) is the south-west corner." in text
    assert "Action N moves one cell north (y increases by 1)." in text


def test_rowcol_coordinates():
    text = get_renderer("natural_language_rowcol").render(HAND_STATE)
    assert "The agent is at (row 1, column 0)." in text
    assert "The goal is at (row 0, column 3)." in text
    assert "There are walls at (row 0, column 2) and (row 1, column 2)." in text


@pytest.mark.parametrize("sid,old,new", [
    # y-up text whose coordinates were NOT flipped (geometry would change)
    ("natural_language_yup", "The goal is at (3, 2).", "The goal is at (3, 0)."),
    ("natural_language_yup", "Position (0, 0) is the south-west corner.", "Position (0, 0) is the north-west corner."),
    ("natural_language_yup", "Action N moves one cell north (y increases by 1).",
     "Action N moves one cell north (y decreases by 1)."),
    ("natural_language_yup", "x increases toward the east and y increases toward the north.",
     "x increases toward the east and y increases toward the south."),
    # row/column transposed or wrong
    ("natural_language_rowcol", "The goal is at (row 0, column 3).", "The goal is at (row 3, column 0)."),
    ("natural_language_rowcol", "(row 1, column 2).", "(row 2, column 1)."),
    ("natural_language_rowcol", "Action N moves one cell north (the row number decreases by 1).",
     "Action N moves one cell north (the row number increases by 1)."),
    ("natural_language_rowcol", "The grid has 3 rows and 4 columns.", "The grid has 4 rows and 3 columns."),
    ("natural_language_rowcol", "There are walls at", "Hint: go east.\nThere are walls at"),
])
def test_frame_mutations_fail(sid, old, new):
    r = get_renderer(sid)
    text = r.render(HAND_STATE)
    assert old in text
    assert not verify_text(HAND_STATE, r, text.replace(old, new, 1)).ok


# ------------------------------------------------------------ bank options --
def test_direction_bank_is_aligned_balanced_unique(tmp_path):
    cfg = tiny_bank_cfg(tmp_path / "d.jsonl", n_states=20, base_seed=2, grid_sizes=[[5, 5], [6, 6]],
                        wall_densities=[0.1], min_distance=1, min_branching_factor=1, detour_fraction=None,
                        require_aligned_straight=True, balance_optimal_action=True)
    records, stats = generate_state_bank(cfg)
    labels = [r.ground_truth.optimal_actions for r in records]
    assert all(len(l) == 1 for l in labels)
    assert {a: sum(l == (a,) for l in labels) for a in "NSEW"} == {"N": 5, "S": 5, "E": 5, "W": 5}
    for r in records:
        s = r.state
        assert s.agent[0] == s.goal[0] or s.agent[1] == s.goal[1]
        assert r.ground_truth.shortest_distance == abs(s.agent[0] - s.goal[0]) + abs(s.agent[1] - s.goal[1])
    with pytest.raises(Exception):
        generate_state_bank(tiny_bank_cfg(tmp_path / "x.jsonl", n_states=6, balance_optimal_action=True))


def test_min_adjacent_walls(tmp_path):
    cfg = tiny_bank_cfg(tmp_path / "l.jsonl", n_states=15, base_seed=3, wall_densities=[0.3],
                        min_branching_factor=1, detour_fraction=None, min_adjacent_walls=1)
    for r in generate_state_bank(cfg)[0]:
        s = r.state
        assert any((s.agent[0] + dx, s.agent[1] + dy) in s.wall_set() for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)))


# ------------------------------------------------------------ legal parser --
@pytest.mark.parametrize("raw,expected", [
    ("checking...\nLEGAL: N, E", ("N", "E")),
    ("LEGAL: E, N", ("N", "E")),             # any order, normalised
    ("LEGAL: W", ("W",)),
    ("x\nLEGAL: N, S, E, W", ("N", "S", "E", "W")),
])
def test_legal_parser_accepts(raw, expected):
    r = parse_legal_set(raw)
    assert r.ok and r.action_set == expected and r.action is None


@pytest.mark.parametrize("raw", [None, "", "LEGAL: N,E", "LEGAL: N, N", "LEGAL: none", "LEGAL: north",
                                 "**LEGAL: N**", "LEGAL: N\nok", "legal: N", "LEGAL: X"])
def test_legal_parser_rejects(raw):
    r = parse_legal_set(raw)
    assert not r.ok and r.action_set is None


def test_legal_lenient_diagnostic():
    assert parse_legal_set_lenient("**LEGAL: N, e**") == "N,E"
    assert parse_legal_set_lenient("nothing") is None


def test_legal_template_has_no_goal_planning_request():
    p = build_prompt("STATE", "legal_moves_reasoning/v1")
    assert "LEGAL: <actions>" in p and "You do not need to plan a route to the goal." in p
    assert "reach the goal in as few moves" not in p


def test_task_parser_pairing_enforced():
    raw = json.loads(open("configs/state_interface_tiny.json").read())
    raw.update(task="legal_moves")
    with pytest.raises(ConfigError):
        ExperimentConfig.from_dict(raw)
    raw.update(task="next_action", parser="legal_set_final_line/v1")
    with pytest.raises(ConfigError):
        ExperimentConfig.from_dict(raw)


# ---------------------------------------------------------- end to end --
def _cfg(tmp_path, name, bank, serializer, template, parser, fake, task="next_action"):
    return ExperimentConfig.from_dict(json.loads(json.dumps({
        "name": name, "state_bank": bank.to_dict(), "serializers": [serializer], "prompt_template": template,
        "parser": parser, "task": task, "samples_per_cell": 3, "seed": 3,
        "generation": {"temperature": 0.7, "top_p": 0.95, "max_tokens": 64},
        "fake_models": [{"model_id": "fake", "provider": "fake", "model": "x", "fake": fake}],
        "output_dir": str(tmp_path / "runs"), "analysis": {"bootstrap_samples": 200, "permutation_samples": 10},
    })))


def test_end_to_end_capability_pipeline(tmp_path):
    dbank = tiny_bank_cfg(tmp_path / "dir.jsonl", n_states=8, base_seed=5, grid_sizes=[[5, 5]], wall_densities=[0.1],
                          min_distance=1, min_branching_factor=1, detour_fraction=None,
                          require_aligned_straight=True, balance_optimal_action=True)
    write_state_bank(dbank, *generate_state_bank(dbank))
    lbank = tiny_bank_cfg(tmp_path / "leg.jsonl", n_states=8, base_seed=6, wall_densities=[0.3],
                          min_branching_factor=1, detour_fraction=None, min_adjacent_walls=1)
    write_state_bank(lbank, *generate_state_bank(lbank))
    pbank = tiny_bank_cfg(tmp_path / "plan.jsonl", n_states=8, base_seed=7, grid_sizes=[[4, 4]], max_branching_factor=3)
    write_state_bank(pbank, *generate_state_bank(pbank))

    rsn = "brief_reasoning_final/v1"
    direction = {}
    for conv, ser in (("CURRENT_XY", "natural_language"), ("ROW_COLUMN", "natural_language_rowcol"),
                      ("Y_UP", "natural_language_yup")):
        fake = {"behavior": "oracle", "prompt_template": rsn, "answer_format": "final_line",
                "epsilon": 0.6 if conv == "CURRENT_XY" else 0.0}
        s = run_experiment(_cfg(tmp_path, f"d_{conv}", dbank, ser, rsn, "final_line/v1", fake), "fake", log=QUIET)
        analyze_run(s.run_dir)
        direction[conv] = s.run_dir
    m = json.loads((direction["ROW_COLUMN"] / "analysis" / "summary.json").read_text())["models"]["fake"]
    assert set(m["by_optimal_action"]) == {"N", "S", "E", "W"}
    assert all(v["n_states"] == 2 and v["optimal_rate"]["estimate"] == 1 for v in m["by_optimal_action"].values())

    legal = {}
    for conv, ser, eps in (("CURRENT_XY", "natural_language", 0.5), ("ROW_COLUMN", "natural_language_rowcol", 0.0)):
        fake = {"behavior": "oracle", "prompt_template": "legal_moves_reasoning/v1", "answer_format": "legal_line",
                "epsilon": eps}
        s = run_experiment(_cfg(tmp_path, f"l_{conv}", lbank, ser, "legal_moves_reasoning/v1",
                                "legal_set_final_line/v1", fake, task="legal_moves"), "fake", log=QUIET)
        summ = analyze_run(s.run_dir)
        legal[conv] = s.run_dir
        recs = [json.loads(l) for l in open(s.run_dir / "generations.jsonl")]
        assert all(r["task"] == "legal_moves" and r["parsed_action"] is None for r in recs)
        if eps == 0:
            lm = summ["models"]["fake"]
            assert lm["exact_set_accuracy"]["estimate"] == 1 and lm["precision_micro"]["estimate"] == 1
            assert all(r["legal_exact_match"] for r in recs)

    s = run_experiment(_cfg(tmp_path, "plan", pbank, "natural_language_rowcol", rsn, "final_line/v1",
                            {"behavior": "oracle", "prompt_template": rsn, "answer_format": "final_line"}), "fake", log=QUIET)
    analyze_run(s.run_dir)
    text, res = capability_report(direction, legal, s.run_dir)
    assert res["best_convention"] in ("ROW_COLUMN", "Y_UP")
    assert res["diagnostic1"]["ROW_COLUMN"]["passes"] and not res["diagnostic1"]["CURRENT_XY"]["passes"]
    assert res["diagnostic2"]["ROW_COLUMN"]["passes"] is True
    assert res["diagnostic3"]["passes"] is True
    assert "CALIBRATION ONLY" in text


def _write_summary(path, acc, pf=0.0):
    est = lambda x: {"estimate": x, "ci_low": x, "ci_high": x, "n_states": 10}  # noqa: E731
    overall = sum(acc.values()) / 4
    m = {"by_optimal_action": {a: {"optimal_rate": est(v), "action_distribution": {}} for a, v in acc.items()},
         "rates": {"overall": {"optimal_action_rate": est(overall), "parse_failure_rate": est(pf),
                               "invalid_action_rate": est(0.0)}}}
    (path / "analysis").mkdir(parents=True)
    (path / "analysis" / "summary.json").write_text(json.dumps({"models": {"m": m}}))
    return path


def test_q1_rule_on_hand_built_summaries(tmp_path):
    cur = _write_summary(tmp_path / "c", {"N": 0.2, "S": 0.9, "E": 1.0, "W": 0.95})
    fix = _write_summary(tmp_path / "f", {"N": 0.95, "S": 0.95, "E": 1.0, "W": 0.95})
    nofix = _write_summary(tmp_path / "n", {"N": 0.6, "S": 0.95, "E": 1.0, "W": 1.0})
    res = capability_report({"CURRENT_XY": cur, "ROW_COLUMN": fix, "Y_UP": nofix}, {})[1]
    assert res["q1_convention_is_main_cause"] is True and res["q1_closing_conventions"] == ["ROW_COLUMN"]
    assert res["best_convention"] == "ROW_COLUMN" and res["diagnostic3_gate_open"] is False  # no D2 run
    res2 = capability_report({"CURRENT_XY": cur, "Y_UP": nofix}, {})[1]
    assert res2["q1_convention_is_main_cause"] is False
    ok = _write_summary(tmp_path / "ok", {"N": 0.95, "S": 0.95, "E": 0.95, "W": 0.95})
    res3 = capability_report({"CURRENT_XY": ok}, {})[1]
    assert res3["q1_convention_is_main_cause"] is False  # no gap to explain


@pytest.mark.parametrize("name", ["direction_current_xy", "direction_row_column", "direction_y_up",
                                  "legal_current_xy", "legal_row_column", "legal_y_up", "planning_row_column",
                                  "planning_y_up", "planning_current_xy"])
def test_repo_capability_configs(name):
    cfg = load_config(f"configs/capability/{name}.json")
    assert cfg.state_bank.purpose.startswith("CALIBRATION ONLY")
    assert cfg.models[0].model == "Qwen/Qwen2.5-7B-Instruct" and len(cfg.serializers) == 1
    assert cfg.output_dir.endswith("capability")
