"""workflow_env/v1: rules, exact ground truth, certified serializers, strict parsing, deterministic banks,
resumable runner and metrics (fake agents only; no model, no GPU)."""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from state_interface.workflow.env import (
    GeneratorConfig, Task, WorkflowState, all_actions, apply, generate_bank, ground_truth, is_legal, legal_actions,
)
from state_interface.workflow.metrics import analyze_run, state_excess
from state_interface.workflow.render import SERIALIZERS, DecodeError, certify, observation_facts, parse_final, prompt
from state_interface.workflow.run import RunConfig, classify, fake_first_legal, fake_oracle, run

BANK = "data/workflow_banks/workflow_calib_v1.jsonl"


def toy(**kw) -> WorkflowState:
    tasks = (Task("T1"), Task("T2", ("T1",), "P1"), Task("T3", ("T1",), None, ("P1",)), Task("T4", ("T2", "T3")))
    base = dict(tasks=tasks, perm_costs=(("P1", 2), ("P2", 1)), goal=("T4",), done=frozenset(), held=frozenset(), credits=2)
    base.update(kw)
    return WorkflowState(**base)


def test_legality_and_effects():
    s = toy()
    assert legal_actions(s) == ["RUN T1", "GRANT P1", "GRANT P2"]
    assert not is_legal(s, "RUN T2") and not is_legal(s, "RUN T9") and not is_legal(s, "FLY P1")
    s1 = apply(apply(s, "RUN T1"), "GRANT P1")
    assert s1.credits == 0 and s1.held == {"P1"} and not is_legal(s1, "GRANT P2")
    s2 = apply(s1, "RUN T3")  # T3 revokes P1
    assert s2.held == frozenset() and not is_legal(s2, "RUN T2")
    with pytest.raises(ValueError):
        apply(s, "RUN T4")


def test_ground_truth_ties_dead_ends_and_ordering_constraint():
    s = apply(toy(), "RUN T1")
    gt = ground_truth(s)
    # T2 needs P1, T3 revokes P1, and 2 credits pay for exactly one GRANT P1.
    # Plans of length 4: RUN T3, GRANT P1, RUN T2, RUN T4  or  GRANT P1, RUN T2, RUN T3, RUN T4.
    assert gt.shortest_distance == 4
    assert gt.optimal_actions == ("RUN T3", "GRANT P1")
    assert gt.dead_end_actions == ("GRANT P2",)  # wastes the credits needed for P1
    assert classify(s, "GRANT P2") == "dead_end"
    # ordering trap: after GRANT P1, running T3 before T2 revokes P1 with no credits left
    s2 = apply(s, "GRANT P1")
    assert ground_truth(s2).optimal_actions == ("RUN T2",) and ground_truth(s2).dead_end_actions == ("RUN T3",)
    assert classify(s2, "RUN T3") == "dead_end" and classify(s2, "RUN T4") == "illegal"
    assert classify(s2, None) == "parse_failure"
    # a legal, recoverable, non-optimal action
    s3 = WorkflowState(tasks=(Task("T1"), Task("T2", ("T1",))), perm_costs=(("P1", 1),), goal=("T2",), credits=1)
    assert classify(s3, "GRANT P1") == "suboptimal"
    # tie: two independent prerequisite tasks
    t = WorkflowState(tasks=(Task("T1"), Task("T2"), Task("T3", ("T1", "T2"))), perm_costs=(("P1", 1),), goal=("T3",))
    assert set(ground_truth(t).optimal_actions) == {"RUN T1", "RUN T2"}


def test_unsolvable_and_invalid_states_rejected():
    assert ground_truth(toy(credits=1)).shortest_distance is None
    with pytest.raises(ValueError):
        WorkflowState(tasks=(Task("T1", ("T2",)), Task("T2", ("T1",))), perm_costs=(("P1", 1),), goal=("T1",))
    with pytest.raises(ValueError):
        toy(goal=("T9",))


@pytest.fixture(scope="module")
def bank():
    return [json.loads(l) for l in Path(BANK).read_text().splitlines()]


def test_bank_ground_truth_and_certification(bank):
    for r in bank:
        s = WorkflowState.from_dict(r["state"])
        assert s.state_id() == r["state_id"] and ground_truth(s).to_dict() == r["ground_truth"]
        assert r["ground_truth"]["optimal_actions"] and len(r["ground_truth"]["legal_actions"]) >= 2
        facts = {SERIALIZERS[k].decode(certify(s, k)) for k in SERIALIZERS}
        assert facts == {observation_facts(s)}


def test_prompt_wrapper_identical_across_serializers(bank):
    s = WorkflowState.from_dict(bank[0]["state"])
    parts = [prompt(s, k).replace(certify(s, k), "<STATE>") for k in SERIALIZERS]
    assert len(set(parts)) == 1


def _mutations(text: str) -> list[str]:
    lines = text.split("\n")
    muts = []
    for i in range(len(lines)):
        muts.append("\n".join(lines[:i] + lines[i + 1:]))  # drop any line
    muts += [text.replace("T1", "T7", 1), text.replace("P1", "P3", 1), text + "\nhint: run T1 first",
             text.replace("2", "3", 1), text.replace("RUN", "GRANT", 1)]
    return muts


def test_every_mutation_is_caught(bank):
    for r in bank[:6]:
        s = WorkflowState.from_dict(r["state"])
        expected = observation_facts(s)
        for k, ser in SERIALIZERS.items():
            for m in _mutations(ser.render(s)):
                if m == ser.render(s):
                    continue
                try:
                    caught = ser.decode(m) != expected
                except (DecodeError, ValueError, KeyError, TypeError, AttributeError):
                    caught = True
                assert caught, (k, m)


def test_strict_parser_has_no_fallback(bank):
    s = WorkflowState.from_dict(bank[0]["state"])
    assert parse_final("thinking\nFINAL: RUN T1", s) == ("RUN T1", None)
    for bad in ["FINAL: run T1", "FINAL: RUN T1.", "**FINAL: RUN T1**", "RUN T1", "FINAL: RUN T99", "", None,
                "FINAL: RUN T1\nmore text"]:
        a, why = parse_final(bad, s)
        assert a is None and why
    assert parse_final("FINAL: " + all_actions(s)[-1], s)[0] == all_actions(s)[-1]


def test_bank_generation_is_deterministic_and_excludes():
    cfg = GeneratorConfig(name="t", base_seed=7, n_states=6)
    a, _ = generate_bank(cfg)
    b, _ = generate_bank(cfg)
    assert a == b
    c, _ = generate_bank(replace(cfg, exclude_hashes=frozenset(r["state_hash"] for r in a)))
    assert not {r["state_hash"] for r in a} & {r["state_hash"] for r in c}


def test_runner_resume_and_metrics(tmp_path):
    cfg = RunConfig(name="t", bank_path=BANK, serializers=("natural_language", "json", "key_value", "predicates"),
                    samples_per_cell=5, episodes_per_cell=2, seed=1, model_id="fake", n_states=4)
    agent = fake_oracle(epsilon=0.3, parse_fail=0.05, per_serializer_bias={"predicates": 0.3})
    out = run(cfg, agent, tmp_path / "a")
    full = (out / "episodes.jsonl").read_text()
    # interrupted run: keep only the first 30 samples, then resume
    out2 = tmp_path / "b" / out.name
    out2.mkdir(parents=True)
    shutil.copy(out / "config.json", out2 / "config.json")
    (out2 / "samples.jsonl").write_text("".join((out / "samples.jsonl").read_text().splitlines(True)[:30]))
    run(cfg, agent, tmp_path / "b")
    assert (out2 / "episodes.jsonl").read_text() == full
    assert sorted((out2 / "samples.jsonl").read_text().splitlines()) != []
    eps = [json.loads(l) for l in full.splitlines()]
    assert len(eps) == 4 * 4 * 2 and all(e["n_steps"] <= e["cap"] for e in eps)
    assert all(e["success"] == (e["final_distance"] == 0) for e in eps)
    res = analyze_run(out, n_perm=50)
    assert res["n_states"] == 4 and set(res["rates_by_serializer"]) == set(cfg.serializers)
    # a policy that ignores the serializer has zero expected excess; first-legal is deterministic -> exactly 0
    out3 = run(cfg, fake_first_legal(), tmp_path / "c")
    r3 = analyze_run(out3, n_perm=20)
    assert r3["exact"]["excess"] == 0 and r3["exact"]["same"] == 0
    assert all(e["success"] in (True, False) for e in map(json.loads, (out3 / "episodes.jsonl").read_text().splitlines()))


def test_state_excess_hand_example():
    same, cross, ex = state_excess({"a": ["X", "X"], "b": ["Y", "Y"]})
    assert (same, cross, ex) == (0.0, 1.0, 1.0)
    same, cross, ex = state_excess({"a": ["X", "Y"], "b": ["X", "Y"]})
    assert same == 1.0 and cross == 0.5 and ex == -0.5


def test_metric_detects_a_strong_serializer_effect(tmp_path):
    """Positive control: a fake agent that is near-random only under predicates gives a clearly positive excess."""
    cfg = RunConfig(name="pc", bank_path=BANK, serializers=("natural_language", "json", "key_value", "predicates"),
                    samples_per_cell=5, episodes_per_cell=1, seed=3, model_id="fake", n_states=24)
    out = run(cfg, fake_oracle(epsilon=0.0, per_serializer_bias={"predicates": 0.9}), tmp_path)
    res = analyze_run(out, n_perm=200)
    assert res["exact"]["excess"] > 0.05 and res["exact"]["excess_ci95"][0] > 0 and res["exact"]["p_one_sided"] < 0.01
    assert res["quality"]["excess"] > 0.05
