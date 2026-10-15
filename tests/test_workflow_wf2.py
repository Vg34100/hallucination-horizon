"""workflow interface wf2 (audit W1/W2 fixes): exact action labels, generator knobs, exact baselines,
feasibility criteria. Fake agents only; no model, no GPU."""

import hashlib
import itertools
import json
from pathlib import Path

import pytest

from state_interface.workflow.env import GeneratorConfig, Task, WorkflowState, all_actions, apply, generate_bank, ground_truth, legal_actions
from state_interface.workflow.feasibility import (
    bank_feasibility, independent_ground_truth, pilot_feasibility, random_policy_success, uniform_legal_optimal,
)
from state_interface.workflow.render import (
    INTERFACES, PROMPT_PREFIX, SERIALIZERS, SERIALIZERS_WF2, DecodeError, certify_wf2, observation_facts, prompt_wf2,
)
from state_interface.workflow.run import RunConfig, fake_oracle, run

BANK_V1 = "data/workflow_banks/workflow_calib_v1.jsonl"
BANK_V2 = "data/workflow_banks/workflow_calib_v2.jsonl"


def _bank(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines()]


def _states(path):
    return [WorkflowState.from_dict(r["state"]) for r in _bank(path)]


def test_wf2_labels_verbatim_in_every_format_and_wf1_predicates_was_not():
    for s in _states(BANK_V2) + _states(BANK_V1):
        for k in SERIALIZERS_WF2:
            text = certify_wf2(s, k)
            assert all(a in text for a in legal_actions(s)), k
    # the audit finding W1, kept as a regression record: wf1 predicates did not show the answer label
    s = _states(BANK_V1)[0]
    assert not all(a in SERIALIZERS["predicates"].render(s) for a in legal_actions(s))


def test_wf2_only_changes_predicates_legal_lines():
    for s in _states(BANK_V1)[:8]:
        for k in ("natural_language", "json", "key_value"):
            assert SERIALIZERS_WF2[k].render(s) == SERIALIZERS[k].render(s)
        a = SERIALIZERS["predicates"].render(s).split("\n")
        b = SERIALIZERS_WF2["predicates"].render(s).split("\n")
        assert len(a) == len(b)
        assert all(x == y for x, y in zip(a, b) if not x.startswith("legal_action("))


def test_wf2_decoders_exact_and_reject_wf1_style_and_mutations():
    for s in _states(BANK_V2)[:6]:
        expected = observation_facts(s)
        for k, r in SERIALIZERS_WF2.items():
            text = r.render(s)
            assert r.decode(text) == expected
            lines = text.split("\n")
            muts = ["\n".join(lines[:i] + lines[i + 1:]) for i in range(len(lines))]
            muts += [text.replace("RUN T1", "RUN T9", 1), text.replace("GRANT", "RUN", 1), text + "\nhint: run T1 first"]
            for m in muts:
                if m == text:
                    continue
                try:
                    caught = r.decode(m) != expected
                except (DecodeError, ValueError, KeyError, TypeError, AttributeError):
                    caught = True
                assert caught, (k, m)
    s = _states(BANK_V2)[0]
    with pytest.raises(DecodeError):
        SERIALIZERS_WF2["predicates"].decode(SERIALIZERS["predicates"].render(s))  # unquoted wf1 labels


def test_wf2_prompt_wrapper_identical_and_has_catalogue():
    for s in _states(BANK_V2)[:6]:
        parts = {prompt_wf2(s, k).replace(certify_wf2(s, k), "<STATE>") for k in SERIALIZERS_WF2}
        assert len(parts) == 1
        (p,) = parts
        assert p.startswith(PROMPT_PREFIX) and f"Available actions: {', '.join(all_actions(s))}\n" in p


def test_generator_defaults_reproduce_wf1_bank():
    m = json.loads(Path(BANK_V1).with_suffix(".manifest.json").read_text())
    b = m["bank"]
    recs, _ = generate_bank(GeneratorConfig(name=b["name"], base_seed=b["base_seed"], n_states=b["n_states"],
                                            min_distance=b["min_distance"], max_distance=b["max_distance"],
                                            dead_end_fraction=b["dead_end_fraction"]))
    text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in recs)
    assert hashlib.sha256(text.encode()).hexdigest() == m["jsonl_sha256"]


def test_v2_bank_regenerates_and_excludes_v1():
    m = json.loads(Path(BANK_V2).with_suffix(".manifest.json").read_text())
    b = m["bank"]
    v1 = frozenset(r["state_hash"] for r in _bank(BANK_V1))
    extra = {k: (tuple(v) if isinstance(v, list) else v) for k, v in b["generator"].items()}
    recs, _ = generate_bank(GeneratorConfig(name=b["name"], base_seed=b["base_seed"], n_states=b["n_states"],
                                            min_distance=b["min_distance"], max_distance=b["max_distance"],
                                            dead_end_fraction=b["dead_end_fraction"], exclude_hashes=v1, **extra))
    text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in recs)
    assert hashlib.sha256(text.encode()).hexdigest() == m["jsonl_sha256"]
    assert not {r["state_hash"] for r in recs} & v1


def _brute_random_legal_success(s: WorkflowState, cap: int) -> float:
    """Enumerate every legal-action sequence of length <= cap (stop at goal); weight by the policy's probability."""
    total = 0.0
    frontier = [(s, 1.0)]
    for _ in range(cap):
        nxt = []
        for st, p in frontier:
            if st.is_goal():
                total += p
                continue
            legal = legal_actions(st)
            for a in legal:
                nxt.append((apply(st, a), p / len(legal)))
        frontier = nxt
    return total + sum(p for st, p in frontier if st.is_goal())


def test_exact_random_policy_baseline_matches_enumeration():
    t = WorkflowState(tasks=(Task("T1"), Task("T2", ("T1",), "P1"), Task("T3", ("T1",), None, ("P1",)), Task("T4", ("T2", "T3"))),
                      perm_costs=(("P1", 2), ("P2", 1)), goal=("T4",), credits=2)
    for cap in range(0, 8):
        assert random_policy_success(t, cap) == pytest.approx(_brute_random_legal_success(t, cap))
    assert uniform_legal_optimal(t) == pytest.approx(len(ground_truth(t).optimal_actions) / len(legal_actions(t)))
    # catalogue policy can only be worse than the legal policy (illegal picks waste steps)
    assert random_policy_success(t, 8, catalogue=True) <= random_policy_success(t, 8) + 1e-12


def test_independent_solver_agrees_on_both_banks():
    for path in (BANK_V1, BANK_V2):
        for r in _bank(path):
            s = WorkflowState.from_dict(r["state"])
            gt = r["ground_truth"]
            assert independent_ground_truth(s) == (gt["shortest_distance"], sorted(gt["optimal_actions"]), sorted(gt["dead_end_actions"]))


def test_feasibility_criteria_v1_fails_v2_passes():
    f1 = bank_feasibility(_bank(BANK_V1), "wf1")
    assert not f1["all_pass"] and not f1["criteria"]["F1"]["pass"] and not f1["criteria"]["F4"]["legal_labels_verbatim_in_every_format"]
    f2 = bank_feasibility(_bank(BANK_V2), "wf2")
    assert f2["all_pass"], f2["criteria"]


def test_wf2_runner_identity_distinct_resume_and_pilot_check(tmp_path):
    base = dict(name="t", bank_path=BANK_V2, serializers=tuple(SERIALIZERS_WF2), samples_per_cell=5,
                episodes_per_cell=1, seed=1, model_id="fake", n_states=4)
    sha = hashlib.sha256(Path(BANK_V2).read_bytes()).hexdigest()
    assert RunConfig(**base).identity(sha) != RunConfig(**base, interface="wf2").identity(sha)
    cfg = RunConfig(**base, interface="wf2")
    agent = fake_oracle(epsilon=0.3, parse_fail=0.05)
    out = run(cfg, agent, tmp_path / "a")
    full = (out / "episodes.jsonl").read_text()
    out2 = tmp_path / "b" / out.name
    out2.mkdir(parents=True)
    (out2 / "config.json").write_text((out / "config.json").read_text())
    (out2 / "samples.jsonl").write_text("".join((out / "samples.jsonl").read_text().splitlines(True)[:17]))
    run(cfg, agent, tmp_path / "b")
    assert (out2 / "episodes.jsonl").read_text() == full
    pc = pilot_feasibility(out, BANK_V2, n_boot=200)
    assert set(pc["criteria"]) == {"P1", "P2", "P3", "P4"} and pc["n_states"] == 4
    assert INTERFACES["wf2"]["template"] in (out / "config.json").read_text()
