"""Frozen POC v2 primary serializers: mechanical equivalence certification (no LLM judge)."""

import json

import pytest
from helpers import HAND_STATE, experiment_cfg, tiny_bank_cfg

from state_interface.evaluators.matched_state import experiment_identity, run_experiment
from state_interface.renderers import PRIMARY_SERIALIZERS, PRIMARY_SERIALIZERS_V2, get_renderer
from state_interface.renderers.base import legal_observation_facts
from state_interface.state import CanonicalGridState
from state_interface.state_bank import generate_state_bank
from state_interface.verification import verify_rendering, verify_states, verify_text

V2 = PRIMARY_SERIALIZERS_V2
EDGE = [
    HAND_STATE,
    CanonicalGridState(3, 3, (0, 0), (2, 2)),                                       # no walls
    CanonicalGridState(3, 3, (1, 1), (0, 0), ((1, 0), (0, 1), (2, 1), (1, 2))),     # boxed in: no legal action
    CanonicalGridState(12, 11, (11, 10), (0, 0), ((5, 5), (10, 3), (0, 10))),       # multi-digit coordinates
    CanonicalGridState(3, 2, (0, 0), (2, 1), ((1, 0),)),                            # exactly one wall
]


def _bank(tmp_path, n=40, seed=12):
    return [r.state for r in generate_state_bank(tiny_bank_cfg(tmp_path / "b.jsonl", n_states=n, base_seed=seed,
                                                               grid_sizes=[[4, 4], [5, 4], [5, 5], [7, 6]]))[0]]


def test_v2_refs_and_v1_untouched():
    assert [get_renderer(s).qualified_id for s in V2] == [
        "natural_language@v2", "json@v2", "key_value@v2", "predicates@v2"]
    assert [get_renderer(s).version for s in PRIMARY_SERIALIZERS] == ["v1"] * 4  # bare ids remain v1


def test_nl_v2_is_byte_identical_to_tested_candidate(tmp_path):
    cand, nl2 = get_renderer("natural_language_yup_legal"), get_renderer("natural_language@v2")
    for s in EDGE + _bank(tmp_path, n=120, seed=3):
        assert nl2.render(s) == cand.render(s)


@pytest.mark.parametrize("ref", V2)
def test_v2_certifies_on_many_states(tmp_path, ref):
    r = get_renderer(ref)
    for s in EDGE + _bank(tmp_path):
        res = verify_rendering(s, r)
        assert res.ok, res.describe()


def test_all_four_decode_to_the_same_observation_facts(tmp_path):
    for s in EDGE + _bank(tmp_path, n=30, seed=5):
        decoded = {ref: get_renderer(ref).decode(get_renderer(ref).render(s)) for ref in V2}
        assert len(set(decoded.values())) == 1
        assert next(iter(decoded.values())) == legal_observation_facts(s)
        assert any(f[0] == "legal_action" for f in legal_observation_facts(s)) or s is EDGE[2]


def test_wrapper_identical_and_certified_through_prompts(tmp_path):
    report = verify_states(EDGE + _bank(tmp_path, n=10), [get_renderer(r) for r in V2], "brief_reasoning_final/v1")
    assert report.ok, [f.describe() for f in report.failures] + report.wrapper_errors


# HAND_STATE: 4x3, canonical agent (0,1) goal (3,0) walls (2,0),(2,1) -> y-up agent (0,1) goal (3,2)
# walls (2,1),(2,2); legal N,S,E.
MUTATIONS = {
    "natural_language@v2": {
        "changed_agent": ("The agent is at (0, 1).", "The agent is at (1, 1)."),
        "changed_goal": ("The goal is at (3, 2).", "The goal is at (3, 1)."),
        "missing_wall": ("There are walls at (2, 1) and (2, 2).", "There is a wall at (2, 1)."),
        "extra_wall": ("There are walls at (2, 1) and (2, 2).", "There are walls at (2, 1), (2, 2), and (0, 0)."),
        "wrong_transform": ("The goal is at (3, 2).", "The goal is at (3, 0)."),  # canonical (unflipped) y
        "changed_dims": ("4 cells wide", "5 cells wide"),
        "changed_direction_semantics": ("Action N moves one cell north (y increases by 1).",
                                        "Action N moves one cell north (y decreases by 1)."),
        "missing_legal_action": ("position: N, S, E.", "position: N, E."),
        "extra_legal_action": ("position: N, S, E.", "position: N, S, E, W."),
        "different_legal_set": ("position: N, S, E.", "position: W."),
        "extra_hint": ("position: N, S, E.", "position: N, S, E.\nThe best action is E."),
    },
    "json@v2": {
        "changed_agent": ('"agent": [0, 1]', '"agent": [1, 1]'),
        "changed_goal": ('"goal": [3, 2]', '"goal": [3, 1]'),
        "missing_wall": ('"walls": [[2, 1], [2, 2]]', '"walls": [[2, 1]]'),
        "extra_wall": ('"walls": [[2, 1], [2, 2]]', '"walls": [[2, 1], [2, 2], [0, 0]]'),
        "wrong_transform": ('"goal": [3, 2]', '"goal": [3, 0]'),
        "changed_dims": ('"width": 4', '"width": 5'),
        "changed_direction_semantics": ('"N": {"dx": 0, "dy": 1}', '"N": {"dx": 0, "dy": -1}'),
        "missing_legal_action": ('"legal_actions": ["N", "S", "E"]', '"legal_actions": ["N", "E"]'),
        "extra_legal_action": ('"legal_actions": ["N", "S", "E"]', '"legal_actions": ["N", "S", "E", "W"]'),
        "different_legal_set": ('"legal_actions": ["N", "S", "E"]', '"legal_actions": ["W"]'),
        "extra_hint": ('"legal_actions": ["N", "S", "E"]', '"legal_actions": ["N", "S", "E"],\n  "best_action": "E"'),
    },
    "key_value@v2": {
        "changed_agent": ("agent: (0, 1)", "agent: (1, 1)"),
        "changed_goal": ("goal: (3, 2)", "goal: (3, 1)"),
        "missing_wall": ("- (2, 1)\n", ""),
        "extra_wall": ("- (2, 2)", "- (2, 2)\n- (0, 0)"),
        "wrong_transform": ("goal: (3, 2)", "goal: (3, 0)"),
        "changed_dims": ("grid_width: 4", "grid_width: 5"),
        "changed_direction_semantics": ("action_N: dx=0, dy=1", "action_N: dx=0, dy=-1"),
        "missing_legal_action": ("legal_actions: N, S, E", "legal_actions: N, E"),
        "extra_legal_action": ("legal_actions: N, S, E", "legal_actions: N, S, E, W"),
        "different_legal_set": ("legal_actions: N, S, E", "legal_actions: W"),
        "extra_hint": ("goal: (3, 2)", "goal: (3, 2)\nbest_action: E"),
    },
    "predicates@v2": {
        "changed_agent": ("agent_at(0, 1).", "agent_at(1, 1)."),
        "changed_goal": ("goal_at(3, 2).", "goal_at(3, 1)."),
        "missing_wall": ("wall(2, 1).\n", ""),
        "extra_wall": ("wall(2, 2).", "wall(2, 2).\nwall(0, 0)."),
        "wrong_transform": ("goal_at(3, 2).", "goal_at(3, 0)."),
        "changed_dims": ("grid_width(4).", "grid_width(5)."),
        "changed_direction_semantics": ("action_dy(N, 1).", "action_dy(N, -1)."),
        "missing_legal_action": ("legal_action(S).\n", ""),
        "extra_legal_action": ("legal_action(E).", "legal_action(E).\nlegal_action(W)."),
        "different_legal_set": ("legal_action(N).\nlegal_action(S).\nlegal_action(E).", "legal_action(W)."),
        "extra_hint": ("legal_action(E).", "legal_action(E).\nbest_action(E)."),
    },
}
CASES = [(ref, name, old, new) for ref, muts in MUTATIONS.items() for name, (old, new) in muts.items()]


def test_mutation_matrix_is_complete():
    names = set(next(iter(MUTATIONS.values())))
    assert names == {"changed_agent", "changed_goal", "missing_wall", "extra_wall", "wrong_transform", "changed_dims",
                     "changed_direction_semantics", "missing_legal_action", "extra_legal_action",
                     "different_legal_set", "extra_hint"}
    assert all(set(m) == names for m in MUTATIONS.values()) and set(MUTATIONS) == set(V2)


@pytest.mark.parametrize("ref,name,old,new", CASES, ids=[f"{c[0]}-{c[1]}" for c in CASES])
def test_v2_mutations_fail_certification(ref, name, old, new):
    r = get_renderer(ref)
    text = r.render(HAND_STATE)
    assert text.count(old) == 1, f"anchor for {name} must be unique"
    res = verify_text(HAND_STATE, r, text.replace(old, new, 1))
    assert not res.ok, f"{ref}/{name} was not detected"


def test_v2_identity_records_id_and_version(tmp_path):
    cfg = experiment_cfg(tmp_path, n_states=2, samples=2, serializers=list(V2))
    from state_interface.state_bank import load_state_bank

    _, manifest = load_state_bank(cfg.state_bank.path)
    ident = experiment_identity(cfg, cfg.fake_models, manifest)
    assert ident["serializers"] == [{"id": i, "version": "v2"} for i in ("natural_language", "json", "key_value", "predicates")]


def test_v1_and_v2_of_same_id_cannot_share_a_run(tmp_path):
    from state_interface.config import ConfigError

    with pytest.raises(ConfigError):
        experiment_cfg(tmp_path, n_states=2, samples=1, serializers=["json", "json@v2"])


def test_end_to_end_fake_run_with_v2_serializers(tmp_path):
    fake = [{"model_id": "fake", "provider": "fake", "model": "o",
             "fake": {"behavior": "oracle", "epsilon": 0.2, "prompt_template": "brief_reasoning_final/v1",
                      "answer_format": "final_line"}}]
    cfg = experiment_cfg(tmp_path, n_states=3, samples=5, serializers=list(V2), fake_models=fake,
                         prompt_template="brief_reasoning_final/v1", parser="final_line/v1")
    s = run_experiment(cfg, provider_mode="fake", log=lambda *_: None)
    recs = [json.loads(l) for l in open(s.run_dir / "generations.jsonl")]
    assert len(recs) == 3 * 4 * 5 and all(r["parse_ok"] for r in recs)
    assert {(r["serializer_id"], r["serializer_version"]) for r in recs} == {
        (i, "v2") for i in ("natural_language", "json", "key_value", "predicates")}
    from state_interface.analysis.run_analysis import analyze_run

    m = analyze_run(s.run_dir, bootstrap_samples=50, permutation_samples=10)["models"]["fake"]
    assert m["rates"]["overall"]["parse_failure_rate"]["estimate"] == 0
    assert m["exact_action_disagreement"]["excess"]["estimate"] is not None
