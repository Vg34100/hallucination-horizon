"""Hand-checkable metric examples."""

import math
import random

import pytest

from state_interface.analysis.metrics import (
    PARSE_FAILURE,
    action_outcome,
    between_disagreement,
    bootstrap_ci,
    empirical_distribution,
    js_divergence,
    mean_pairwise_js,
    mean_stat,
    permutation_test,
    quality_outcome,
    ratio_stat,
    retention_components,
    state_disagreement,
    within_disagreement,
)

SERS = ["a", "b"]


def test_within_disagreement_hand_values():
    assert within_disagreement(["N"]) is None
    assert within_disagreement(["N", "N"]) == 0.0
    assert within_disagreement(["N", "S"]) == 1.0
    # N,N,S: 3 pairs, 2 differ
    assert within_disagreement(["N", "N", "S"]) == pytest.approx(2 / 3)
    # N,N,S,S: 6 pairs, 4 differ
    assert within_disagreement(["N", "N", "S", "S"]) == pytest.approx(4 / 6)


def test_between_disagreement_hand_values():
    assert between_disagreement([], ["N"]) is None
    assert between_disagreement(["N", "N"], ["N"]) == 0.0
    assert between_disagreement(["N", "N"], ["S", "S"]) == 1.0
    # N,S vs N,N: 4 pairs, 2 differ
    assert between_disagreement(["N", "S"], ["N", "N"]) == pytest.approx(0.5)


def test_state_disagreement_serializer_flip():
    # Each serializer is perfectly consistent, but they disagree with each other.
    same, cross, pw = state_disagreement({"a": ["N", "N", "N"], "b": ["E", "E", "E"]}, SERS)
    assert same == 0.0 and cross == 1.0
    assert pw[("a", "a")] == 0.0 and pw[("a", "b")] == 1.0


def test_state_disagreement_pure_noise_identical_distributions():
    same, cross, _ = state_disagreement({"a": ["N", "S"], "b": ["N", "S"]}, SERS)
    assert same == 1.0 and cross == 0.5  # excess -0.5: small-n noise, unbiased only in expectation


def test_excess_is_unbiased_under_null():
    # Exact expectation by enumeration: both serializers draw iid from p.
    from itertools import product

    p = {"N": 0.5, "E": 0.3, PARSE_FAILURE: 0.2}
    n = 2
    exp_excess = 0.0
    for a in product(p, repeat=n):
        for b in product(p, repeat=n):
            prob = math.prod(p[x] for x in a) * math.prod(p[x] for x in b)
            same, cross, _ = state_disagreement({"a": list(a), "b": list(b)}, SERS)
            exp_excess += prob * (cross - same)
    assert exp_excess == pytest.approx(0.0, abs=1e-12)


def test_three_serializers_mean_over_pairs():
    groups = {"a": ["N", "N"], "b": ["N", "N"], "c": ["S", "S"]}
    same, cross, _ = state_disagreement(groups, ["a", "b", "c"])
    assert same == 0.0
    assert cross == pytest.approx((0 + 1 + 1) / 3)


def test_outcome_mappings_keep_parse_failures_separate():
    pf = {"parse_ok": False, "parsed_action": None, "valid_action": None, "optimal_action": None}
    assert action_outcome(pf) == PARSE_FAILURE
    assert quality_outcome(pf) == "parse_failure"
    ok = {"parse_ok": True, "parsed_action": "E", "valid_action": True, "optimal_action": False}
    assert action_outcome(ok) == "E" and quality_outcome(ok) == "valid_suboptimal"
    assert quality_outcome({**ok, "valid_action": False}) == "invalid"
    assert quality_outcome({**ok, "optimal_action": True}) == "optimal"


def test_ties_are_exact_disagreement_but_not_quality_disagreement():
    # Both S and E optimal: serializer a says S, b says E.
    exact = {"a": ["S", "S"], "b": ["E", "E"]}
    quality = {"a": ["optimal", "optimal"], "b": ["optimal", "optimal"]}
    assert state_disagreement(exact, SERS)[1] == 1.0
    assert state_disagreement(quality, SERS)[1] == 0.0


def test_js_divergence():
    p = {"N": 1.0}
    assert js_divergence(p, p) == 0.0
    assert js_divergence({"N": 1.0}, {"S": 1.0}) == pytest.approx(1.0)
    # JS({1/2,1/2},{1,0}) = H(3/4,1/4) - 1/2*H(1/2,1/2) = 0.811278 - 0.5
    h = -(0.75 * math.log2(0.75) + 0.25 * math.log2(0.25))
    assert js_divergence({"N": 0.5, "S": 0.5}, {"N": 1.0}) == pytest.approx(h - 0.5)


def test_mean_pairwise_js_requires_min_samples():
    g = {"a": ["N", "N"], "b": ["S", "S"]}
    assert mean_pairwise_js(g, SERS, min_samples=3) is None
    assert mean_pairwise_js(g, SERS, min_samples=2) == pytest.approx(1.0)


def test_empirical_distribution():
    d = empirical_distribution(["N", "N", "E", PARSE_FAILURE], ["N", "S", "E", "W", PARSE_FAILURE])
    assert d == {"N": 0.5, "S": 0.0, "E": 0.25, "W": 0.0, PARSE_FAILURE: 0.25}
    with pytest.raises(ValueError):
        empirical_distribution(["Q"], ["N"])


def test_retention_components_hand_values():
    # a: 2/2 optimal, b: 0/2 optimal
    c = retention_components({"a": (2, 2), "b": (0, 2)}, SERS)
    assert c["same"] == (1.0, 1.0)             # within a: always retained
    assert c["cross"] == (0.0, 1.0)            # a optimal -> b never optimal
    assert ratio_stat([c["same"]]) == 1.0 and ratio_stat([c["cross"]]) == 0.0
    # Both always optimal: retention 1 everywhere.
    c2 = retention_components({"a": (3, 3), "b": (3, 3)}, SERS)
    assert ratio_stat([c2["same"]]) == 1.0 and ratio_stat([c2["cross"]]) == 1.0


def test_bootstrap_ci_resamples_units():
    rng = random.Random(0)
    assert bootstrap_ci([0.5] * 10, mean_stat, 200, 0.95, rng) == (0.5, 0.5)
    lo, hi = bootstrap_ci([0.0] * 50 + [1.0] * 50, mean_stat, 2000, 0.95, rng)
    assert 0.35 < lo < 0.5 < hi < 0.65
    assert bootstrap_ci([], mean_stat, 10, 0.95, rng) == (None, None)


def test_permutation_test_detects_flip_and_not_null():
    rng = random.Random(1)
    flipped = [{"a": ["N"] * 3, "b": ["E"] * 3} for _ in range(20)]
    res = permutation_test(flipped, SERS, 200, rng, min_js_samples=3)
    assert res["excess_observed"] == 1.0
    assert res["excess_p_value_one_sided"] < 0.01
    assert res["js_observed"] == pytest.approx(1.0)

    gen = random.Random(2)
    null = [{s: [gen.choice("NE") for _ in range(4)] for s in SERS} for _ in range(40)]
    res0 = permutation_test(null, SERS, 200, rng, min_js_samples=3)
    assert res0["excess_p_value_one_sided"] > 0.01


def test_state_blind_policy_rates_hand_values():
    from state_interface.analysis.metrics import state_blind_policy_rates, uniform_valid_rates

    valid, optimal = ("N", "E"), ("E",)
    assert state_blind_policy_rates({"E": 1.0}, valid, optimal) == (1.0, 0.0)
    assert state_blind_policy_rates({"S": 1.0}, valid, optimal) == (0.0, 1.0)
    # 50% E, 25% W (invalid), 25% parse failure (neither optimal nor invalid)
    assert state_blind_policy_rates({"E": 0.5, "W": 0.25, PARSE_FAILURE: 0.25}, valid, optimal) == (0.5, 0.25)
    assert uniform_valid_rates(("N", "S", "E"), ("S", "E")) == (2 / 3, 0.0)
