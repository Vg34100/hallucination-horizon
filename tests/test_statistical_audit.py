"""Pre-launch statistical audit of the primary estimator (synthetic, exact where possible).

Primary estimand per state with K formats and categorical output distributions p_a:
    excess = mean_{a<b} D(a,b) - mean_a D(a,a)
with D(a,a) = 1 - ||p_a||^2 (within-format, distinct pairs) and D(a,b) = 1 - p_a.p_b.
Population value: (1 / (K (K - 1))) * sum_{a<b} ||p_a - p_b||^2 (= 1/12 * sum for K = 4).
"""

import itertools
import math
import random

import pytest

from state_interface.analysis import metrics
from state_interface.analysis.metrics import (
    PARSE_FAILURE,
    between_disagreement,
    permutation_test,
    state_disagreement,
    within_disagreement,
)

SERS4 = ["nl", "json", "kv", "pred"]


def brute_within(xs):
    pairs = list(itertools.combinations(range(len(xs)), 2))  # unordered, distinct, no self-pairs
    return sum(xs[i] != xs[j] for i, j in pairs) / len(pairs), len(pairs)


def population_excess(dists):
    k = len(dists)
    cats = set().union(*dists)
    sq = sum(sum((p.get(c, 0) - q.get(c, 0)) ** 2 for c in cats) for p, q in itertools.combinations(dists, 2))
    return sq / (k * (k - 1))


# -------------------------------------------------------------- pair counts --
def test_five_samples_give_ten_distinct_unordered_pairs_and_match_brute_force():
    rng = random.Random(0)
    for _ in range(500):
        xs = [rng.choice(["N", "S", "E", "W", PARSE_FAILURE]) for _ in range(5)]
        brute, n_pairs = brute_within(xs)
        assert n_pairs == 10
        assert within_disagreement(xs) == pytest.approx(brute)


def test_cross_uses_all_pairs_from_different_formats():
    rng = random.Random(1)
    for _ in range(500):
        a = [rng.choice("NSEW") for _ in range(5)]
        b = [rng.choice("NSEW") for _ in range(5)]
        brute = sum(x != y for x in a for y in b) / 25
        assert between_disagreement(a, b) == pytest.approx(brute)


def test_state_aggregation_weights_four_formats_and_six_pairs_equally():
    groups = {"nl": list("NNNNN"), "json": list("NNNNS"), "kv": list("SSSSS"), "pred": list("NSNSN")}
    same, cross, pw = state_disagreement(groups, SERS4)
    assert same == pytest.approx(sum(brute_within(groups[s])[0] for s in SERS4) / 4)
    assert cross == pytest.approx(sum(between_disagreement(groups[a], groups[b])
                                      for a, b in itertools.combinations(SERS4, 2)) / 6)


# ------------------------------------------------------- exact expectation --
def _exact_expected_excess(dists, n):
    """Exact E[excess] by enumerating every joint outcome (n samples per format)."""
    cats = sorted(set().union(*dists))
    per_format = []
    for p in dists:
        outs = []
        for xs in itertools.product(cats, repeat=n):
            pr = math.prod(p.get(x, 0.0) for x in xs)
            if pr:
                outs.append((list(xs), pr))
        per_format.append(outs)
    total = 0.0
    for combo in itertools.product(*per_format):
        pr = math.prod(c[1] for c in combo)
        same, cross, _ = state_disagreement({s: c[0] for s, c in zip(SERS4, combo)}, SERS4)
        total += pr * (cross - same)
    return total


@pytest.mark.parametrize("dists,n", [
    # known serializer-specific distributions (incl. a parse-failure category)
    ([{"N": 0.6, "S": 0.4}, {"N": 0.2, "S": 0.8}, {"N": 1.0}, {"N": 0.5, "S": 0.5}], 3),
    ([{"N": 0.5, "S": 0.3, PARSE_FAILURE: 0.2}, {"N": 0.1, "S": 0.6, PARSE_FAILURE: 0.3},
      {"N": 0.7, "S": 0.2, PARSE_FAILURE: 0.1}, {"N": 0.3, "S": 0.3, PARSE_FAILURE: 0.4}], 2),
    # invariant STOCHASTIC policy: identical non-degenerate distributions -> exactly 0
    ([{"N": 0.5, "S": 0.3, "E": 0.2}] * 4, 2),
    ([{"N": 0.3, "S": 0.7}] * 4, 3),
])
def test_excess_is_exactly_unbiased_for_population_formula(dists, n):
    assert _exact_expected_excess(dists, n) == pytest.approx(population_excess(dists), abs=1e-12)


def test_four_format_population_excess_is_one_twelfth_of_pairwise_squared_l2():
    rng = random.Random(3)
    for _ in range(200):
        dists = []
        for _ in range(4):
            w = [rng.random() for _ in range(5)]
            dists.append({c: x / sum(w) for c, x in zip("NSEW" + "P", w)})
        algebraic = (sum(1 - sum(dists[a][c] * dists[b][c] for c in dists[a]) for a, b in itertools.combinations(range(4), 2)) / 6
                     - sum(1 - sum(v * v for v in d.values()) for d in dists) / 4)
        l2 = sum(sum((dists[a][c] - dists[b][c]) ** 2 for c in dists[a]) for a, b in itertools.combinations(range(4), 2))
        assert algebraic == pytest.approx(l2 / 12)


# ------------------------------------------------- Monte Carlo at n = 5 --
def _simulate(dists, n_states, rng, n=5):
    vals = []
    for _ in range(n_states):
        groups = {s: rng.choices(list(d), weights=list(d.values()), k=n) for s, d in zip(SERS4, dists)}
        same, cross, _ = state_disagreement(groups, SERS4)
        vals.append(cross - same)
    m = sum(vals) / len(vals)
    se = (sum((v - m) ** 2 for v in vals) / (len(vals) - 1) / len(vals)) ** 0.5
    return m, se


def test_invariant_stochastic_policy_has_zero_mean_excess_at_five_samples():
    m, se = _simulate([{"N": 0.4, "S": 0.35, "E": 0.15, PARSE_FAILURE: 0.1}] * 4, 20000, random.Random(4))
    assert abs(m) < 4 * se


def test_known_serializer_distributions_recover_expected_excess_at_five_samples():
    dists = [{"N": 0.8, "S": 0.2}, {"N": 0.8, "S": 0.2}, {"N": 0.2, "S": 0.8}, {"N": 0.5, "W": 0.5}]
    m, se = _simulate(dists, 20000, random.Random(5))
    assert abs(m - population_excess(dists)) < 4 * se


# ------------------------------------------------------- permutation test --
def test_permutation_preserves_state_grouping_and_per_format_sample_counts(monkeypatch):
    rng = random.Random(6)
    states = [{s: [f"st{i}_{rng.randint(0, 2)}" for _ in range(rng.choice([3, 5]))] for s in SERS4} for i in range(6)]
    seen = []
    real = metrics.state_disagreement

    def spy(groups, sers):
        seen.append({s: list(v) for s, v in groups.items()})
        return real(groups, sers)

    monkeypatch.setattr(metrics, "state_disagreement", spy)
    cats = sorted({x for st in states for v in st.values() for x in v})
    permutation_test(states, SERS4, n_perm=25, rng=rng, min_js_samples=2, categories=cats)
    assert len(seen) == 6 * (1 + 25)
    for idx, g in enumerate(seen):
        orig = states[idx % 6]
        assert {s: len(v) for s, v in g.items()} == {s: len(v) for s, v in orig.items()}       # sizes preserved
        assert sorted(sum(g.values(), [])) == sorted(sum(orig.values(), []))                  # same state's outcomes only


def test_permutation_null_is_calibrated_under_invariant_policy():
    rng = random.Random(7)
    pvals = []
    for rep in range(40):
        states = [{s: rng.choices("NSE", weights=[0.5, 0.3, 0.2], k=5) for s in SERS4} for _ in range(30)]
        pvals.append(permutation_test(states, SERS4, 99, rng, 5)["excess_p_value_one_sided"])
    assert 0.3 < sum(pvals) / len(pvals) < 0.7          # roughly uniform under the null
    assert sum(p < 0.05 for p in pvals) <= 6            # no gross anti-conservatism


# -------------------------------------- bootstrap unit and parse failures --
def test_bootstrap_resamples_states_not_generations(tmp_path):
    import json

    from helpers import experiment_cfg

    from state_interface.analysis.run_analysis import analyze_run
    from state_interface.evaluators.matched_state import run_experiment

    cfg = experiment_cfg(tmp_path, n_states=4, samples=5)
    s = run_experiment(cfg, provider_mode="fake", log=lambda *_: None)
    m = analyze_run(s.run_dir, bootstrap_samples=50, permutation_samples=5)["models"]["fake-a"]
    assert m["n_generations"] == 4 * 4 * 5
    for block in ("exact_action_disagreement", "quality_disagreement"):
        assert m[block]["excess"]["n_states"] == 4  # resampling units are the 4 states, not 80 generations
    assert m["rates"]["overall"]["optimal_action_rate"]["n_states"] == 4


def test_parse_failure_is_its_own_outcome_and_never_an_action():
    from state_interface.analysis.metrics import action_outcome, quality_outcome

    pf = {"parse_ok": False, "parsed_action": None, "valid_action": None, "optimal_action": None}
    assert action_outcome(pf) == PARSE_FAILURE and quality_outcome(pf) == "parse_failure"
    inv = {"parse_ok": True, "parsed_action": "W", "valid_action": False, "optimal_action": False}
    assert action_outcome(inv) == "W" and quality_outcome(inv) == "invalid"
    # Identical parse-failure propensity across formats adds no expected excess (covered exactly above);
    # differing propensity is a real output-distribution difference and is reported separately.


def test_js_is_bitwise_reproducible_across_hash_seeds():
    import subprocess
    import sys

    code = ("import sys; sys.path.insert(0, 'src');"
            "from state_interface.analysis.metrics import js_divergence;"
            "p = {'N': 0.1, 'S': 0.2, 'E': 0.3, 'W': 0.15, '<parse_failure>': 0.25};"
            "q = {'W': 0.35, 'N': 0.3, '<parse_failure>': 0.05, 'S': 0.1, 'E': 0.2};"
            "print(repr(js_divergence(p, q)), repr(js_divergence(q, p)))")
    outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                           env={"PYTHONHASHSEED": str(seed)}).stdout for seed in (0, 1, 2, 3, 12345)}
    assert len(outs) == 1
