"""Pure metric functions on categorical outcomes.

Disagreement is the probability that two draws differ. Both estimators are
unbiased:

* within one serializer, over unordered pairs of *distinct* samples:
  ``1 - sum_c c(c-1) / (n(n-1))``;
* between serializers A and B, over all cross pairs:
  ``1 - sum_c a_c b_c / (n_A n_B)``.

If every serializer induces the same action distribution, the expected
cross-serializer disagreement equals the expected same-serializer
disagreement. So the expected *excess* (cross minus same) is 0 under the
null, whatever the noise level.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from itertools import combinations
from typing import Any, Callable, Mapping, Sequence, TypeVar

from state_interface.state import ACTIONS

PARSE_FAILURE = "<parse_failure>"
OUTCOME_CATEGORIES: tuple[str, ...] = (*ACTIONS, PARSE_FAILURE)
QUALITY_CATEGORIES: tuple[str, ...] = ("optimal", "valid_suboptimal", "invalid", "parse_failure")

T = TypeVar("T")


def action_outcome(record: Mapping[str, Any]) -> str:
    """Exact action outcome. A parse failure is its own category; it is never
    mapped to an action."""
    return record["parsed_action"] if record["parse_ok"] else PARSE_FAILURE


def quality_outcome(record: Mapping[str, Any]) -> str:
    if not record["parse_ok"]:
        return "parse_failure"
    if not record["valid_action"]:
        return "invalid"
    return "optimal" if record["optimal_action"] else "valid_suboptimal"


def within_disagreement(outcomes: Sequence[str]) -> float | None:
    n = len(outcomes)
    if n < 2:
        return None
    same_pairs = sum(c * (c - 1) for c in Counter(outcomes).values())
    return 1.0 - same_pairs / (n * (n - 1))


def between_disagreement(a: Sequence[str], b: Sequence[str]) -> float | None:
    if not a or not b:
        return None
    ca, cb = Counter(a), Counter(b)
    return 1.0 - sum(ca[k] * cb[k] for k in ca) / (len(a) * len(b))


def _mean(xs: Sequence[float | None]) -> float | None:
    vals = [x for x in xs if x is not None]
    return sum(vals) / len(vals) if vals else None


def state_disagreement(
    groups: Mapping[str, Sequence[str]], serializers: Sequence[str]
) -> tuple[float | None, float | None, dict[tuple[str, str], float | None]]:
    """Returns ``(same, cross, pairwise)`` for one state.

    ``same`` is the mean within-serializer disagreement over the
    serializers with at least 2 samples. ``cross`` is the mean over unordered
    serializer pairs. ``pairwise`` includes the diagonal ``(s, s)``.
    """
    pairwise: dict[tuple[str, str], float | None] = {}
    for s in serializers:
        pairwise[(s, s)] = within_disagreement(groups.get(s, ()))
    for a, b in combinations(serializers, 2):
        pairwise[(a, b)] = between_disagreement(groups.get(a, ()), groups.get(b, ()))
    same = _mean([pairwise[(s, s)] for s in serializers])
    cross = _mean([pairwise[(a, b)] for a, b in combinations(serializers, 2)])
    return same, cross, pairwise


def empirical_distribution(outcomes: Sequence[str], categories: Sequence[str]) -> dict[str, float]:
    n = len(outcomes)
    c = Counter(outcomes)
    unknown = set(c) - set(categories)
    if unknown:
        raise ValueError(f"outcomes outside categories: {sorted(unknown)}")
    return {k: (c[k] / n if n else 0.0) for k in categories}


def js_divergence(p: Mapping[str, float], q: Mapping[str, float]) -> float:
    """Jensen-Shannon divergence, base 2 (range [0, 1])."""
    # sorted: set iteration order varies with per-process hash randomisation, which made the
    # float summation order (last-bit results) non-reproducible across processes
    keys = sorted(set(p) | set(q))
    total = 0.0
    for k in keys:
        pk, qk = p.get(k, 0.0), q.get(k, 0.0)
        mk = (pk + qk) / 2
        if pk > 0:
            total += 0.5 * pk * math.log2(pk / mk)
        if qk > 0:
            total += 0.5 * qk * math.log2(qk / mk)
    return max(0.0, total)


def mean_pairwise_js(
    groups: Mapping[str, Sequence[str]], serializers: Sequence[str], min_samples: int,
    categories: Sequence[str] = OUTCOME_CATEGORIES,
) -> float | None:
    eligible = [s for s in serializers if len(groups.get(s, ())) >= min_samples]
    if len(eligible) < 2:
        return None
    dists = {s: empirical_distribution(groups[s], categories) for s in eligible}
    return _mean([js_divergence(dists[a], dists[b]) for a, b in combinations(eligible, 2)])


# ----------------------------------------------------------------------
# Uncertainty: states are the resampling unit
# ----------------------------------------------------------------------
def percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        raise ValueError("empty")
    pos = (len(sorted_vals) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def bootstrap_ci(
    units: Sequence[T],
    stat: Callable[[Sequence[T]], float | None],
    n_boot: int,
    level: float,
    rng: random.Random,
) -> tuple[float | None, float | None]:
    """Percentile bootstrap CI that resamples whole units (states)."""
    n = len(units)
    if n == 0 or n_boot <= 0:
        return None, None
    vals = []
    for _ in range(n_boot):
        v = stat([units[rng.randrange(n)] for _ in range(n)])
        if v is not None:
            vals.append(v)
    if not vals:
        return None, None
    vals.sort()
    alpha = (1 - level) / 2
    return percentile(vals, alpha), percentile(vals, 1 - alpha)


def mean_stat(xs: Sequence[float | None]) -> float | None:
    return _mean(xs)


def estimate(
    units: Sequence[T],
    stat: Callable[[Sequence[T]], float | None],
    n_boot: int,
    level: float,
    rng: random.Random,
) -> dict[str, Any]:
    lo, hi = bootstrap_ci(units, stat, n_boot, level, rng)
    return {"estimate": stat(units), "ci_low": lo, "ci_high": hi, "n_states": len(units)}


def ratio_stat(pairs: Sequence[tuple[float, float]]) -> float | None:
    num = sum(p[0] for p in pairs)
    den = sum(p[1] for p in pairs)
    return num / den if den > 0 else None


# ----------------------------------------------------------------------
# Optimal-action retention
# ----------------------------------------------------------------------
def retention_components(
    optimal_counts: Mapping[str, tuple[int, int]], serializers: Sequence[str]
) -> dict[str, tuple[float, float]]:
    """Numerator/denominator pairs for one state.

    ``optimal_counts[s] = (k optimal samples, n samples)``.

    * ``same``: P(another draw from the *same* serializer is optimal | this
      draw is optimal), using distinct pairs;
    * ``cross``: P(a draw from a *different* serializer is optimal | this draw
      is optimal), over ordered serializer pairs.

    Summing numerators and denominators across states gives ratio estimates.
    """
    same_num = same_den = cross_num = cross_den = 0.0
    rates = {s: k / n for s, (k, n) in optimal_counts.items() if n > 0 and s in serializers}
    for s, (k, n) in optimal_counts.items():
        if s in serializers and n >= 2:
            same_num += k * (k - 1) / (n * (n - 1))
            same_den += k / n
    for a in rates:
        for b in rates:
            if a != b:
                cross_num += rates[a] * rates[b]
                cross_den += rates[a]
    return {"same": (same_num, same_den), "cross": (cross_num, cross_den)}


def pair_retention(pa: float, pb: float) -> tuple[float, float]:
    """Components for P(draw under b optimal | draw under a optimal)."""
    return pa * pb, pa


# ----------------------------------------------------------------------
# State-stratified permutation test (serializer labels exchangeable within
# each state under the null)
# ----------------------------------------------------------------------
def permutation_test(
    state_groups: Sequence[Mapping[str, Sequence[str]]],
    serializers: Sequence[str],
    n_perm: int,
    rng: random.Random,
    min_js_samples: int,
    categories: Sequence[str] = OUTCOME_CATEGORIES,
) -> dict[str, Any]:
    def excess_and_js(groups_list: Sequence[Mapping[str, Sequence[str]]]) -> tuple[float | None, float | None]:
        ex, js = [], []
        for g in groups_list:
            same, cross, _ = state_disagreement(g, serializers)
            if same is not None and cross is not None:
                ex.append(cross - same)
            js.append(mean_pairwise_js(g, serializers, min_js_samples, categories))
        return _mean(ex), _mean(js)

    obs_excess, obs_js = excess_and_js(state_groups)
    pooled = [([o for s in serializers for o in g.get(s, ())], [len(g.get(s, ())) for s in serializers])
              for g in state_groups]
    null_ex: list[float] = []
    null_js: list[float] = []
    for _ in range(n_perm):
        permuted = []
        for outcomes, sizes in pooled:
            shuffled = list(outcomes)
            rng.shuffle(shuffled)
            g, i = {}, 0
            for s, size in zip(serializers, sizes):
                g[s] = shuffled[i : i + size]
                i += size
            permuted.append(g)
        e, j = excess_and_js(permuted)
        if e is not None:
            null_ex.append(e)
        if j is not None:
            null_js.append(j)

    def p_upper(obs: float | None, null: list[float]) -> float | None:
        if obs is None or not null:
            return None
        return (1 + sum(v >= obs - 1e-12 for v in null)) / (1 + len(null))

    return {
        "n_permutations": n_perm,
        "excess_observed": obs_excess,
        "excess_null_mean": _mean(null_ex),
        "excess_p_value_one_sided": p_upper(obs_excess, null_ex),
        "js_observed": obs_js,
        "js_null_mean": _mean(null_js),
        "js_excess_over_null": (obs_js - _mean(null_js)) if obs_js is not None and null_js else None,
        "js_p_value_one_sided": p_upper(obs_js, null_js),
    }


# ----------------------------------------------------------------------
# State-blind baselines (reporting only; never used to filter runs)
# ----------------------------------------------------------------------
def state_blind_policy_rates(
    policy: Mapping[str, float], valid: Sequence[str], optimal: Sequence[str]
) -> tuple[float, float]:
    """(optimal rate, invalid rate) at one state for a policy that ignores the
    state. ``policy`` maps outcomes (action labels and optionally
    ``PARSE_FAILURE``) to probabilities. Parse-failure mass counts as neither
    optimal nor invalid, matching the model's quality categories."""
    opt = sum(p for a, p in policy.items() if a in optimal)
    inv = sum(p for a, p in policy.items() if a != PARSE_FAILURE and a not in valid)
    return opt, inv


def uniform_valid_rates(valid: Sequence[str], optimal: Sequence[str]) -> tuple[float, float]:
    return len(set(optimal)) / len(valid), 0.0
