"""State-clustered statistics for episode outcomes.

The start state is the experimental unit. ``outcomes`` is a list with one
mapping per start state, ``{serializer: [episode outcome, ...]}``. Episodes of
one start state are exchangeable across serializer labels under the null that
the serializer does not change the episode-outcome distribution. That gives
the state-stratified permutation tests below.
"""

from __future__ import annotations

import random
from typing import Any, Callable, Mapping, Sequence

from state_interface.analysis.metrics import estimate, mean_stat, permutation_test, state_disagreement

Outcomes = Sequence[Mapping[str, Sequence[Any]]]


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs)


def serializer_means(outcomes: Outcomes, sers: Sequence[str]) -> dict[str, float]:
    """Mean over states of the per-cell mean outcome (each state weighs equally)."""
    return {s: _mean([_mean([float(v) for v in o[s]]) for o in outcomes]) for s in sers}


def format_effect_statistic(outcomes: Outcomes, sers: Sequence[str]) -> float:
    """Between-serializer spread of the state-averaged outcome: sum_a (M_a - mean M)^2."""
    m = serializer_means(outcomes, sers)
    grand = _mean(list(m.values()))
    return sum((v - grand) ** 2 for v in m.values())


def _permute(o: Mapping[str, Sequence[Any]], sers: Sequence[str], rng: random.Random) -> dict[str, list[Any]]:
    pooled = [v for s in sers for v in o[s]]
    rng.shuffle(pooled)
    out, i = {}, 0
    for s in sers:
        out[s] = pooled[i : i + len(o[s])]
        i += len(o[s])
    return out


def _p_upper(obs: float, null: Sequence[float]) -> float:
    return (1 + sum(v >= obs - 1e-12 for v in null)) / (1 + len(null))


def format_effect_test(outcomes: Outcomes, sers: Sequence[str], n_perm: int, rng: random.Random) -> dict[str, Any]:
    """Omnibus state-stratified permutation test of a serializer main effect."""
    obs = format_effect_statistic(outcomes, sers)
    null = [format_effect_statistic([_permute(o, sers, rng) for o in outcomes], sers) for _ in range(n_perm)]
    return {"statistic": obs, "null_mean": _mean(null) if null else None,
            "p_value": _p_upper(obs, null) if null else None, "n_permutations": n_perm}


def labels(outcomes: Outcomes, fn: Callable[[Any], str]) -> list[dict[str, list[str]]]:
    return [{s: [fn(v) for v in vs] for s, vs in o.items()} for o in outcomes]


def excess_by_state(groups: Sequence[Mapping[str, Sequence[str]]], sers: Sequence[str]) -> list[tuple[float, float]]:
    """(same, cross) disagreement per state (unbiased estimators of POC v2)."""
    out = []
    for g in groups:
        same, cross, _ = state_disagreement(g, sers)
        if same is not None and cross is not None:
            out.append((same, cross))
    return out


def success_excess_test(outcomes: Outcomes, sers: Sequence[str], n_perm: int, rng: random.Random) -> dict[str, Any]:
    """POC v2's excess-disagreement estimand applied to binary episode success."""
    g = labels(outcomes, lambda v: "success" if v else "failure")
    perm = permutation_test(g, sers, n_perm, rng, min_js_samples=10**9, categories=("success", "failure"))
    return {"statistic": perm["excess_observed"], "null_mean": perm["excess_null_mean"],
            "p_value": perm["excess_p_value_one_sided"], "n_permutations": n_perm}


def excess_test(groups: Sequence[Mapping[str, Sequence[str]]], sers: Sequence[str], n_perm: int,
                rng: random.Random, categories: Sequence[str]) -> dict[str, Any]:
    perm = permutation_test(groups, sers, n_perm, rng, min_js_samples=10**9, categories=categories)
    return {"statistic": perm["excess_observed"], "null_mean": perm["excess_null_mean"],
            "p_value": perm["excess_p_value_one_sided"], "n_permutations": n_perm}


def est_mean(values: Sequence[float], B: int, level: float, rng: random.Random) -> dict[str, Any]:
    return estimate(list(values), mean_stat, B, level, rng)


def est_stat(units: Sequence[Any], stat: Callable[[Sequence[Any]], float | None], B: int, level: float,
             rng: random.Random) -> dict[str, Any]:
    return estimate(list(units), stat, B, level, rng)
