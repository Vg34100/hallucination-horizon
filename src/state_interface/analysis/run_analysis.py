"""Run-level analysis: per-state values, then state-clustered aggregates.

Every aggregate is a statistic over *states* (the matched experimental unit),
and its bootstrap CI resamples states. Per-state and per-cell tables are
always written, alongside the aggregates.
"""

from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Sequence

from state_interface.analysis.metrics import (
    PARSE_FAILURE,
    percentile,
    bootstrap_ci,
    state_blind_policy_rates,
    uniform_valid_rates,
    OUTCOME_CATEGORIES,
    QUALITY_CATEGORIES,
    action_outcome,
    empirical_distribution,
    estimate,
    mean_pairwise_js,
    mean_stat,
    pair_retention,
    permutation_test,
    quality_outcome,
    ratio_stat,
    retention_components,
    state_disagreement,
)
from state_interface.config import AnalysisConfig
from state_interface.results import dedupe_ok_records, read_jsonl
from state_interface.state import ACTIONS

ANALYSIS_VERSION = "poc_analysis/v4"  # v4: + supplementary diagnostics block (primary estimand and numbers unchanged)
PARSE_FAILURE_WARNING = 0.2


@dataclass
class StateResult:
    state_id: str
    bank_index: int
    metadata: dict[str, Any]
    exact: dict[str, list[str]]
    quality: dict[str, list[str]]
    same: float | None = None
    cross: float | None = None
    q_same: float | None = None
    q_cross: float | None = None
    pairwise: dict[tuple[str, str], float | None] = field(default_factory=dict)
    q_pairwise: dict[tuple[str, str], float | None] = field(default_factory=dict)
    js: float | None = None
    valid_actions: tuple[str, ...] = ()
    optimal_actions: tuple[str, ...] = ()

    @property
    def excess(self) -> float | None:
        return None if self.same is None or self.cross is None else self.cross - self.same

    @property
    def q_excess(self) -> float | None:
        return None if self.q_same is None or self.q_cross is None else self.q_cross - self.q_same

    def rate(self, category: str, serializer: str | None = None, quality: bool = True) -> float | None:
        groups = self.quality if quality else self.exact
        outs = groups.get(serializer, []) if serializer else [o for g in groups.values() for o in g]
        return sum(o == category for o in outs) / len(outs) if outs else None

    def optimal_counts(self) -> dict[str, tuple[int, int]]:
        return {s: (sum(o == "optimal" for o in outs), len(outs)) for s, outs in self.quality.items()}

    def optimality_spread(self, serializers: Sequence[str]) -> float | None:
        rates = [r for s in serializers if (r := self.rate("optimal", s)) is not None]
        return max(rates) - min(rates) if len(rates) >= 2 else None


def _distance_bin(d: int) -> str:
    return "02-03" if d <= 3 else "04-06" if d <= 6 else "07+"


def _fmt(x: float | None, nd: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def _fmt_est(e: dict[str, Any]) -> str:
    if e["estimate"] is None:
        return "n/a"
    if e["ci_low"] is None:
        return _fmt(e["estimate"])
    return f"{_fmt(e['estimate'])} [{_fmt(e['ci_low'])}, {_fmt(e['ci_high'])}]"


def build_state_results(
    records: list[dict[str, Any]], states_meta: dict[str, dict[str, Any]], serializers: Sequence[str],
    min_js_samples: int,
) -> dict[str, list[StateResult]]:
    by_model: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for r in records:
        by_model[r["model_id"]][r["state_id"]][r["serializer_id"]].append(r)
    out: dict[str, list[StateResult]] = {}
    for model_id, per_state in sorted(by_model.items()):
        results = []
        for state_id, per_ser in per_state.items():
            exact = {s: [action_outcome(r) for r in sorted(per_ser.get(s, []), key=lambda r: r["sample_index"])]
                     for s in serializers}
            quality = {s: [quality_outcome(r) for r in sorted(per_ser.get(s, []), key=lambda r: r["sample_index"])]
                       for s in serializers}
            meta = states_meta[state_id]
            sr = StateResult(state_id, meta["bank_index"], meta["metadata"], exact, quality,
                             valid_actions=tuple(meta["ground_truth"]["valid_actions"]),
                             optimal_actions=tuple(meta["ground_truth"]["optimal_actions"]))
            sr.same, sr.cross, sr.pairwise = state_disagreement(exact, serializers)
            sr.q_same, sr.q_cross, sr.q_pairwise = state_disagreement(quality, serializers)
            sr.js = mean_pairwise_js(exact, serializers, min_js_samples)
            results.append(sr)
        out[model_id] = sorted(results, key=lambda s: s.bank_index)
    return out


def _quantiles(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"n_states": 0}
    v = sorted(vals)
    q = lambda f: v[0] if len(v) == 1 else percentile(v, f)  # noqa: E731
    return {"n_states": len(v), "min": v[0], "q25": q(0.25), "median": q(0.5), "q75": q(0.75), "max": v[-1],
            "mean": sum(v) / len(v), "frac_positive": sum(x > 0 for x in v) / len(v),
            "frac_zero": sum(x == 0 for x in v) / len(v), "frac_negative": sum(x < 0 for x in v) / len(v)}


def supplementary_block(states: list[StateResult], serializers: Sequence[str], est: Callable) -> dict[str, Any]:
    """SUPPLEMENTARY diagnostics, specified before POC v2 results; never the primary estimand.

    * well-formed exact-action disagreement: the primary statistic recomputed after
      dropping parse-failure outputs, so formatting failures cannot drive it;
    * state-level distribution of the per-state excess, next to the aggregate mean.
    """
    wf_vals = []
    for s in states:
        wf = {ser: [o for o in s.exact.get(ser, []) if o != PARSE_FAILURE] for ser in serializers}
        same, cross, _ = state_disagreement(wf, serializers)
        kept = sum(len(v) for v in wf.values()) / max(1, sum(len(v) for v in s.exact.values()))
        wf_vals.append((s, same, cross, kept))
    usable = [(s, a, b) for s, a, b, _ in wf_vals if a is not None and b is not None]
    lookup = {id(s): (a, b) for s, a, b in usable}
    sub = [s for s, _, _ in usable]
    return {
        "note": "Supplementary diagnostics (pre-specified before POC v2 results); the primary estimand is unchanged.",
        "wellformed_exact_disagreement": {
            "same_serializer": est(lambda s: lookup[id(s)][0], sub),
            "cross_serializer": est(lambda s: lookup[id(s)][1], sub),
            "excess": est(lambda s: lookup[id(s)][1] - lookup[id(s)][0], sub),
            "mean_fraction_of_outputs_wellformed": sum(k for *_, k in wf_vals) / len(wf_vals) if wf_vals else None,
        },
        "state_level_excess": {
            "exact_action": _quantiles([s.excess for s in states if s.excess is not None]),
            "decision_quality": _quantiles([s.q_excess for s in states if s.q_excess is not None]),
            "wellformed_exact_action": _quantiles([b - a for _, a, b in usable]),
        },
    }


def record_diagnostics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Per model x serializer: parse failures, token-limit truncations, token counts (descriptive)."""
    out: dict[str, Any] = {}
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        groups[(r["model_id"], r["serializer_id"])].append(r)
    for (m, ser), rs in sorted(groups.items()):
        md = [r.get("provider_metadata") or {} for r in rs]
        tin = [x["input_tokens"] for x in md if "input_tokens" in x]
        tout = [x["new_tokens"] for x in md if "new_tokens" in x]
        trunc = [r for r, x in zip(rs, md) if x.get("stop_reason") == "length"]

        def stats(v: list[int]) -> dict[str, Any] | None:
            return {"mean": sum(v) / len(v), "median": percentile(sorted(v), 0.5), "max": max(v)} if v else None

        out.setdefault(m, {})[ser] = {
            "n": len(rs),
            "parse_failures": sum(not r["parse_ok"] for r in rs),
            "parse_failures_lenient_recoverable": sum((not r["parse_ok"]) and r.get("lenient_action") is not None for r in rs),
            "token_limit_truncations": len(trunc),
            "parse_failures_among_truncations": sum(not r["parse_ok"] for r in trunc),
            "input_tokens": stats(tin),
            "output_tokens": stats(tout),
        }
    return out


def by_optimal_action_block(states: list[StateResult], est: Callable) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for a in ACTIONS:
        sub = [s for s in states if s.optimal_actions == (a,)]
        if not sub:
            continue
        out[a] = {
            "n_states": len(sub),
            "optimal_rate": est_subset(est, sub, lambda s: s.rate("optimal")),
            "invalid_rate": est_subset(est, sub, lambda s: s.rate("invalid")),
            "parse_failure_rate": est_subset(est, sub, lambda s: s.rate("parse_failure")),
            "action_distribution": dict(sorted(Counter(o for s in sub for g in s.exact.values() for o in g).items())),
        }
    return out


def est_subset(est: Callable, sub: list[StateResult], fn: Callable[[StateResult], float | None]) -> dict[str, Any]:
    return est(fn, sub)


def state_blind_block(states: list[StateResult], est: Callable, rng: random.Random, B: int, L: float
                      ) -> dict[str, Any]:
    """Competence check: does the model beat policies that ignore the state?

    Pre-specified criterion (fixed before the Qwen pilot was analysed): the
    model shows *state-dependent competence* iff (1) the 95% paired
    state-clustered bootstrap CI of (model - baseline) optimal rate has a
    lower bound > 0 for EVERY state-blind baseline, and (2) for at least one
    action, P(choose a | a optimal) > P(choose a | a invalid).
    """
    pooled = Counter(o for s in states for g in s.exact.values() for o in g)
    total = sum(pooled.values())
    marginal = {a: c / total for a, c in pooled.items()} if total else {}
    policies: dict[str, Callable[[StateResult], tuple[float, float]]] = {
        **{f"constant_{a}": (lambda s, a=a: state_blind_policy_rates({a: 1.0}, s.valid_actions, s.optimal_actions))
           for a in ACTIONS},
        "uniform_valid": lambda s: uniform_valid_rates(s.valid_actions, s.optimal_actions),
        "uniform_label": lambda s: state_blind_policy_rates({a: 1 / len(ACTIONS) for a in ACTIONS},
                                                            s.valid_actions, s.optimal_actions),
        # Samples the model's own pooled action frequencies, independent of state.
        "marginal_matched": lambda s: state_blind_policy_rates(marginal, s.valid_actions, s.optimal_actions),
    }
    baselines: dict[str, Any] = {}
    competent_vs_all = True
    for name, fn in policies.items():
        diff = estimate([s.rate("optimal") - fn(s)[0] for s in states], mean_stat, B, L, rng)
        baselines[name] = {
            "optimal_rate": est(lambda s, fn=fn: fn(s)[0]),
            "invalid_rate": est(lambda s, fn=fn: fn(s)[1]),
            "model_minus_baseline_optimal": diff,
        }
        if diff["ci_low"] is None or diff["ci_low"] <= 0:
            competent_vs_all = False

    def choose_rate(s: StateResult, a: str) -> float:
        outs = [o for g in s.exact.values() for o in g]
        return sum(o == a for o in outs) / len(outs)

    conditional: dict[str, Any] = {}
    tracks_state = False
    for a in ACTIONS:
        cats = {
            "when_optimal": [s for s in states if a in s.optimal_actions],
            "when_valid_suboptimal": [s for s in states if a in s.valid_actions and a not in s.optimal_actions],
            "when_invalid": [s for s in states if a not in s.valid_actions],
        }
        conditional[a] = {k: {"p_choose": mean_stat([choose_rate(s, a) for s in v]) if v else None,
                              "n_states": len(v)} for k, v in cats.items()}
        po, pi = conditional[a]["when_optimal"]["p_choose"], conditional[a]["when_invalid"]["p_choose"]
        if po is not None and pi is not None and po > pi:
            tracks_state = True
    # ---- Calibration competence criterion (pre-specified before calibration data) ----
    rng_t = rng  # state-blind block's own seeded stream; baseline differences above are already drawn

    def tracking_index(sts: Sequence[StateResult]) -> float | None:
        diffs = []
        for a in ACTIONS:
            po = [choose_rate(s, a) for s in sts if a in s.optimal_actions]
            pi = [choose_rate(s, a) for s in sts if a not in s.valid_actions]
            if po and pi:
                diffs.append(sum(po) / len(po) - sum(pi) / len(pi))
        return sum(diffs) / len(diffs) if diffs else None

    t_lo, t_hi = bootstrap_ci(states, tracking_index, B, L, rng_t)
    consts = {a: baselines[f"constant_{a}"]["optimal_rate"]["estimate"] for a in ACTIONS}
    best_const = max(consts, key=lambda a: (consts[a], a))
    pf = mean_stat([s.rate("parse_failure") for s in states])
    best_diff = baselines[f"constant_{best_const}"]["model_minus_baseline_optimal"]
    marg_diff = baselines["marginal_matched"]["model_minus_baseline_optimal"]
    checks = {
        "parse_failure_rate_le_0.10": pf is not None and pf <= 0.10,
        "beats_best_constant": best_diff["ci_low"] is not None and best_diff["ci_low"] > 0,
        "beats_marginal_matched": marg_diff["ci_low"] is not None and marg_diff["ci_low"] > 0,
        "tracking_index_positive": t_lo is not None and t_lo > 0,
    }
    calibration = {
        "criterion": ("calibration-competent iff parse-failure rate <= 0.10 AND CI lower bound > 0 for "
                      "(model - best constant action) optimal rate AND for (model - marginal-matched) optimal rate "
                      "AND for the state-tracking index T = mean over actions of "
                      "[P(choose a | a optimal) - P(choose a | a invalid)] (T = 0 for any state-blind policy). "
                      "Uniform-valid is reported as a reference only."),
        "parse_failure_rate": pf,
        "best_constant_action": best_const,
        "model_minus_best_constant": best_diff,
        "model_minus_marginal_matched": marg_diff,
        "tracking_index": {"estimate": tracking_index(states), "ci_low": t_lo, "ci_high": t_hi,
                           "n_states": len(states)},
        "checks": checks,
        "calibration_competent": all(checks.values()),
    }
    return {
        "calibration_competence": calibration,
        "criterion": ("competent iff model-minus-baseline optimal-rate CI lower bound > 0 for every state-blind "
                      "baseline AND some action has P(choose|optimal) > P(choose|invalid)"),
        "model_marginal": marginal,
        "baselines": baselines,
        "action_conditional_choice": conditional,
        "beats_all_state_blind_baselines": competent_vs_all,
        "choice_tracks_state": tracks_state,
        "state_dependent_competence": competent_vs_all and tracks_state,
    }


def analyze_model(
    states: list[StateResult], serializers: Sequence[str], cfg: AnalysisConfig, rng: random.Random
) -> dict[str, Any]:
    B, L = cfg.bootstrap_samples, cfg.ci_level

    def est(values_fn: Callable[[StateResult], float | None], subset: list[StateResult] | None = None
            ) -> dict[str, Any]:
        units = [v for s in (subset if subset is not None else states) if (v := values_fn(s)) is not None]
        return estimate(units, mean_stat, B, L, rng)

    def est_with(r: random.Random) -> Callable[..., dict[str, Any]]:
        def _est(values_fn: Callable[[StateResult], float | None],
                 subset: list[StateResult] | None = None) -> dict[str, Any]:
            units = [v for st in (subset if subset is not None else states) if (v := values_fn(st)) is not None]
            return estimate(units, mean_stat, B, L, r)
        return _est

    n_gen = sum(len(o) for s in states for o in s.exact.values())
    rates_overall = {
        "parse_failure_rate": est(lambda s: s.rate("parse_failure")),
        "invalid_action_rate": est(lambda s: s.rate("invalid")),
        "valid_suboptimal_rate": est(lambda s: s.rate("valid_suboptimal")),
        "optimal_action_rate": est(lambda s: s.rate("optimal")),
    }
    rates_by_ser = {
        ser: {
            "parse_failure_rate": est(lambda s, ser=ser: s.rate("parse_failure", ser)),
            "invalid_action_rate": est(lambda s, ser=ser: s.rate("invalid", ser)),
            "optimal_action_rate": est(lambda s, ser=ser: s.rate("optimal", ser)),
            "n_generations": sum(len(s.exact.get(ser, [])) for s in states),
        }
        for ser in serializers
    }

    def disagreement_block(same_fn, cross_fn, excess_fn) -> dict[str, Any]:
        both = [s for s in states if excess_fn(s) is not None]
        return {
            "same_serializer": est(same_fn, both),
            "cross_serializer": est(cross_fn, both),
            "excess": est(excess_fn, both),
        }

    exact_block = disagreement_block(lambda s: s.same, lambda s: s.cross, lambda s: s.excess)
    quality_block = disagreement_block(lambda s: s.q_same, lambda s: s.q_cross, lambda s: s.q_excess)

    def matrix(attr: str) -> dict[str, dict[str, dict[str, Any]]]:
        m: dict[str, dict[str, dict[str, Any]]] = {a: {} for a in serializers}
        for a in serializers:
            for b in serializers:
                key = (a, b) if (a, b) in getattr(states[0], attr) else (b, a)
                m[a][b] = est(lambda s, key=key: getattr(s, attr).get(key))
        return m

    # Optimal-action retention (ratio estimators; bootstrap over states).
    comps = [retention_components(s.optimal_counts(), serializers) for s in states]
    retention = {
        "same_serializer": estimate([c["same"] for c in comps], ratio_stat, B, L, rng),
        "cross_serializer": estimate([c["cross"] for c in comps], ratio_stat, B, L, rng),
        "matrix": {},
    }
    for a in serializers:
        retention["matrix"][a] = {}
        for b in serializers:
            if a == b:
                continue
            units = []
            for s in states:
                pa, pb = s.rate("optimal", a), s.rate("optimal", b)
                if pa is not None and pb is not None:
                    units.append(pair_retention(pa, pb))
            retention["matrix"][a][b] = estimate(units, ratio_stat, B, L, rng)

    perm = permutation_test([s.exact for s in states], serializers, cfg.permutation_samples, rng,
                            cfg.min_samples_for_js)
    q_perm = permutation_test([s.quality for s in states], serializers, cfg.permutation_samples, rng,
                              cfg.min_samples_for_js, QUALITY_CATEGORIES)

    exploratory: dict[str, Any] = {}
    for label, key_fn in (
        ("by_tied_optimal", lambda s: "tied" if s.metadata["has_tied_optimal"] else "unique"),
        ("by_difficulty_class", lambda s: s.metadata["difficulty_class"]),
        ("by_greedy_misleading", lambda s: "misleading" if s.metadata["greedy_misleading"] else "aligned"),
        ("by_branching_factor", lambda s: str(s.metadata["branching_factor"])),
        ("by_distance_bin", lambda s: _distance_bin(s.metadata["shortest_distance"])),
    ):
        groups: dict[str, list[StateResult]] = defaultdict(list)
        for s in states:
            groups[key_fn(s)].append(s)
        exploratory[label] = {
            g: {
                "n_states": len(sub),
                "exact_excess": est(lambda s: s.excess, sub),
                "quality_excess": est(lambda s: s.q_excess, sub),
                "optimal_action_rate": est(lambda s: s.rate("optimal"), sub),
            }
            for g, sub in sorted(groups.items())
        }

    return {
        "n_states": len(states),
        "n_generations": n_gen,
        "action_distribution": {
            "overall": dict(sorted(Counter(o for s in states for g in s.exact.values() for o in g).items())),
            "by_serializer": {ser: dict(sorted(Counter(o for s in states for o in s.exact.get(ser, [])).items()))
                              for ser in serializers},
        },
        # Supplementary diagnostics: own RNG stream, so no primary number moves.
        "supplementary": supplementary_block(states, serializers, est_with(random.Random(f"{cfg.seed}|supplementary"))),
        # Accuracy split by the (unique) optimal action: the primary metric of the
        # direction diagnostic. Own RNG stream, like the state-blind block.
        "by_optimal_action": by_optimal_action_block(states, est_with(random.Random(f"{cfg.seed}|by_action"))),
        # Own RNG stream: adding this block must not shift any other metric's bootstrap draws.
        "state_blind_baselines": state_blind_block(states, est_with(random.Random(f"{cfg.seed}|state_blind")),
                                                   random.Random(f"{cfg.seed}|state_blind_diff"), B, L),
        "rates": {"overall": rates_overall, "by_serializer": rates_by_ser},
        "exact_action_disagreement": {**exact_block, "permutation_test": {
            k: perm[k] for k in ("n_permutations", "excess_observed", "excess_null_mean", "excess_p_value_one_sided")
        }},
        "quality_disagreement": {**quality_block, "permutation_test": {
            k: q_perm[k] for k in ("n_permutations", "excess_observed", "excess_null_mean",
                                   "excess_p_value_one_sided")
        }},
        "pairwise_exact_disagreement": matrix("pairwise"),
        "pairwise_quality_disagreement": matrix("q_pairwise"),
        "optimal_action_retention": retention,
        "optimality_spread": est(lambda s: s.optimality_spread(serializers)),
        "jensen_shannon": {
            "min_samples_per_serializer": cfg.min_samples_for_js,
            "mean_pairwise_js": est(lambda s: s.js),
            "permutation_null_mean": perm["js_null_mean"],
            "excess_over_null": perm["js_excess_over_null"],
            "p_value_one_sided": perm["js_p_value_one_sided"],
        },
        "exploratory": exploratory,
    }


def analyze_run(
    run_dir: str | Path, bootstrap_samples: int | None = None, permutation_samples: int | None = None
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    run_cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    if run_cfg["identity"].get("task") == "legal_moves":
        from state_interface.analysis.legal_moves import analyze_legal_run  # noqa: PLC0415

        return analyze_legal_run(run_dir, run_cfg, bootstrap_samples)
    acfg_dict = dict(run_cfg["analysis"])
    if bootstrap_samples is not None:
        acfg_dict["bootstrap_samples"] = bootstrap_samples
    if permutation_samples is not None:
        acfg_dict["permutation_samples"] = permutation_samples
    acfg = AnalysisConfig.from_dict(acfg_dict)
    serializers = [s["id"] for s in run_cfg["identity"]["serializers"]]
    states_meta = {r["state_id"]: r for r in read_jsonl(run_dir / "states.jsonl")}
    all_records = list(read_jsonl(run_dir / "generations.jsonl"))
    ok_records, dupes = dedupe_ok_records(all_records)
    ok_keys = {(r["state_id"], r["serializer_id"], r["model_id"], r["sample_index"]) for r in ok_records}
    error_records = [r for r in all_records if r.get("status") == "error"]
    unresolved_errors = {(r["state_id"], r["serializer_id"], r["model_id"], r["sample_index"])
                         for r in error_records} - ok_keys

    expected_per_model = len(states_meta) * len(serializers) * run_cfg["identity"]["samples_per_cell"]
    per_model_states = build_state_results(ok_records, states_meta, serializers, acfg.min_samples_for_js)
    rng = random.Random(acfg.seed)
    models = {}
    for model_id, states in per_model_states.items():
        m = analyze_model(states, serializers, acfg, rng)
        # Full metric set within each optimal-action tie class: on unique-optimal
        # states, exact-action and quality disagreement coincide up to
        # invalid/suboptimal distinctions; on tied states they can diverge.
        m["subgroups"] = {}
        for label, keep in (
            ("unique_optimal", lambda s: not s.metadata["has_tied_optimal"]),
            ("tied_optimal", lambda s: s.metadata["has_tied_optimal"]),
            ("detour", lambda s: s.metadata["difficulty_class"] == "detour"),
            ("direct", lambda s: s.metadata["difficulty_class"] == "direct"),
            ("greedy_misleading_EXPLORATORY", lambda s: s.metadata["greedy_misleading"]),
        ):
            sub_states = [s for s in states if keep(s)]
            if sub_states:
                sub = analyze_model(sub_states, serializers, acfg, rng)
                sub.pop("exploratory")
                sub.pop("state_blind_baselines")
                m["subgroups"][label] = sub
        m["supplementary"]["records_by_serializer"] = record_diagnostics(
            [r for r in ok_records if r["model_id"] == model_id]).get(model_id, {})
        m["coverage"] = {
            "expected_generations": expected_per_model,
            "ok_generations": m["n_generations"],
            "fraction_complete": m["n_generations"] / expected_per_model if expected_per_model else None,
        }
        models[model_id] = m

    summary = {
        "analysis_version": ANALYSIS_VERSION,
        "run_id": run_cfg["run_id"],
        "provider_mode": run_cfg["provider_mode"],
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "analysis_settings": acfg.to_dict(),
        "serializers": serializers,
        "outcome_categories": list(OUTCOME_CATEGORIES),
        "quality_categories": list(QUALITY_CATEGORIES),
        "record_counts": {
            "total_records": len(all_records),
            "ok_records_used": len(ok_records),
            "duplicate_ok_records_ignored": dupes,
            "error_records": len(error_records),
            "cells_with_only_errors": len(unresolved_errors),
        },
        "models": models,
    }
    out = run_dir / "analysis"
    out.mkdir(exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_tables(out, per_model_states, serializers)
    (out / "report.md").write_text(render_report(summary), encoding="utf-8")
    return summary


def _write_tables(out: Path, per_model: dict[str, list[StateResult]], serializers: Sequence[str]) -> None:
    with (out / "state_level.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model_id", "state_id", "bank_index", "shortest_distance", "n_optimal_actions",
                    "difficulty_class", "same_disagreement", "cross_disagreement", "excess",
                    "quality_same", "quality_cross", "quality_excess", "mean_pairwise_js",
                    "optimal_rate", "optimality_spread"])
        for model_id, states in per_model.items():
            for s in states:
                w.writerow([model_id, s.state_id, s.bank_index, s.metadata["shortest_distance"],
                            s.metadata["n_optimal_actions"], s.metadata["difficulty_class"],
                            s.same, s.cross, s.excess, s.q_same, s.q_cross, s.q_excess, s.js,
                            s.rate("optimal"), s.optimality_spread(serializers)])
    with (out / "cell_level.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model_id", "state_id", "serializer_id", "n", *[f"p_{c}" for c in OUTCOME_CATEGORIES],
                    *[f"q_{c}" for c in QUALITY_CATEGORIES]])
        for model_id, states in per_model.items():
            for s in states:
                for ser in serializers:
                    outs = s.exact.get(ser, [])
                    if not outs:
                        continue
                    pe = empirical_distribution(outs, OUTCOME_CATEGORIES)
                    qe = empirical_distribution(s.quality[ser], QUALITY_CATEGORIES)
                    w.writerow([model_id, s.state_id, ser, len(outs), *[pe[c] for c in OUTCOME_CATEGORIES],
                                *[qe[c] for c in QUALITY_CATEGORIES]])
    with (out / "action_distributions.jsonl").open("w", encoding="utf-8") as f:
        for model_id, states in per_model.items():
            for s in states:
                f.write(json.dumps({
                    "model_id": model_id, "state_id": s.state_id,
                    "counts": {ser: dict(Counter(s.exact[ser])) for ser in serializers},
                    "quality_counts": {ser: dict(Counter(s.quality[ser])) for ser in serializers},
                }, sort_keys=True) + "\n")
    with (out / "pairwise.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model_id", "serializer_a", "serializer_b", "exact_disagreement", "quality_disagreement",
                    "n_states"])
        for model_id, states in per_model.items():
            pairs = [(s, s) for s in serializers] + list(combinations(serializers, 2))
            for a, b in pairs:
                ex = [v for s in states if (v := s.pairwise.get((a, b))) is not None]
                qu = [v for s in states if (v := s.q_pairwise.get((a, b))) is not None]
                w.writerow([model_id, a, b, mean_stat(ex), mean_stat(qu), len(ex)])


def render_report(summary: dict[str, Any]) -> str:
    sers = summary["serializers"]
    lvl = int(summary["analysis_settings"]["ci_level"] * 100)
    lines = [f"# Matched-state analysis: `{summary['run_id']}`", ""]
    if summary["provider_mode"] == "fake":
        lines += ["> **FAKE PROVIDER RUN.** These numbers exercise the pipeline only and are not evidence "
                  "about any language model.", ""]
    rc = summary["record_counts"]
    lines += [
        f"Analysis `{summary['analysis_version']}`, generated {summary['generated_at']}. "
        f"Intervals are {lvl}% percentile bootstrap CIs resampling **states** "
        f"(B={summary['analysis_settings']['bootstrap_samples']}).",
        "",
        f"Records: {rc['total_records']} total, {rc['ok_records_used']} used, {rc['error_records']} transport-error "
        f"records, {rc['cells_with_only_errors']} cells with only errors, "
        f"{rc['duplicate_ok_records_ignored']} duplicates ignored.",
        "",
    ]
    for model_id, m in summary["models"].items():
        cov = m["coverage"]
        lines += [f"## Model `{model_id}`", "",
                  f"{m['n_states']} states, {m['n_generations']} generations "
                  f"({_fmt(cov['fraction_complete'], 3)} of planned).", ""]
        pf = m["rates"]["overall"]["parse_failure_rate"]["estimate"]
        if pf is not None and pf >= PARSE_FAILURE_WARNING:
            lines += [f"> **Warning:** parse-failure rate is {pf:.2f}. Parse failures are a single outcome category, "
                      "so the disagreement, excess and JS metrics below mostly measure agreement on *failing*, "
                      "not representation sensitivity among actions. Do not read low disagreement here as "
                      "serializer invariance.", ""]
        sb = m["state_blind_baselines"]
        lines += ["### Competence check: state-blind baselines", "",
                  f"Criterion (pre-specified): {sb['criterion']}.", "",
                  "| policy | optimal rate | invalid rate | model − policy (optimal) |", "|---|---|---|---|",
                  f"| **model** | {_fmt_est(m['rates']['overall']['optimal_action_rate'])} | "
                  f"{_fmt_est(m['rates']['overall']['invalid_action_rate'])} | |"]
        for name, b in sb["baselines"].items():
            lines.append(f"| {name} | {_fmt_est(b['optimal_rate'])} | {_fmt_est(b['invalid_rate'])} | "
                         f"{_fmt_est(b['model_minus_baseline_optimal'])} |")
        lines += ["", "| action | P(choose \\| optimal) | P(choose \\| valid-suboptimal) | P(choose \\| invalid) |",
                  "|---|---|---|---|"]
        for a, c in sb["action_conditional_choice"].items():
            lines.append(f"| {a} | " + " | ".join(
                f"{_fmt(c[k]['p_choose'])} (n={c[k]['n_states']})"
                for k in ("when_optimal", "when_valid_suboptimal", "when_invalid")) + " |")
        cc = sb["calibration_competence"]
        lines += ["", f"- calibration criterion: parse failure {_fmt(cc['parse_failure_rate'])}; model − best constant "
                  f"({cc['best_constant_action']}) {_fmt_est(cc['model_minus_best_constant'])}; model − marginal-matched "
                  f"{_fmt_est(cc['model_minus_marginal_matched'])}; tracking index T {_fmt_est(cc['tracking_index'])} "
                  f"-> **calibration-competent: {cc['calibration_competent']}** ({cc['checks']})"]
        lines += ["", f"- beats all state-blind baselines: **{sb['beats_all_state_blind_baselines']}**; "
                  f"choice tracks state: **{sb['choice_tracks_state']}**; "
                  f"state-dependent competence: **{sb['state_dependent_competence']}**",
                  "- action distribution: " + json.dumps(m["action_distribution"]["overall"]), ""]
        if not sb["state_dependent_competence"]:
            lines += ["> **Competence gate not met.** Representation-sensitivity metrics below describe variation "
                      "around a policy that does not demonstrably use the state; do not interpret them as "
                      "sensitivity of a state-dependent decision.", ""]
        if m.get("by_optimal_action"):
            lines += ["### Accuracy by (unique) optimal action", "",
                      "| optimal action | states | optimal rate | invalid | parse failure | choices |", "|---|---|---|---|---|---|"]
            for a, b in m["by_optimal_action"].items():
                lines.append(f"| {a} | {b['n_states']} | {_fmt_est(b['optimal_rate'])} | {_fmt_est(b['invalid_rate'])} | "
                             f"{_fmt_est(b['parse_failure_rate'])} | {json.dumps(b['action_distribution'])} |")
            lines.append("")
        lines += ["### Action-quality rates", "", "| serializer | parse failure | invalid | optimal |",
                  "|---|---|---|---|"]
        o = m["rates"]["overall"]
        lines.append(f"| all | {_fmt_est(o['parse_failure_rate'])} | {_fmt_est(o['invalid_action_rate'])} | "
                     f"{_fmt_est(o['optimal_action_rate'])} |")
        for ser in sers:
            r = m["rates"]["by_serializer"][ser]
            lines.append(f"| {ser} | {_fmt_est(r['parse_failure_rate'])} | {_fmt_est(r['invalid_action_rate'])} | "
                         f"{_fmt_est(r['optimal_action_rate'])} |")
        lines += ["", "### Representation sensitivity", "",
                  "| quantity | same-serializer | cross-serializer | excess (cross - same) | permutation p |",
                  "|---|---|---|---|---|"]
        for label, key in (("exact action", "exact_action_disagreement"), ("action quality", "quality_disagreement")):
            b = m[key]
            lines.append(f"| {label} disagreement | {_fmt_est(b['same_serializer'])} | "
                         f"{_fmt_est(b['cross_serializer'])} | {_fmt_est(b['excess'])} | "
                         f"{_fmt(b['permutation_test']['excess_p_value_one_sided'], 4)} |")
        ret = m["optimal_action_retention"]
        js = m["jensen_shannon"]
        lines += [
            "",
            f"- Optimal-action retention: same-serializer {_fmt_est(ret['same_serializer'])}, "
            f"cross-serializer {_fmt_est(ret['cross_serializer'])}",
            f"- Per-state optimality spread (max - min optimal rate across serializers): "
            f"{_fmt_est(m['optimality_spread'])}",
            f"- Mean pairwise Jensen-Shannon (n >= {js['min_samples_per_serializer']} per serializer): "
            f"{_fmt_est(js['mean_pairwise_js'])}; permutation-null mean {_fmt(js['permutation_null_mean'])}; "
            f"p = {_fmt(js['p_value_one_sided'], 4)}",
            "",
            "### Pairwise exact-action disagreement (diagonal = same-serializer)",
            "",
            "| | " + " | ".join(sers) + " |",
            "|---" * (len(sers) + 1) + "|",
        ]
        for a in sers:
            lines.append(f"| {a} | " + " | ".join(_fmt(m["pairwise_exact_disagreement"][a][b]["estimate"])
                                                 for b in sers) + " |")
        lines += ["", "### Pairwise action-quality disagreement (diagonal = same-serializer)", "",
                  "| | " + " | ".join(sers) + " |", "|---" * (len(sers) + 1) + "|"]
        for a in sers:
            lines.append(f"| {a} | " + " | ".join(_fmt(m["pairwise_quality_disagreement"][a][b]["estimate"])
                                                 for b in sers) + " |")
        lines += ["", "### Pairwise optimal-action retention P(col optimal | row optimal)", "",
                  "| | " + " | ".join(sers) + " |", "|---" * (len(sers) + 1) + "|"]
        for a in sers:
            rm = m["optimal_action_retention"]["matrix"][a]
            lines.append(f"| {a} | " + " | ".join("-" if a == b else _fmt(rm[b]["estimate"]) for b in sers) + " |")
        for label, sm in m.get("subgroups", {}).items():
            lines += ["", f"### Subgroup: {label} ({sm['n_states']} states)", "",
                      "| quantity | same-serializer | cross-serializer | excess | permutation p |",
                      "|---|---|---|---|---|"]
            for qlabel, key in (("exact action", "exact_action_disagreement"), ("action quality", "quality_disagreement")):
                b = sm[key]
                lines.append(f"| {qlabel} disagreement | {_fmt_est(b['same_serializer'])} | "
                             f"{_fmt_est(b['cross_serializer'])} | {_fmt_est(b['excess'])} | "
                             f"{_fmt(b['permutation_test']['excess_p_value_one_sided'], 4)} |")
            o = sm["rates"]["overall"]
            lines += ["", f"- optimal rate {_fmt_est(o['optimal_action_rate'])}; invalid "
                      f"{_fmt_est(o['invalid_action_rate'])}; parse failure {_fmt_est(o['parse_failure_rate'])}",
                      "- optimal rate by serializer: " + ", ".join(
                          f"{ser} {_fmt_est(sm['rates']['by_serializer'][ser]['optimal_action_rate'])}" for ser in sers),
                      f"- retention same {_fmt_est(sm['optimal_action_retention']['same_serializer'])}, cross "
                      f"{_fmt_est(sm['optimal_action_retention']['cross_serializer'])}; JS "
                      f"{_fmt_est(sm['jensen_shannon']['mean_pairwise_js'])} (null "
                      f"{_fmt(sm['jensen_shannon']['permutation_null_mean'])}, p "
                      f"{_fmt(sm['jensen_shannon']['p_value_one_sided'], 4)})"]
        sup = m.get("supplementary")
        if sup:
            wf = sup["wellformed_exact_disagreement"]
            lines += ["", "### Supplementary diagnostics (pre-specified before POC v2 results; not the primary estimand)", "",
                      f"- well-formed outputs only: same {_fmt_est(wf['same_serializer'])}, cross "
                      f"{_fmt_est(wf['cross_serializer'])}, excess {_fmt_est(wf['excess'])} "
                      f"(mean fraction well-formed {_fmt(wf['mean_fraction_of_outputs_wellformed'])})"]
            for k, v in sup["state_level_excess"].items():
                if v.get("n_states"):
                    lines.append(f"- state-level {k} excess: median {_fmt(v['median'])} (IQR {_fmt(v['q25'])} to "
                                 f"{_fmt(v['q75'])}, range {_fmt(v['min'])} to {_fmt(v['max'])}); positive "
                                 f"{_fmt(v['frac_positive'])}, zero {_fmt(v['frac_zero'])}, negative {_fmt(v['frac_negative'])}; "
                                 f"aggregate mean {_fmt(v['mean'])}")
            rbs = sup.get("records_by_serializer", {})
            if rbs:
                lines += ["", "| serializer | n | parse failures (lenient-recoverable) | token-limit truncations | "
                              "input tokens mean | output tokens mean / max |", "|---|---|---|---|---|---|"]
                for ser, d in rbs.items():
                    lines.append(f"| {ser} | {d['n']} | {d['parse_failures']} ({d['parse_failures_lenient_recoverable']}) | "
                                 f"{d['token_limit_truncations']} | "
                                 f"{_fmt(d['input_tokens']['mean'], 1) if d['input_tokens'] else 'n/a'} | "
                                 f"{_fmt(d['output_tokens']['mean'], 1) if d['output_tokens'] else 'n/a'} / "
                                 f"{d['output_tokens']['max'] if d['output_tokens'] else 'n/a'} |")
        lines += ["", "### Exploratory breakdowns (not pre-registered)", ""]
        for label, groups in m["exploratory"].items():
            for g, v in groups.items():
                lines.append(f"- {label} = {g} (n={v['n_states']}): exact excess {_fmt_est(v['exact_excess'])}, "
                             f"quality excess {_fmt_est(v['quality_excess'])}, optimal rate "
                             f"{_fmt_est(v['optimal_action_rate'])}")
        lines.append("")
    return "\n".join(lines) + "\n"
