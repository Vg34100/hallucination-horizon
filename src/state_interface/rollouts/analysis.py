"""Pre-specified analysis of a closed-loop rollout run (``rollout_analysis/v1``).

Unit: the start state. Every aggregate is a mean over start states of a
per-(state, serializer) cell value; CIs are percentile bootstraps resampling
start states; tests are state-stratified permutation tests. Each block has
its own RNG stream, so adding a block never moves another block's numbers.

PRIMARY (one test):
  format effect on episode success. Statistic sum_a (S_a - mean S)^2 over the
  four serializers, S_a = mean over start states of the cell success rate;
  one-sided state-stratified permutation test.
SECONDARY (pre-specified, reported with CIs; p-values only where stated):
  S1 success excess disagreement (POC v2 estimand on binary success) + test;
  S2 success rate per serializer and all paired differences;
  S3 SPL per serializer + format-effect test on SPL;
  S4 success within budgets d0, d0+2, d0+4 and the cap;
  S5 normalised steps used (n_steps / d0, failures count the full cap);
  S6 normalised final distance (final distance / d0);
  S7 per-episode process rates: illegal-step, parse-failure-step and
     optimal-step fractions; episodes with >= 1 illegal / parse failure /
     revisit; longest stall >= 3; step-cap terminations;
  S8 exact-trajectory excess disagreement (action sequences) + test;
  S9 fresh-state single-step replication: the POC v2 matched-state analysis
     (frozen ``analyze_model``) on the first ``pool_refill`` samples of each
     start state's observation pool;
  S10 extra steps among successful episodes (DESCRIPTIVE ONLY: conditional on
     success, so not failure-sensitive).
SUBSETS: start-state unique/tied optimal and direct/detour (S2 and the primary
statistic with its permutation p, descriptive).
"""

from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Sequence

from state_interface.analysis.run_analysis import analyze_model, build_state_results
from state_interface.config import AnalysisConfig
from state_interface.results import read_jsonl
from state_interface.rollouts.stats import (
    est_mean,
    excess_by_state,
    excess_test,
    format_effect_test,
    labels,
    serializer_means,
    success_excess_test,
)

ANALYSIS_VERSION = "rollout_analysis/v1"
BUDGET_OFFSETS = (0, 2, 4)


def _f(x: float | None, nd: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def _fe(e: dict[str, Any], signed: bool = False) -> str:
    if e.get("estimate") is None:
        return "n/a"
    fmt = "{:+.3f}" if signed else "{:.3f}"
    if e.get("ci_low") is None:
        return fmt.format(e["estimate"])
    return f"{fmt.format(e['estimate'])} [{fmt.format(e['ci_low'])}, {fmt.format(e['ci_high'])}]"


def _p(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.4f}"


def load_episodes(run_dir: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]], list[dict[str, Any]]]:
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    states = {r["state_id"]: r for r in read_jsonl(run_dir / "states.jsonl")}
    seen, eps = set(), []
    for r in read_jsonl(run_dir / "episodes.jsonl"):
        k = (r["model_id"], r["start_state_id"], r["serializer_id"], r["episode_index"])
        if k not in seen:
            seen.add(k)
            eps.append(r)
    return cfg, states, eps


def analyze_rollouts(run_dir: str | Path, out_dir: str | Path | None = None, bootstrap_samples: int | None = None,
                     permutation_samples: int | None = None, first_states: int | None = None) -> dict[str, Any]:
    run_dir = Path(run_dir)
    out = Path(out_dir) if out_dir is not None else run_dir / "analysis"
    cfg, states, eps = load_episodes(run_dir)
    if first_states is not None:  # interim look: the first K start states in run order only
        states = {k: v for k, v in states.items() if v.get("run_order", v["bank_index"]) < first_states}
        eps = [e for e in eps if e["start_state_id"] in states]
    acfg_d = dict(cfg["analysis"])
    if bootstrap_samples is not None:
        acfg_d["bootstrap_samples"] = bootstrap_samples
    if permutation_samples is not None:
        acfg_d["permutation_samples"] = permutation_samples
    acfg = AnalysisConfig.from_dict(acfg_d)
    sers = [s["id"] for s in cfg["identity"]["serializers"]]
    E = cfg["identity"]["rollout"]["episodes_per_cell"]
    refill = cfg["identity"]["rollout"]["pool_refill"]
    by_model: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in eps:
        by_model[r["model_id"]][r["start_state_id"]][r["serializer_id"]].append(r)
    samples = [r for r in read_jsonl(run_dir / "samples.jsonl") if r.get("status") == "ok"] \
        if (run_dir / "samples.jsonl").exists() else []
    models = {}
    for model_id, per_state in sorted(by_model.items()):
        complete = sorted((sid for sid, per in per_state.items() if all(len(per.get(s, [])) == E for s in sers)),
                          key=lambda sid: states[sid].get("run_order", states[sid]["bank_index"]))
        cells = [{s: sorted(per_state[sid][s], key=lambda r: r["episode_index"]) for s in sers} for sid in complete]
        metas = [states[sid]["metadata"] for sid in complete]
        m = analyze_cells(cells, metas, sers, acfg)
        m["coverage"] = {"start_states_in_run": len(states), "start_states_complete": len(complete),
                         "episodes_used": len(complete) * len(sers) * E,
                         "episodes_logged": sum(len(v) for per in per_state.values() for v in per.values())}
        m["S9_single_step_replication_on_start_states"] = single_step_block(
            [r for r in samples if r["model_id"] == model_id], complete, states, sers, refill, acfg)
        m["pool_usage"] = pool_usage(run_dir, model_id, samples)
        models[model_id] = m
    summary = {"analysis_version": ANALYSIS_VERSION, "run_id": cfg["run_id"], "provider_mode": cfg["provider_mode"],
               "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "analysis_settings": acfg.to_dict(), "serializers": sers, "episodes_per_cell": E,
               "rules": cfg["identity"]["rollout"], "first_states": first_states, "models": models}
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_tables(out, by_model, states, sers)
    (out / "report.md").write_text(render_report(summary), encoding="utf-8")
    return summary


def analyze_cells(cells: list[dict[str, list[dict[str, Any]]]], metas: list[dict[str, Any]], sers: Sequence[str],
                  acfg: AnalysisConfig, with_subsets: bool = True) -> dict[str, Any]:
    B, L, P, seed = acfg.bootstrap_samples, acfg.ci_level, acfg.permutation_samples, acfg.seed

    def rng(tag: str) -> random.Random:
        return random.Random(f"{seed}|rollout|{tag}")

    def cell_mean(fn: Callable[[dict[str, Any]], float | None], s: str, c: dict[str, list[dict[str, Any]]]) -> float | None:
        vals = [v for ep in c[s] if (v := fn(ep)) is not None]
        return sum(vals) / len(vals) if vals else None

    def per_ser(fn: Callable[[dict[str, Any]], float | None], tag: str) -> dict[str, Any]:
        r = rng(tag)
        res = {}
        for s in sers:
            res[s] = est_mean([v for c in cells if (v := cell_mean(fn, s, c)) is not None], B, L, r)
        res["all_serializers"] = est_mean(
            [sum(v) / len(v) for c in cells if (v := [x for s in sers if (x := cell_mean(fn, s, c)) is not None])],
            B, L, r)
        return res

    def paired(fn: Callable[[dict[str, Any]], float | None], tag: str) -> dict[str, Any]:
        r = rng(tag)
        res = {}
        for a, b in combinations(sers, 2):
            diffs = [x - y for c in cells if (x := cell_mean(fn, a, c)) is not None
                     and (y := cell_mean(fn, b, c)) is not None]
            res[f"{a} - {b}"] = est_mean(diffs, B, L, r)
        return res

    def range_stat(units: Sequence[dict[str, list[dict[str, Any]]]]) -> float | None:
        if not units:
            return None
        m = serializer_means([{s: [float(ep["success"]) for ep in c[s]] for s in sers} for c in units], sers)
        return max(m.values()) - min(m.values())

    success = lambda ep: float(ep["success"])  # noqa: E731
    out_success = [{s: [ep["success"] for ep in c[s]] for s in sers} for c in cells]
    out_spl = [{s: [ep["spl"] for ep in c[s]] for s in sers} for c in cells]
    n = len(cells)
    if n == 0:
        return {"n_start_states": 0}
    primary = format_effect_test(out_success, sers, P, rng("primary_perm"))
    from state_interface.analysis.metrics import bootstrap_ci  # noqa: PLC0415

    rr = rng("success_range")
    lo, hi = bootstrap_ci(cells, range_stat, B, L, rr)
    res: dict[str, Any] = {
        "n_start_states": n,
        "PRIMARY_format_effect_on_success": {
            **primary,
            "success_rate_by_serializer": per_ser(success, "S2_success"),
            "success_rate_range_max_minus_min": {"estimate": range_stat(cells), "ci_low": lo, "ci_high": hi,
                                                 "note": "descriptive; the plug-in range is biased upward"},
        },
    }
    g_succ = labels(out_success, lambda v: "success" if v else "failure")
    sc = excess_by_state(g_succ, sers)
    r1 = rng("S1_success_excess")
    res["S1_success_excess_disagreement"] = {
        "same_serializer": est_mean([a for a, _ in sc], B, L, r1),
        "cross_serializer": est_mean([b for _, b in sc], B, L, r1),
        "excess": est_mean([b - a for a, b in sc], B, L, r1),
        "permutation_test": success_excess_test(out_success, sers, P, rng("S1_perm")),
    }
    res["S2_success_paired_differences"] = paired(success, "S2_paired")
    res["S3_spl"] = {"by_serializer": per_ser(lambda ep: ep["spl"], "S3_spl"),
                     "paired_differences": paired(lambda ep: ep["spl"], "S3_paired"),
                     "format_effect_test": format_effect_test(out_spl, sers, P, rng("S3_perm"))}
    res["S4_success_within_budget"] = {
        f"d0+{k}": per_ser(lambda ep, k=k: float(ep["success"] and ep["n_steps"] <= ep["start_distance"] + k), f"S4_{k}")
        for k in BUDGET_OFFSETS}
    res["S4_success_within_budget"]["cap"] = res["PRIMARY_format_effect_on_success"]["success_rate_by_serializer"]
    res["S5_normalised_steps_used"] = per_ser(lambda ep: ep["n_steps"] / ep["start_distance"], "S5")
    res["S6_normalised_final_distance"] = per_ser(lambda ep: ep["final_distance"] / ep["start_distance"], "S6")
    res["S7_process"] = {
        "illegal_step_fraction": per_ser(lambda ep: ep["n_illegal"] / ep["n_steps"], "S7_ill"),
        "parse_failure_step_fraction": per_ser(lambda ep: ep["n_parse_failures"] / ep["n_steps"], "S7_pf"),
        "optimal_step_fraction": per_ser(lambda ep: ep["n_optimal_steps"] / ep["n_steps"], "S7_opt"),
        "episodes_with_illegal": per_ser(lambda ep: float(ep["n_illegal"] > 0), "S7_anyill"),
        "episodes_with_parse_failure": per_ser(lambda ep: float(ep["n_parse_failures"] > 0), "S7_anypf"),
        "episodes_with_revisit": per_ser(lambda ep: float(ep["n_revisits"] > 0), "S7_rev"),
        "episodes_with_stall_ge3": per_ser(lambda ep: float(ep["longest_stall"] >= 3), "S7_stall"),
        "step_cap_terminations": per_ser(lambda ep: float(ep["termination"] == "step_cap"), "S7_cap"),
    }
    g_traj = [{s: [" ".join(ep["action_sequence"]) for ep in c[s]] for s in sers} for c in cells]
    tc = excess_by_state(g_traj, sers)
    cats = sorted({t for g in g_traj for v in g.values() for t in v})
    r8 = rng("S8_traj")
    res["S8_trajectory_excess_disagreement"] = {
        "same_serializer": est_mean([a for a, _ in tc], B, L, r8),
        "cross_serializer": est_mean([b for _, b in tc], B, L, r8),
        "excess": est_mean([b - a for a, b in tc], B, L, r8),
        "permutation_test": excess_test(g_traj, sers, P, rng("S8_perm"), cats),
    }
    res["S10_DESCRIPTIVE_extra_steps_among_successes"] = {
        **per_ser(lambda ep: ep["extra_steps"], "S10"),
        "warning": "conditional on success; a format that fails hard episodes can look efficient here",
    }
    if with_subsets:
        subsets = {}
        for name, keep in (("unique_optimal", lambda m: not m["has_tied_optimal"]),
                           ("tied_optimal", lambda m: m["has_tied_optimal"]),
                           ("direct", lambda m: m["difficulty_class"] == "direct"),
                           ("detour", lambda m: m["difficulty_class"] == "detour")):
            idx = [i for i, m in enumerate(metas) if keep(m)]
            if not idx:
                continue
            sub_cells = [cells[i] for i in idx]
            sub_out = [out_success[i] for i in idx]
            r = rng(f"subset_{name}")
            subsets[name] = {
                "n_start_states": len(idx),
                "success_rate_by_serializer": {s: est_mean([sum(float(e["success"]) for e in c[s]) / len(c[s])
                                                            for c in sub_cells], B, L, r) for s in sers},
                "format_effect_test": format_effect_test(sub_out, sers, P, rng(f"subset_{name}_perm")),
            }
        res["subsets_by_start_state"] = subsets
    return res


def single_step_block(samples: list[dict[str, Any]], complete: list[str], states: dict[str, dict[str, Any]],
                      sers: Sequence[str], refill: int, acfg: AnalysisConfig) -> dict[str, Any]:
    keep = set(complete)
    recs = []
    for r in samples:
        ro = r["rollout"]
        if r["state_id"] == ro["start_state_id"] and ro["start_state_id"] in keep and ro["pool_index"] < refill:
            recs.append({**r, "sample_index": ro["pool_index"]})
    if not recs:
        return {"n_start_states": 0}
    per_model = build_state_results(recs, states, sers, acfg.min_samples_for_js)
    st = next(iter(per_model.values()))
    st = [s for s in st if all(len(s.exact[x]) == refill for x in sers)]
    m = analyze_model(st, sers, acfg, random.Random(f"{acfg.seed}|rollout|S9"))
    keep_keys = ("n_states", "n_generations", "rates", "exact_action_disagreement", "quality_disagreement",
                 "optimal_action_retention", "pairwise_exact_disagreement", "supplementary")
    return {k: m[k] for k in keep_keys}


def pool_usage(run_dir: Path, model_id: str, samples: list[dict[str, Any]]) -> dict[str, Any]:
    used = {(r["start_state_id"], r["serializer_id"], r["sample_ref"]["state_id"], r["sample_ref"]["pool_index"])
            for r in read_jsonl(run_dir / "steps.jsonl") if r["model_id"] == model_id}
    mine = [r for r in samples if r["model_id"] == model_id]
    toks = [r["provider_metadata"].get("new_tokens") for r in mine if r["provider_metadata"].get("new_tokens") is not None]
    return {"samples_generated": len(mine), "samples_consumed_by_episodes": len(used),
            "samples_unconsumed": len(mine) - len(used),
            "mean_output_tokens": (sum(toks) / len(toks)) if toks else None,
            "truncated_at_token_limit": sum(r["provider_metadata"].get("stop_reason") == "length" for r in mine)}


def write_tables(out: Path, by_model: dict[str, Any], states: dict[str, dict[str, Any]], sers: Sequence[str]) -> None:
    cols = ["model_id", "start_state_id", "bank_index", "serializer_id", "episode_index", "success", "termination",
            "n_steps", "step_cap", "start_distance", "final_distance", "spl", "n_illegal", "n_parse_failures",
            "n_optimal_steps", "n_revisits", "longest_stall", "difficulty_class", "has_tied_optimal", "actions"]
    with open(out / "episodes.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for model_id, per_state in sorted(by_model.items()):
            for sid in sorted(per_state, key=lambda x: states[x]["bank_index"]):
                for s in sers:
                    for ep in sorted(per_state[sid].get(s, []), key=lambda r: r["episode_index"]):
                        m = ep["start_metadata"]
                        w.writerow([model_id, sid, ep["bank_index"], s, ep["episode_index"], int(ep["success"]),
                                    ep["termination"], ep["n_steps"], ep["step_cap"], ep["start_distance"],
                                    ep["final_distance"], round(ep["spl"], 6), ep["n_illegal"], ep["n_parse_failures"],
                                    ep["n_optimal_steps"], ep["n_revisits"], ep["longest_stall"],
                                    m["difficulty_class"], int(m["has_tied_optimal"]), " ".join(ep["action_sequence"])])


def render_report(summary: dict[str, Any]) -> str:
    L = [f"# Rollout analysis ({summary['analysis_version']})", "",
         f"Run `{summary['run_id']}` (provider mode `{summary['provider_mode']}`), "
         f"{summary['episodes_per_cell']} episodes per start state x serializer. Rules: `{summary['rules']['rules']}`, "
         f"step cap {summary['rules']['step_cap_multiplier']}*d0+{summary['rules']['step_cap_offset']}.", ""]
    if summary["provider_mode"] == "fake":
        L += ["> FAKE PROVIDER: pipeline check only. These numbers are not evidence about any model.", ""]
    sers = summary["serializers"]
    for model_id, m in summary["models"].items():
        if not m.get("n_start_states"):
            L += [f"## {model_id}: no complete start states", ""]
            continue
        p = m["PRIMARY_format_effect_on_success"]
        L += [f"## {model_id}", "", f"Coverage: {m['coverage']}", "",
              "### PRIMARY: format effect on episode success",
              f"statistic {_f(p['statistic'], 5)} (permutation null mean {_f(p['null_mean'], 5)}), "
              f"one-sided p = {_p(p['p_value'])} ({p['n_permutations']} permutations)", "",
              "| serializer | success rate [95% CI] | SPL | steps used / d0 | final distance / d0 |", "|---|---|---|---|---|"]
        for s in [*sers, "all_serializers"]:
            L.append(f"| {s} | {_fe(p['success_rate_by_serializer'][s])} | {_fe(m['S3_spl']['by_serializer'][s])} | "
                     f"{_fe(m['S5_normalised_steps_used'][s])} | {_fe(m['S6_normalised_final_distance'][s])} |")
        L += ["", f"Success-rate range (max - min, descriptive): {_fe(p['success_rate_range_max_minus_min'])}", ""]
        s1 = m["S1_success_excess_disagreement"]
        s8 = m["S8_trajectory_excess_disagreement"]
        L += ["### Secondary", "",
              f"S1 success disagreement: same {_fe(s1['same_serializer'])}, cross {_fe(s1['cross_serializer'])}, "
              f"excess {_fe(s1['excess'], True)}, p = {_p(s1['permutation_test']['p_value'])}",
              f"S3 SPL format-effect p = {_p(m['S3_spl']['format_effect_test']['p_value'])}",
              f"S8 trajectory disagreement: same {_fe(s8['same_serializer'])}, cross {_fe(s8['cross_serializer'])}, "
              f"excess {_fe(s8['excess'], True)}, p = {_p(s8['permutation_test']['p_value'])}", "",
              "S2 paired success differences:", ""]
        L += [f"- {k}: {_fe(v, True)}" for k, v in m["S2_success_paired_differences"].items()]
        L += ["", "S4 success within budget:", "", "| budget | " + " | ".join(sers) + " |", "|---|" + "---|" * len(sers)]
        for b, v in m["S4_success_within_budget"].items():
            L.append(f"| {b} | " + " | ".join(_fe(v[s]) for s in sers) + " |")
        L += ["", "S7 process measures:", "", "| measure | " + " | ".join(sers) + " |", "|---|" + "---|" * len(sers)]
        for k, v in m["S7_process"].items():
            L.append(f"| {k} | " + " | ".join(_fe(v[s]) for s in sers) + " |")
        s9 = m["S9_single_step_replication_on_start_states"]
        if s9.get("n_states"):
            ex = s9["exact_action_disagreement"]
            L += ["", f"S9 single-step replication on {s9['n_states']} fresh start states: exact excess "
                  f"{_fe(ex['excess'], True)} (p = {_p(ex['permutation_test']['excess_p_value_one_sided'])}); "
                  f"quality excess {_fe(s9['quality_disagreement']['excess'], True)}; optimal rate by serializer: "
                  + ", ".join(f"{s} {_fe(s9['rates']['by_serializer'][s]['optimal_action_rate'])}" for s in sers)]
        L += ["", f"S10 (descriptive, success-conditional) extra steps: "
              + ", ".join(f"{s} {_fe(m['S10_DESCRIPTIVE_extra_steps_among_successes'][s])}" for s in sers)]
        L += ["", "Subsets by start state (descriptive):", ""]
        for name, sub in m.get("subsets_by_start_state", {}).items():
            L.append(f"- {name} (n={sub['n_start_states']}): " + ", ".join(
                f"{s} {_fe(sub['success_rate_by_serializer'][s])}" for s in sers)
                + f"; format-effect p = {_p(sub['format_effect_test']['p_value'])}")
        L += ["", f"Pool usage: {m['pool_usage']}", ""]
    return "\n".join(L) + "\n"
