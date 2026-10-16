"""Pre-specified three-model analysis (docs/gemma4_replication/EXPERIMENT_SPEC.md §6). Written 2026-10-16, before any
Gemma 4 evaluation output exists. Reads three frozen raw POC v2-design runs (read-only) and the poc_v2 bank metadata.

    python reports/gemma4_replication/three_model.py \
        --run qwen=results/state_interface/poc_v2/si_poc_v2_qwen14b-hf-db1b8c434b \
        --run phi4=results/state_interface/phi4_replication/si_poc_v2_phi4-hf-7361c55817 \
        --run gemma4=results/state_interface/gemma4_replication/<run_id> \
        --bank data/state_banks/poc_v2.jsonl --out reports/gemma4_replication/three_model.json

T1 per-model excess (exact, quality) and pairwise differences; two-sided bootstrap p, Holm over the 3 pairs
T2 same-format disagreement per model and pairwise differences
T3 optimal / illegal / parse-failure rate per model x format; format gap D_m = mean(structured) - NL optimal, and
   pairwise D differences
T4 decision-quality excess and well-formed-only excess per model
T5 excess and optimal rate by difficulty class (direct/detour) and tie status, per model; detour - direct excess
T6 EXPLORATORY: within-model state-level Spearman(mean optimal rate, excess); across models only the 3 points
T8 ranking by format: per model pair x format optimal-rate difference; reversal = opposite-sign CIs excluding 0
T7 H-axis for every model: on unique vertical-optimal states, the (mean structured - NL) wrong-axis share among
   parsed actions, with the horizontal control

Every CI is a state bootstrap (B = 2000, seed 20261016) that resamples states jointly for all models.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase3_offline"))
from mitigation import spearman  # noqa: E402

PF = "<parse_failure>"
AXIS = {"N": "v", "S": "v", "E": "h", "W": "h"}
STRUCT = ("json", "key_value", "predicates")
B = 2000


def load(run: str):
    cells = defaultdict(lambda: defaultdict(list))
    info = {}
    for line in (Path(run) / "generations.jsonl").read_text().splitlines():
        g = json.loads(line)
        if g["status"] != "ok":
            continue
        cat = ("parse_failure" if not g["parse_ok"] else "optimal" if g["optimal_action"] else
               "valid_suboptimal" if g["valid_action"] else "invalid")
        cells[g["state_id"]][g["serializer_id"]].append((g["parsed_action"] or PF, cat))
        info[g["state_id"]] = g["optimal_actions"]
    return cells, info


def _same_cross(cell: dict, idx: int, well_formed: bool = False):
    groups = [[x[idx] for x in cell[f] if not (well_formed and x[0] == PF)] for f in sorted(cell)]
    groups = [g for g in groups if len(g) >= 2]
    if len(groups) < 2:
        return None
    same = mean(mean(a != b for a, b in itertools.combinations(g, 2)) for g in groups)
    cross = mean(a != b for g1, g2 in itertools.combinations(groups, 2) for a in g1 for b in g2)
    return same, cross


def excess(cell, idx, well_formed=False):
    sc = _same_cross(cell, idx, well_formed)
    return None if sc is None else sc[1] - sc[0]


def same(cell, idx=0):
    return _same_cross(cell, idx)[0]


def rate(cell, f, cat):
    return mean(c == cat for _, c in cell[f])


def wrong_axis(xs, opt_axis):
    parsed = [a for a, _ in xs if a != PF]
    return sum(AXIS[a] != opt_axis for a in parsed) / len(parsed) if parsed else None


def _nanmean(vals):
    vals = [v for v in vals if v == v]
    return mean(vals) if vals else float("nan")


def _mean_opt(vals):
    vals = [v for v in vals if v is not None]
    return mean(vals) if vals else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="name=run_dir (3 runs)")
    ap.add_argument("--bank", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = dict(r.split("=", 1) for r in a.run)
    data = {m: load(p) for m, p in runs.items()}
    names = list(runs)
    states = sorted(set.intersection(*(set(c) for c, _ in data.values())))
    assert len(states) == 200, len(states)
    for s in states:
        assert len({tuple(data[m][1][s]) for m in names}) == 1
    meta = {}
    for line in Path(a.bank).read_text().splitlines():
        r = json.loads(line)
        meta[r["state_id"]] = r["metadata"]
    cells = {m: data[m][0] for m in names}
    info = data[names[0]][1]
    fmts = sorted(cells[names[0]][states[0]])
    def draws(n):
        """The same bootstrap index draws for every call on a population of size n (joint across models)."""
        r = random.Random(20261016 + n)
        return [[r.randrange(n) for _ in range(n)] for _ in range(B)]

    _draws = {}

    def boot(fn, ss=states):
        """Every statistic passed here is a mean over states of a per-state value (NaN-skipping), so each state's
        value is computed once and the bootstrap resamples those values (identical result, much faster)."""
        n = len(ss)
        if n not in _draws:
            _draws[n] = draws(n)
        est = fn(ss)
        vals = [fn([s]) for s in ss]
        reps = sorted(_nanmean([vals[i] for i in ix]) for ix in _draws[n])
        lo, hi = reps[int(0.025 * (B - 1))], reps[int(0.975 * (B - 1))]
        p2 = min(1.0, 2 * min(sum(r <= 0 for r in reps), sum(r >= 0 for r in reps)) / B)
        return {"estimate": est, "ci95": [lo, hi], "p_two_sided_bootstrap": p2, "n_states": len(ss)}

    res = {"status": "THREE-MODEL (pre-specified in docs/gemma4_replication/EXPERIMENT_SPEC.md §6)", "runs": runs}
    # T1 / T4
    for label, idx, wf in (("exact", 0, False), ("quality", 1, False), ("exact_well_formed_only", 0, True)):
        per = {m: boot(lambda ss, m=m: _mean_opt(excess(cells[m][s], idx, wf) for s in ss)) for m in names}
        pairs = {f"{x}_minus_{y}": boot(lambda ss, x=x, y=y: _mean_opt(
            (lambda ex, ey: None if ex is None or ey is None else ex - ey)(excess(cells[x][s], idx, wf), excess(cells[y][s], idx, wf))
            for s in ss)) for x, y in itertools.combinations(names, 2)}
        order = sorted(pairs, key=lambda k: pairs[k]["p_two_sided_bootstrap"])
        for rank, k in enumerate(order):  # Holm step-down
            adj = max(min(1.0, (len(order) - j) * pairs[order[j]]["p_two_sided_bootstrap"]) for j in range(rank + 1))
            pairs[k]["p_holm"] = adj
        res[f"T1_T4_excess_{label}"] = {"per_model": per, "pairwise": pairs}
    # T2
    res["T2_same_format_disagreement"] = {
        "per_model": {m: boot(lambda ss, m=m: mean(same(cells[m][s]) for s in ss)) for m in names},
        "pairwise": {f"{x}_minus_{y}": boot(lambda ss, x=x, y=y: mean(same(cells[x][s]) - same(cells[y][s]) for s in ss))
                     for x, y in itertools.combinations(names, 2)}}
    # T3
    res["T3_rates"] = {m: {f: {c: mean(rate(cells[m][s], f, c) for s in states) for c in ("optimal", "invalid", "parse_failure")}
                           for f in fmts} for m in names}
    gap = lambda m, s: mean(rate(cells[m][s], f, "optimal") for f in STRUCT) - rate(cells[m][s], "natural_language", "optimal")  # noqa: E731
    res["T3_format_gap_structured_minus_NL_optimal"] = {
        "per_model": {m: boot(lambda ss, m=m: mean(gap(m, s) for s in ss)) for m in names},
        "pairwise": {f"{x}_minus_{y}": boot(lambda ss, x=x, y=y: mean(gap(x, s) - gap(y, s) for s in ss))
                     for x, y in itertools.combinations(names, 2)}}
    # T5
    groups = {"direct": lambda s: meta[s]["difficulty_class"] == "direct",
              "detour": lambda s: meta[s]["difficulty_class"] == "detour",
              "unique": lambda s: not meta[s]["has_tied_optimal"], "tied": lambda s: meta[s]["has_tied_optimal"]}
    res["T5_difficulty"] = {}
    for m in names:
        row = {}
        for g, fn in groups.items():
            ss = [s for s in states if fn(s)]
            row[g] = {"n_states": len(ss), "excess": boot(lambda sub, m=m: _mean_opt(excess(cells[m][s], 0) for s in sub), ss),
                      "optimal": mean(rate(cells[m][s], f, "optimal") for s in ss for f in fmts)}
        det = [s for s in states if groups["detour"](s)]
        dirc = [s for s in states if groups["direct"](s)]
        row["detour_minus_direct_excess"] = (_mean_opt(excess(cells[m][s], 0) for s in det)
                                             - _mean_opt(excess(cells[m][s], 0) for s in dirc))
        res["T5_difficulty"][m] = row
    # T6 (exploratory)
    res["T6_EXPLORATORY_competence_vs_sensitivity"] = {
        "within_model_state_spearman_optimal_vs_excess": {
            m: spearman([mean(rate(cells[m][s], f, "optimal") for f in fmts) for s in states],
                        [excess(cells[m][s], 0) for s in states]) for m in names},
        "across_models_points_only_no_inference": {
            m: {"optimal": mean(rate(cells[m][s], f, "optimal") for s in states for f in fmts),
                "excess": mean(excess(cells[m][s], 0) for s in states)} for m in names}}
    # T7
    res["T7_H_axis"] = {}
    for m in names:
        row = {}
        for label, axis in (("vertical_tested", "v"), ("horizontal_control", "h")):
            ss = [s for s in states if len(info[s]) == 1 and AXIS[info[s][0]] == axis]

            def diff(sub, m=m, axis=axis):
                vals = []
                for s in sub:
                    nl = wrong_axis(cells[m][s]["natural_language"], axis)
                    st = [wrong_axis(cells[m][s][f], axis) for f in STRUCT]
                    if nl is None or any(x is None for x in st):
                        continue
                    vals.append(mean(st) - nl)
                return _nanmean(vals)
            row[label] = boot(diff, ss)
            vals = [diff([s]) for s in ss]
            row[label]["ci_lower_one_sided_95"] = sorted(_nanmean([vals[i] for i in ix]) for ix in draws(len(ss)))[int(0.05 * (B - 1))]
        res["T7_H_axis"][m] = row
    # T8 (added 2026-10-16 BEFORE any Gemma evaluation output; spec §6): evaluation consequence. For every model
    # pair and format, the optimal-rate difference with a state-bootstrap CI. A ranking reversal is declared when
    # two formats give differences of opposite sign whose 95% CIs both exclude 0.
    t8 = {}
    for x, y in itertools.combinations(names, 2):
        per_f = {f: boot(lambda ss, f=f, x=x, y=y: mean(rate(cells[x][s], f, "optimal") - rate(cells[y][s], f, "optimal") for s in ss))
                 for f in fmts}
        pos = [f for f, v in per_f.items() if v["ci95"][0] > 0]
        neg = [f for f, v in per_f.items() if v["ci95"][1] < 0]
        t8[f"{x}_minus_{y}"] = {"by_format": per_f, "formats_x_better": pos, "formats_y_better": neg,
                                "ranking_reversal": bool(pos and neg)}
    res["T8_ranking_by_format_optimal_rate"] = t8
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k.startswith("T1")}, indent=2)[:4000])


if __name__ == "__main__":
    main()
