"""Placebo v1 analysis (docs/placebo_v1/SPEC.md section 5). FROZEN before any placebo output.

Placebo pair: {json@v2, json_keyorder@v2}. json_keyorder@v2 is json@v2 with JSON object keys reordered, which is
semantically null. The json@v2 rows come from the frozen POC v2 run (step 2a) or from the fresh placebo run
(step 2b), as decided by the step-1 reproduction check. The four primary-format rows always come from the frozen
POC v2 run.

PRIMARY  NC2-G: per state, [mean over the 6 primary-format pairs of the pair exact-action excess] minus
         [placebo-pair exact-action excess]; mean over states, percentile state-bootstrap 95% CI (2,000) and
         one-sided sign-flip p (10,000).
         "Format-specific" iff p < 0.05 AND CI lower bound > 0.
CO-PRIMARY NC1-G: exact-action excess within the placebo pair (state-stratified permutation test, 1,000; bootstrap
         CI, 2,000). Expected ~0. "Estimator responds to a null surface change" iff p < 0.05 AND CI lower bound > 0.
SECONDARY: the same two quantities for decision quality (optimal / valid_suboptimal / invalid / parse_failure);
         NC2-J: the JSON-anchored version (mean over the 3 pairs json vs {NL, KV, predicates} minus placebo pair).
DESCRIPTIVE: placebo excess as a fraction of the 4-format excess; rates by serializer with state-bootstrap CIs.

Excess = cross-serializer minus same-serializer disagreement per state, with parse failure as its own outcome:
the POC v2 estimand (state_excess reproduces POC v2's +0.061 on the frozen run; tested).

    PYTHONPATH=src python reports/placebo_v1/analysis.py --poc <POC v2 run> --placebo <placebo run> \
        --json-source frozen|fresh --out <json>
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

from state_interface.analysis.metrics import action_outcome, quality_outcome
from state_interface.workflow.metrics import excess_analysis, state_excess

PRIMARY = ("json", "key_value", "natural_language", "predicates")
PLACEBO = ("json", "json_keyorder")
QUALITY = ("optimal", "valid_suboptimal", "invalid", "parse_failure")


def _boot(vals, rng, b=2000):
    n = len(vals)
    reps = sorted(mean(rng.choice(vals) for _ in range(n)) for _ in range(b))
    return [reps[int(0.025 * (b - 1))], reps[int(0.975 * (b - 1))]]


def _signflip(vals, rng, n=10000):
    est = mean(vals)
    ge = sum(mean(v * rng.choice((-1, 1)) for v in vals) >= est - 1e-12 for _ in range(n))
    return (ge + 1) / (n + 1)


def load_cells(run: Path, serializers: tuple[str, ...], k: int) -> dict[str, dict[str, list[dict]]]:
    """state_id -> serializer -> k rows ordered by sample_index. Every cell must be complete and ok."""
    cells: dict[str, dict[str, dict[int, dict]]] = defaultdict(lambda: defaultdict(dict))
    for line in (run / "generations.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["serializer_id"] in serializers and r["serializer_version"] == "v2":
            if r["sample_index"] in cells[r["state_id"]][r["serializer_id"]]:
                raise SystemExit(f"duplicate row {r['state_id']} {r['serializer_id']} {r['sample_index']}")
            if r.get("status") != "ok":
                raise SystemExit(f"non-ok row {r['state_id']} {r['serializer_id']} {r['sample_index']}")
            cells[r["state_id"]][r["serializer_id"]][r["sample_index"]] = r
    out = {}
    for s, by_ser in cells.items():
        for ser in serializers:
            if sorted(by_ser.get(ser, {})) != list(range(k)):
                raise SystemExit(f"incomplete cell {s} {ser} in {run}")
        out[s] = {ser: [by_ser[ser][i] for i in range(k)] for ser in serializers}
    return out


def samples_per_cell(run: Path) -> int:
    """Gridworld run directories record it under identity (matched_state evaluator)."""
    return int(json.loads((run / "config.json").read_text())["identity"]["samples_per_cell"])


def analyze(poc: Path, placebo: Path, json_source: str, n_perm: int = 1000) -> dict:
    k, k2 = samples_per_cell(poc), samples_per_cell(placebo)
    if k != k2:
        raise SystemExit(f"samples_per_cell differs: {k} vs {k2}")
    prim = load_cells(poc, PRIMARY, k)
    plac = load_cells(placebo, ("json_keyorder",) if json_source == "frozen" else PLACEBO, k)
    if set(prim) != set(plac):
        raise SystemExit(f"state sets differ: {len(prim)} POC v2 vs {len(plac)} placebo")
    states = sorted(prim)
    jsrc = prim if json_source == "frozen" else plac
    rows = {s: {**{f: prim[s][f] for f in PRIMARY}, "json_pair": jsrc[s]["json"],
                "json_keyorder": plac[s]["json_keyorder"]} for s in states}

    def outs(fn, s, f):
        return [fn(r) for r in rows[s][f]]

    def pair(fn, s):
        return {"json": outs(fn, s, "json_pair"), "json_keyorder": outs(fn, s, "json_keyorder")}

    rng = random.Random(20261227)
    res: dict = {"status": "placebo v1 analysis (frozen before data)", "poc_run": str(poc), "placebo_run": str(placebo),
                 "json_source": json_source, "n_states": len(states), "samples_per_cell": k}
    four_exact = excess_analysis({s: {f: outs(action_outcome, s, f) for f in PRIMARY} for s in states}, 20261227, n_perm)
    res["reference_4format_exact_excess"] = four_exact
    for label, fn, seed in (("exact", action_outcome, 20261228), ("quality", quality_outcome, 20261229)):
        nc1 = excess_analysis({s: pair(fn, s) for s in states}, seed, n_perm)
        res[f"NC1_G_placebo_pair_{label}_excess"] = nc1
        d_all, d_json = [], []
        for s in states:
            pl = state_excess(pair(fn, s))[2]
            d_all.append(mean(state_excess({a: outs(fn, s, a), b: outs(fn, s, b)})[2]
                              for a, b in itertools.combinations(PRIMARY, 2)) - pl)
            d_json.append(mean(state_excess({"json": outs(fn, s, "json"), b: outs(fn, s, b)})[2]
                               for b in PRIMARY if b != "json") - pl)
        res[f"NC2_G_format_pairs_minus_placebo_{label}"] = {
            "estimate": mean(d_all), "ci95": _boot(d_all, rng), "p_one_sided": _signflip(d_all, rng), "n_states": len(states)}
        res[f"NC2_J_json_pairs_minus_placebo_{label}"] = {
            "estimate": mean(d_json), "ci95": _boot(d_json, rng), "p_one_sided": _signflip(d_json, rng), "n_states": len(states)}
    nc1, nc2 = res["NC1_G_placebo_pair_exact_excess"], res["NC2_G_format_pairs_minus_placebo_exact"]
    res["NC1_G_positive"] = nc1["p_one_sided"] < 0.05 and nc1["excess_ci95"][0] > 0
    res["NC2_G_format_specific"] = nc2["p_one_sided"] < 0.05 and nc2["ci95"][0] > 0
    res["placebo_fraction_of_4format_excess"] = (nc1["excess"] / four_exact["excess"]) if four_exact["excess"] else None
    rates = {}
    for f in (*PRIMARY, "json_pair", "json_keyorder"):
        row = {}
        for c in QUALITY:
            v = [mean(x == c for x in outs(quality_outcome, s, f)) for s in states]
            row[c] = {"rate": mean(v), "ci95": _boot(v, rng)}
        rates[f] = row
    res["quality_rates_by_serializer"] = rates
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--poc", required=True, type=Path)
    ap.add_argument("--placebo", required=True, type=Path)
    ap.add_argument("--json-source", required=True, choices=("frozen", "fresh"))
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--permutations", type=int, default=1000)
    a = ap.parse_args()
    res = analyze(a.poc, a.placebo, a.json_source, a.permutations)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({x: y for x, y in res.items() if x != "quality_rates_by_serializer"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
