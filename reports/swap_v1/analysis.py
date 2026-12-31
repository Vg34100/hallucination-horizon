"""Single-swap study v1 analysis (docs/swap_v1/SPEC.md section 5). FROZEN before any swap-study output.

Rows: the four single-swap arms from --swaps; json@v2 and json_innerorder@v2 from --ref, which is either the order
v1 stage A run (step 2a, allowed only after a step-1 PASS on the same machine) or the same fresh run (step 2b).
Every run must come from one machine (luso). Rows from other machines are never mixed in.

Primary metric: optimal-rate difference, per state mean(optimal) for the arm minus mean(optimal) for json, averaged
over states. Secondary: exact-action excess within {json, arm} (the POC v2 estimand; `state_excess`).

S0  reference: json_innerorder vs json (optimal-rate difference and excess). In step 2a these are the stage A rows.
S1  per swap: optimal-rate difference (two-sided sign-flip p) and exact excess (one-sided permutation p). Holm over
    the 4 swaps, separately per family. A swap is HARMFUL iff its optimal-rate difference is negative with Holm
    p < 0.05. A harmful swap is a MAIN DRIVER iff its drop is at least half the json_innerorder drop.
S2  y-first contrast: per state, origin difference minus the mean of the grid, axes and delta differences
    (the three swaps that put a y key before its x key). One-sided sign-flip p (y-first swaps hurt more).
S3  additivity (descriptive): per state, sum of the 4 swap differences minus the json_innerorder difference.
    About 0: the swaps add up. Negative: the singles together cost more than all four at once (overlap).
    Positive: the combination costs more than the parts (interaction).
DESCRIPTIVE: quality-outcome rates by arm.

    PYTHONPATH=src python reports/swap_v1/analysis.py --swaps <run> --ref <run> --out <json>
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
from pathlib import Path
from statistics import mean

_root = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, _root / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_pv1 = _load("placebo_v1_analysis_for_swap", "placebo_v1/analysis.py")
_ov1 = _load("order_v1_analysis_for_swap", "order_v1/analysis.py")
_boot, _signflip, load_cells, samples_per_cell = _pv1._boot, _pv1._signflip, _pv1.load_cells, _pv1.samples_per_cell
_signflip_two, holm = _ov1._signflip_two, _ov1.holm

from state_interface.analysis.metrics import action_outcome, quality_outcome  # noqa: E402
from state_interface.workflow.metrics import excess_analysis  # noqa: E402

REF = ("json", "json_innerorder")
SWAPS = ("json_swapgrid", "json_swaporigin", "json_swapaxes", "json_swapdelta")
Y_FIRST = ("json_swapgrid", "json_swapaxes", "json_swapdelta")
QUALITY = ("optimal", "valid_suboptimal", "invalid", "parse_failure")
SEED = 20261231


def analyze(swaps: Path, ref: Path, n_perm: int = 1000) -> dict:
    k = samples_per_cell(swaps)
    if samples_per_cell(ref) != k:
        raise SystemExit("samples_per_cell differs between runs")
    a, b = load_cells(swaps, SWAPS, k), load_cells(ref, REF, k)
    if set(a) != set(b):
        raise SystemExit(f"state sets differ: {len(a)} swap run vs {len(b)} reference run")
    states = sorted(a)
    cells = {s: {**a[s], **b[s]} for s in states}
    rng = random.Random(SEED)

    def outs(fn, s, f):
        return [fn(r) for r in cells[s][f]]

    def opt_diff(s, v):
        return (mean(x == "optimal" for x in outs(quality_outcome, s, v))
                - mean(x == "optimal" for x in outs(quality_outcome, s, "json")))

    def excess(v, seed):
        return excess_analysis({s: {"json": outs(action_outcome, s, "json"), v: outs(action_outcome, s, v)}
                                for s in states}, seed, n_perm)

    res: dict = {"status": "swap v1 analysis (frozen before data)", "swaps_run": str(swaps), "ref_run": str(ref),
                 "ref_source": "same run (2b)" if swaps.resolve() == ref.resolve() else "separate run (2a)",
                 "n_states": len(states), "samples_per_cell": k}

    diff = {v: [opt_diff(s, v) for s in states] for v in SWAPS + ("json_innerorder",)}
    d0 = diff["json_innerorder"]
    res["S0_innerorder_optimal_rate_minus_json"] = {"estimate": mean(d0), "ci95": _boot(d0, rng),
                                                    "p_two_sided": _signflip_two(d0, rng)}
    res["S0_innerorder_exact_excess"] = excess("json_innerorder", SEED + 1)

    opt, ex = {}, {}
    for i, v in enumerate(SWAPS):
        opt[v] = {"estimate": mean(diff[v]), "ci95": _boot(diff[v], rng), "p_two_sided": _signflip_two(diff[v], rng)}
        ex[v] = excess(v, SEED + 2 + i)
    ho = holm({v: opt[v]["p_two_sided"] for v in SWAPS})
    hx = holm({v: ex[v]["p_one_sided"] for v in SWAPS})
    for v in SWAPS:
        opt[v]["p_holm"], ex[v]["p_holm"] = ho[v], hx[v]
    harmful = {v: opt[v]["estimate"] < 0 and opt[v]["p_holm"] < 0.05 for v in SWAPS}
    inner = res["S0_innerorder_optimal_rate_minus_json"]["estimate"]
    res["S1_swap_optimal_rate_minus_json"] = opt
    res["S1_swap_exact_excess"] = ex
    res["S1_harmful"] = harmful
    res["S1_main_driver"] = {v: harmful[v] and inner < 0 and opt[v]["estimate"] <= 0.5 * inner for v in SWAPS}

    c = [diff["json_swaporigin"][i] - mean(diff[v][i] for v in Y_FIRST) for i in range(len(states))]
    res["S2_yfirst_contrast"] = {"estimate": mean(c), "ci95": _boot(c, rng), "p_one_sided": _signflip(c, rng),
                                 "supported": None}
    res["S2_yfirst_contrast"]["supported"] = (res["S2_yfirst_contrast"]["p_one_sided"] < 0.05
                                              and res["S2_yfirst_contrast"]["ci95"][0] > 0)

    add = [sum(diff[v][i] for v in SWAPS) - d0[i] for i in range(len(states))]
    res["S3_additivity_sum_of_swaps_minus_innerorder"] = {"estimate": mean(add), "ci95": _boot(add, rng)}

    rates = {}
    for f in REF + SWAPS:
        row = {}
        for q in QUALITY:
            vals = [mean(x == q for x in outs(quality_outcome, s, f)) for s in states]
            row[q] = {"rate": mean(vals), "ci95": _boot(vals, rng)}
        rates[f] = row
    res["quality_rates_by_serializer"] = rates
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--swaps", required=True, type=Path)
    ap.add_argument("--ref", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--permutations", type=int, default=1000)
    x = ap.parse_args()
    res = analyze(x.swaps, x.ref, x.permutations)
    x.out.parent.mkdir(parents=True, exist_ok=True)
    x.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "quality_rates_by_serializer"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
