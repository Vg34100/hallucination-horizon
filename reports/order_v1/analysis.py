"""Key-order study v1 analysis (docs/order_v1/SPEC.md section 5). FROZEN before any order-study output.

All rows come from runs made on ONE machine: stage A (json@v2 + five key-order variants) and, optionally, stage B
(key_value, natural_language, predicates). Rows from other machines (e.g. the frozen POC v2 run) are never mixed in.

Excess = cross-serializer minus same-serializer disagreement per state, with parse failure as its own outcome
(the POC v2 estimand; `state_excess`). Optimal-rate difference = per state, mean(optimal) for the variant minus
mean(optimal) for json, averaged over states.

P1   placebo replication: exact-action excess within {json, json_keyorder}. Positive iff p < 0.05 and CI lower > 0.
P2   decomposition: for each variant V in VARIANTS, exact-action excess within {json, V} (one-sided p) and the
     optimal-rate difference V - json (two-sided sign-flip p). Holm correction over the 5 variants, separately for
     each family. A factor arm (toporder, innerorder) "carries" the placebo effect iff its excess is Holm-significant
     AND its estimate is at least half the json_keyorder excess.
P3   key-order floor: per state, mean over the 5 variants of the {json, V} exact excess. Mean, bootstrap CI, range.
P4   (stage B only) formats minus floor: per state, [mean over the 6 primary-format pairs of the pair exact excess]
     minus floor; one-sided sign-flip p. "Formats exceed the key-order floor" iff p < 0.05 and CI lower > 0.
     Also reported: the 4-format excess on this machine and NC2-G with json_keyorder only (placebo v1, replicated).
DESCRIPTIVE: quality-outcome rates by serializer.

    PYTHONPATH=src python reports/order_v1/analysis.py --stage-a <run A> [--stage-b <run B>] --out <json>
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import importlib.util
from pathlib import Path
from statistics import mean

# placebo v1 helpers (frozen, hash-pinned in its manifest), loaded under a unique module name
_spec = importlib.util.spec_from_file_location(
    "placebo_v1_analysis", Path(__file__).resolve().parents[1] / "placebo_v1" / "analysis.py")
_pv1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pv1)
_boot, _signflip, load_cells, samples_per_cell = _pv1._boot, _pv1._signflip, _pv1.load_cells, _pv1.samples_per_cell

from state_interface.analysis.metrics import action_outcome, quality_outcome  # noqa: E402
from state_interface.workflow.metrics import excess_analysis, state_excess  # noqa: E402

STAGE_A = ("json", "json_keyorder", "json_toporder", "json_innerorder", "json_perm1", "json_perm2")
VARIANTS = STAGE_A[1:]
FACTORS = ("json_toporder", "json_innerorder")
STAGE_B = ("key_value", "natural_language", "predicates")
PRIMARY = ("json", "key_value", "natural_language", "predicates")
QUALITY = ("optimal", "valid_suboptimal", "invalid", "parse_failure")
SEED = 20261229


def _signflip_two(vals, rng, n=10000):
    est = abs(mean(vals))
    ge = sum(abs(mean(v * rng.choice((-1, 1)) for v in vals)) >= est - 1e-12 for _ in range(n))
    return (ge + 1) / (n + 1)


def holm(ps: dict[str, float]) -> dict[str, float]:
    order = sorted(ps, key=ps.get)
    m, out, run = len(order), {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[k]))
        out[k] = run
    return out


def analyze(stage_a: Path, stage_b: Path | None, n_perm: int = 1000) -> dict:
    k = samples_per_cell(stage_a)
    a = load_cells(stage_a, STAGE_A, k)
    cells = {s: dict(v) for s, v in a.items()}
    if stage_b is not None:
        if samples_per_cell(stage_b) != k:
            raise SystemExit("samples_per_cell differs between stages")
        b = load_cells(stage_b, STAGE_B, k)
        if set(b) != set(a):
            raise SystemExit(f"state sets differ: {len(a)} stage A vs {len(b)} stage B")
        for s in cells:
            cells[s].update(b[s])
    states = sorted(cells)
    rng = random.Random(SEED)

    def outs(fn, s, f):
        return [fn(r) for r in cells[s][f]]

    def pair_ex(fn, s, x, y):
        return state_excess({x: outs(fn, s, x), y: outs(fn, s, y)})[2]

    res: dict = {"status": "order v1 analysis (frozen before data)", "stage_a": str(stage_a),
                 "stage_b": str(stage_b) if stage_b else None, "n_states": len(states), "samples_per_cell": k}

    # P1 + P2
    ex, opt = {}, {}
    for i, v in enumerate(VARIANTS):
        ex[v] = excess_analysis({s: {"json": outs(action_outcome, s, "json"), v: outs(action_outcome, s, v)}
                                 for s in states}, SEED + 1 + i, n_perm)
        d = [mean(x == "optimal" for x in outs(quality_outcome, s, v))
             - mean(x == "optimal" for x in outs(quality_outcome, s, "json")) for s in states]
        opt[v] = {"estimate": mean(d), "ci95": _boot(d, rng), "p_two_sided": _signflip_two(d, rng)}
    hx = holm({v: ex[v]["p_one_sided"] for v in VARIANTS})
    ho = holm({v: opt[v]["p_two_sided"] for v in VARIANTS})
    for v in VARIANTS:
        ex[v]["p_holm"] = hx[v]
        opt[v]["p_holm"] = ho[v]
    p1 = ex["json_keyorder"]
    res["P1_placebo_replication_exact_excess"] = p1
    res["P1_positive"] = p1["p_one_sided"] < 0.05 and p1["excess_ci95"][0] > 0
    res["P2_variant_exact_excess"] = ex
    res["P2_variant_optimal_rate_minus_json"] = opt
    res["P2_factor_carries_placebo_effect"] = {
        f: ex[f]["p_holm"] < 0.05 and ex[f]["excess"] >= 0.5 * p1["excess"] for f in FACTORS}

    # P3
    floor = {s: mean(pair_ex(action_outcome, s, "json", v) for v in VARIANTS) for s in states}
    fv = [floor[s] for s in states]
    res["P3_keyorder_floor_exact"] = {"estimate": mean(fv), "ci95": _boot(fv, rng),
                                      "range_over_variants": [min(ex[v]["excess"] for v in VARIANTS),
                                                              max(ex[v]["excess"] for v in VARIANTS)]}

    # P4
    if stage_b is not None:
        res["P4_reference_4format_exact_excess"] = excess_analysis(
            {s: {f: outs(action_outcome, s, f) for f in PRIMARY} for s in states}, SEED + 20, n_perm)
        d, d1 = [], []
        for s in states:
            fm = mean(pair_ex(action_outcome, s, x, y) for x, y in itertools.combinations(PRIMARY, 2))
            d.append(fm - floor[s])
            d1.append(fm - pair_ex(action_outcome, s, "json", "json_keyorder"))
        res["P4_formats_minus_floor_exact"] = {"estimate": mean(d), "ci95": _boot(d, rng),
                                               "p_one_sided": _signflip(d, rng), "n_states": len(states)}
        res["P4_formats_exceed_floor"] = (res["P4_formats_minus_floor_exact"]["p_one_sided"] < 0.05
                                          and res["P4_formats_minus_floor_exact"]["ci95"][0] > 0)
        res["P4_NC2G_keyorder_only_exact"] = {"estimate": mean(d1), "ci95": _boot(d1, rng),
                                              "p_one_sided": _signflip(d1, rng), "n_states": len(states)}

    rates = {}
    for f in STAGE_A + (STAGE_B if stage_b else ()):
        row = {}
        for c in QUALITY:
            v = [mean(x == c for x in outs(quality_outcome, s, f)) for s in states]
            row[c] = {"rate": mean(v), "ci95": _boot(v, rng)}
        rates[f] = row
    res["quality_rates_by_serializer"] = rates
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-a", required=True, type=Path)
    ap.add_argument("--stage-b", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--permutations", type=int, default=1000)
    x = ap.parse_args()
    res = analyze(x.stage_a, x.stage_b, x.permutations)
    x.out.parent.mkdir(parents=True, exist_ok=True)
    x.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "quality_rates_by_serializer"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
