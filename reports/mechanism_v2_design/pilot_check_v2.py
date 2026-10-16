"""Mechanism v2 PILOT go rule (docs/mechanism_v2/EXPERIMENT_SPEC.md §5; fixed before any v2 output).

G1: parse-failure rate <= 0.10 in every one of the 8 cells (pooled over pilot states)        [unchanged from v1]
G2: >= 1 predicates wrong-axis choice on a vertical-optimal state (bare or labelled)         [unchanged from v1]
G3: truncation at the 1,536-token budget <= 0.05 in every cell                                [new]
G4: projected main-run GPU time <= 4.0 h = mean batch latency x 384 batches + 5 min load      [new; user cost cap]

Also reports, descriptively, WA and WS counts (separately), illegal and optimal rates, and parse failures split
into truncation vs. answer-format failure, per cell. The 1,024-token counterfactual is included: a sample with
more than 1,024 new tokens would have been truncated. The pilot does NOT test H1-H3.

    python reports/mechanism_v2_design/pilot_check_v2.py --run <dir> --out <json>
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

AXIS = {"N": "v", "S": "v", "E": "h", "W": "h"}
OPP = {"N": "S", "S": "N", "E": "W", "W": "E"}
MAIN_BATCHES = 384


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    gens = [json.loads(l) for l in (Path(a.run) / "generations.jsonl").read_text().splitlines()]
    cells = defaultdict(list)
    for g in gens:
        cells[g["serializer_id"]].append(g)
    pm = lambda g: g.get("provider_metadata") or {}
    out_cells = {}
    for ser, xs in sorted(cells.items()):
        ok = [g for g in xs if g["status"] == "ok"]
        trunc = [pm(g).get("stop_reason") == "length" for g in ok]
        row = {"n": len(xs), "status_ok": len(ok),
               "parse_failure_rate": mean(not g["parse_ok"] for g in ok),
               "truncation_rate": mean(trunc),
               "format_failure_rate": mean((not g["parse_ok"]) and not t for g, t in zip(ok, trunc)),
               "parse_failure_rate_at_1024_counterfactual": mean((not g["parse_ok"]) or pm(g).get("new_tokens", 0) > 1024 for g in ok),
               "optimal_rate": mean(bool(g["optimal_action"]) for g in ok),
               "illegal_rate": mean(g["parse_ok"] and not g["valid_action"] for g in ok),
               "input_tokens_mean": mean(pm(g).get("input_tokens", 0) for g in ok),
               "output_tokens_mean": mean(pm(g).get("new_tokens", 0) for g in ok)}
        for axis in ("v", "h"):
            sub = [g for g in ok if AXIS[g["optimal_actions"][0]] == axis]
            parsed = [g for g in sub if g["parse_ok"]]
            row["vertical_optimal" if axis == "v" else "horizontal_optimal"] = {
                "n": len(sub),
                "wrong_axis_count": sum(AXIS[g["parsed_action"]] != axis for g in parsed),
                "wrong_sign_count": sum(g["parsed_action"] == OPP[g["optimal_actions"][0]] for g in parsed),
                "parse_failures": len(sub) - len(parsed)}
        out_cells[ser] = row
    batches = {}
    for g in gens:
        batches[(g["state_id"], g["serializer_id"])] = pm(g).get("batch_latency_ms", 0) / 1000
    mean_batch = mean(batches.values())
    projected_h = (mean_batch * MAIN_BATCHES + 300) / 3600
    g1 = all(r["parse_failure_rate"] <= 0.10 for r in out_cells.values())
    wa = sum(r["vertical_optimal"]["wrong_axis_count"] for s, r in out_cells.items() if s.startswith("predicates"))
    g3 = all(r["truncation_rate"] <= 0.05 for r in out_cells.values())
    g4 = projected_h <= 4.0
    res = {"status": "EXPLORATORY / CALIBRATION PILOT - feasibility only; does not test H1-H3",
           "run": a.run, "n_generations": len(gens), "statuses_ok": sum(g["status"] == "ok" for g in gens),
           "G1_parse_failure_le_0.10_every_cell": g1,
           "G2_predicates_vertical_wrong_axis_count": wa, "G2_pass": wa >= 1,
           "G3_truncation_le_0.05_every_cell": g3,
           "G4_projected_main_hours": round(projected_h, 2), "G4_pass": g4,
           "mean_batch_latency_s": round(mean_batch, 1),
           "GO": g1 and wa >= 1 and g3 and g4, "cells": out_cells}
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "cells"}, indent=2))
    for s, r in out_cells.items():
        v, h = r["vertical_optimal"], r["horizontal_optimal"]
        print(f"{s:34s} pf={r['parse_failure_rate']:.3f} (trunc {r['truncation_rate']:.3f}, fmt {r['format_failure_rate']:.3f}; "
              f"@1024 {r['parse_failure_rate_at_1024_counterfactual']:.3f}) opt={r['optimal_rate']:.3f} ill={r['illegal_rate']:.3f} "
              f"vWA={v['wrong_axis_count']} vWS={v['wrong_sign_count']} hWA={h['wrong_axis_count']} hWS={h['wrong_sign_count']} "
              f"in={r['input_tokens_mean']:.0f} out={r['output_tokens_mean']:.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
