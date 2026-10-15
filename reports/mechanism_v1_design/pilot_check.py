"""Mechanism v1 PILOT feasibility check (docs/mechanism_v1/EXPERIMENT_SPEC.md §5; go rule fixed before data).

Go rule for the main experiment:
  G1: parse-failure rate <= 0.10 in every cell (each of the 8 serializer conditions, pooled over pilot states);
  G2: at least one predicates wrong-axis choice on a vertical-optimal state (bare or labelled).

Also reports raw COUNTS of wrong-axis (WA) and wrong-sign (WS) choices per cell and by optimal axis, plus
optimal / illegal rates and token lengths. Descriptive only: the pilot does NOT test H1-H3, and nothing here may
change the main design.

    python reports/mechanism_v1_design/pilot_check.py --run <pilot run dir> --out <json>
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

AXIS = {"N": "v", "S": "v", "E": "h", "W": "h"}
OPP = {"N": "S", "S": "N", "E": "W", "W": "E"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    gens = [json.loads(l) for l in (Path(a.run) / "generations.jsonl").read_text().splitlines()]
    cells: dict[str, list[dict]] = defaultdict(list)
    for g in gens:
        cells[g["serializer_id"]].append(g)
    out_cells = {}
    for ser, xs in sorted(cells.items()):
        ok = [g for g in xs if g["status"] == "ok"]
        row = {"n": len(xs), "status_ok": len(ok),
               "parse_failure_rate": mean(not g["parse_ok"] for g in ok),
               "optimal_rate": mean(bool(g["optimal_action"]) for g in ok),
               "illegal_rate": mean(g["parse_ok"] and not g["valid_action"] for g in ok),
               "truncations": sum((g.get("provider_metadata") or {}).get("stop_reason") == "length" for g in ok),
               "input_tokens_mean": mean((g.get("provider_metadata") or {}).get("input_tokens", 0) for g in ok),
               "output_tokens_mean": mean((g.get("provider_metadata") or {}).get("new_tokens", 0) for g in ok)}
        for axis in ("v", "h"):
            sub = [g for g in ok if AXIS[g["optimal_actions"][0]] == axis]
            parsed = [g for g in sub if g["parse_ok"]]
            row[f"{'vertical' if axis == 'v' else 'horizontal'}_optimal"] = {
                "n": len(sub),
                "wrong_axis_count": sum(AXIS[g["parsed_action"]] != axis for g in parsed),
                "wrong_sign_count": sum(g["parsed_action"] == OPP[g["optimal_actions"][0]] for g in parsed),
                "parse_failures": len(sub) - len(parsed)}
        out_cells[ser] = row
    g1 = all(r["parse_failure_rate"] <= 0.10 for r in out_cells.values())
    pred_vert_wa = sum(r["vertical_optimal"]["wrong_axis_count"] for s, r in out_cells.items() if s.startswith("predicates"))
    g2 = pred_vert_wa >= 1
    res = {"status": "EXPLORATORY / CALIBRATION PILOT - feasibility only; does not test H1-H3",
           "run": a.run, "n_generations": len(gens), "statuses_ok": sum(g["status"] == "ok" for g in gens),
           "G1_parse_failure_le_0.10_every_cell": g1, "G2_predicates_vertical_wrong_axis_count": pred_vert_wa,
           "G2_pass": g2, "GO": g1 and g2, "cells": out_cells}
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "cells"}, indent=2))
    for s, r in out_cells.items():
        v, h = r["vertical_optimal"], r["horizontal_optimal"]
        print(f"{s:38s} pf={r['parse_failure_rate']:.3f} opt={r['optimal_rate']:.3f} ill={r['illegal_rate']:.3f} "
              f"vert WA={v['wrong_axis_count']} WS={v['wrong_sign_count']} | horiz WA={h['wrong_axis_count']} WS={h['wrong_sign_count']} "
              f"| trunc={r['truncations']} in={r['input_tokens_mean']:.0f} out={r['output_tokens_mean']:.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
