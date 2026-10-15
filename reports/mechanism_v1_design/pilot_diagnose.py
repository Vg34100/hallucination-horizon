"""Mechanism v1 pilot: independent re-parse plus EXPLORATORY diagnosis (written after seeing the go-rule result).

* Re-parses every raw output with the frozen ``final_line/v1`` parser and re-scores it against the stored optimal
  set; counts mismatches with the stored fields.
* Breaks parse failures down by cell and reason (truncation at max_tokens vs other).
* Runs the frozen ``mechanism_analysis/v1`` on the pilot DESCRIPTIVELY. The pilot does not test H1-H3; those
  numbers are 8-state calibration descriptions only and may not change the main design.

    PYTHONPATH=src python reports/mechanism_v1_design/pilot_diagnose.py --run <dir> --out <json>
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from state_interface.analysis.mechanism import analyze
from state_interface.parsing import parse_action_final_line


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    gens = [json.loads(l) for l in (Path(a.run) / "generations.jsonl").read_text().splitlines()]
    reparse = rescore = 0
    pf: dict[str, Counter] = defaultdict(Counter)
    for g in gens:
        r = parse_action_final_line(g["raw_output"])
        reparse += (r.action if r.ok else None) != (g["parsed_action"] if g["parse_ok"] else None)
        rescore += bool(r.ok and r.action in g["optimal_actions"]) != bool(g["optimal_action"])
        if not g["parse_ok"]:
            trunc = (g.get("provider_metadata") or {}).get("stop_reason") == "length"
            pf[g["serializer_id"]]["truncated_at_max_tokens" if trunc else f"other:{g['parse_failure_reason']}"] += 1
    try:
        mech = analyze(a.run)
    except Exception as e:  # report, do not hide
        mech = {"error": repr(e)}
    out = {"status": "EXPLORATORY / CALIBRATION PILOT - does not test H1-H3",
           "reparse_mismatches": reparse, "rescore_mismatches": rescore,
           "parse_failures_by_cell": {k: dict(v) for k, v in sorted(pf.items())},
           "mechanism_analysis_v1_descriptive": mech}
    Path(a.out).write_text(json.dumps(out, indent=2, default=str) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "mechanism_analysis_v1_descriptive"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
