"""Single-swap study v1 STEP 1: reproduction check on luso (docs/swap_v1/SPEC.md section 4). Written before any output.

Re-runs json@v2 on the first 20 POC v2 states and compares each row with the order v1 stage A row that has the same
(state_id, sample_index), using the frozen placebo v1 rule (reports/placebo_v1/repro_check.py):
PASS iff prompt hash and seed match on every row, >= 95% of rows are token-identical and >= 95% have the same
exact-action outcome.

* PASS -> step 2a: configs/swap_v1/swap_v1_qwen14b.json (four swap arms), paired with stage A json@v2 and
  json_innerorder@v2 rows (analysis --ref <stage A run>).
* FAIL -> step 2b: configs/swap_v1/swap_v1_fresh_qwen14b.json (all six arms fresh); stage A rows are not used.

    PYTHONPATH=src python reports/swap_v1/repro_check.py --repro <run dir> --frozen <order v1 stage A run dir> --out <json>
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "placebo_v1_repro_check", Path(__file__).resolve().parents[1] / "placebo_v1" / "repro_check.py")
_rc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_rc)


def check(repro: Path, frozen: Path) -> dict:
    res = _rc.check(repro, frozen)
    res["status"] = "swap v1 step-1 reproduction check (placebo v1 rule, fixed before data)"
    res["next_step"] = ("2a: configs/swap_v1/swap_v1_qwen14b.json (pair with order v1 stage A json + innerorder)"
                        if res["PASS"] else "2b: configs/swap_v1/swap_v1_fresh_qwen14b.json (all six arms fresh)")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repro", required=True, type=Path)
    ap.add_argument("--frozen", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    res = check(a.repro, a.frozen)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
