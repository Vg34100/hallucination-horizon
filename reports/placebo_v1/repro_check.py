"""Placebo v1 STEP 1: environment reproduction check (docs/placebo_v1/SPEC.md section 4). Written before any output.

Compares every json@v2 row of the reproduction run with the frozen POC v2 row that has the same
(state_id, sample_index). The generation seed is a pure function of (run seed, model, state, serializer, sample),
so identical code, weights and libraries should give identical tokens.

Rule (fixed before data):
* PASS iff the prompt hash and seed match on every row, AND at least 95% of rows have identical new_token_ids,
  AND at least 95% have the same exact-action outcome (parse failure as its own outcome).
* PASS -> step 2a: run configs/placebo_v1/placebo_v1_qwen14b.json (json_keyorder@v2 only) and pair it with the
  frozen POC v2 json@v2 rows.
* FAIL -> step 2b: run configs/placebo_v1/placebo_v1_fresh_qwen14b.json (json@v2 and json_keyorder@v2 in the same
  environment); the frozen json@v2 rows are not used for the placebo pair.

    PYTHONPATH=src python reports/placebo_v1/repro_check.py --repro <run dir> --frozen <POC v2 run dir> --out <json>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

TOKEN_MIN = 0.95
ACTION_MIN = 0.95


def _rows(run: Path, serializer: str) -> dict[tuple[str, int], dict]:
    out = {}
    for line in (run / "generations.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["serializer_id"] == serializer and r["serializer_version"] == "v2":
            key = (r["state_id"], r["sample_index"])
            if key in out:
                raise SystemExit(f"duplicate row {key} in {run}")
            out[key] = r
    return out


def _action(r: dict) -> str:
    return r["parsed_action"] if r["parse_ok"] else "<parse_failure>"


def check(repro: Path, frozen: Path) -> dict:
    new, old = _rows(repro, "json"), _rows(frozen, "json")
    if not new:
        raise SystemExit("no json@v2 rows in the reproduction run")
    missing = sorted(k for k in new if k not in old)
    if missing:
        raise SystemExit(f"reproduction rows without a frozen counterpart: {missing[:5]}")
    keys = sorted(new)
    errors = [k for k in keys if new[k].get("status") != "ok"]
    prompt_mismatch = [k for k in keys if new[k]["prompt_hash"] != old[k]["prompt_hash"]]
    seed_mismatch = [k for k in keys if new[k]["generation_seed"] != old[k]["generation_seed"]]
    tok = [new[k]["provider_metadata"].get("new_token_ids") == old[k]["provider_metadata"].get("new_token_ids") for k in keys]
    act = [_action(new[k]) == _action(old[k]) for k in keys]
    token_rate, action_rate = sum(tok) / len(keys), sum(act) / len(keys)
    passed = (not errors and not prompt_mismatch and not seed_mismatch
              and token_rate >= TOKEN_MIN and action_rate >= ACTION_MIN)
    fp_new = sorted({new[k]["provider_metadata"].get("load_fingerprint") for k in keys})
    fp_old = sorted({old[k]["provider_metadata"].get("load_fingerprint") for k in keys})
    return {
        "status": "placebo v1 step-1 reproduction check (rule fixed before data)",
        "repro_run": str(repro), "frozen_run": str(frozen), "n_rows": len(keys),
        "n_states": len({k[0] for k in keys}),
        "error_rows": len(errors), "prompt_hash_mismatches": len(prompt_mismatch), "seed_mismatches": len(seed_mismatch),
        "token_identical_rate": token_rate, "exact_action_agreement_rate": action_rate,
        "thresholds": {"token_identical_min": TOKEN_MIN, "exact_action_agreement_min": ACTION_MIN},
        "load_fingerprints": {"repro": fp_new, "frozen": fp_old},
        "PASS": passed,
        "next_step": ("2a: configs/placebo_v1/placebo_v1_qwen14b.json (pair with frozen json@v2)" if passed
                      else "2b: configs/placebo_v1/placebo_v1_fresh_qwen14b.json (fresh json@v2 + json_keyorder@v2)"),
    }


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
