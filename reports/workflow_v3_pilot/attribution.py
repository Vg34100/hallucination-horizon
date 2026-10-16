"""wf3 budget and prompt attribution (docs/workflow_v1/DESIGN_v3.md §3, §5). Frozen before any wf3 output.

DESCRIPTIVE ONLY: not a feasibility criterion and not paper evidence.

1. Budget (within the wf3 main pilot). Every quantity is recomputed at the 1,024-token counterfactual: a
   sample with more than 1,024 new tokens would have been truncated, i.e. a parse failure; every other sample is
   unchanged. This relies on the prefix property checked by prefix_check.py.
2. Prompt (wf3 attribution arm vs the wf2 pilot). Both are evaluated at 1,024 tokens on the arm's states, paired
   by (state, format):
   * parse-failure rate;
   * format-failure rate (parse failures among samples that finished within 1,024 tokens);
   * truncation;
   * optimal rate.
   Each is reported as wf3 − wf2, with a state-bootstrap 95% CI.

    python reports/workflow_v3_pilot/attribution.py --wf3 <main pilot dir> --arm <attribution dir> \
        --wf2 results/workflow_v2/pilot/wf2_pilot_qwen14b-2b78db5048 --out <json>
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

CUT = 1024


def load(run: str, k: int = 5) -> list[dict]:
    out = []
    for line in (Path(run) / "samples.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["pool_key"][0] == r["pool_key"][2] and r["index"] < k:
            out.append(r)
    return out


def at_cut(r: dict) -> dict:
    """Outcome at the 1,024-token budget (identity for runs that already used 1,024)."""
    n = r["meta"]["new_tokens"]
    trunc = n > CUT or (n == CUT and r["meta"]["stop_reason"] == "length")
    pf = trunc or r["category"] == "parse_failure"
    return {"truncated": trunc, "parse_failure": pf, "optimal": (not trunc) and r["category"] == "optimal",
            "format_failure": None if trunc else r["category"] == "parse_failure"}


def rates(rs: list[dict], fn) -> dict:
    by = defaultdict(list)
    for r in rs:
        by[r["pool_key"][1]].append(fn(r))
    keys = ("truncated", "parse_failure", "optimal")
    res = {f: {k: mean(x[k] for x in xs) for k in keys} for f, xs in sorted(by.items())}
    for f, xs in sorted(by.items()):
        ff = [x["format_failure"] for x in xs if x["format_failure"] is not None]
        res[f]["format_failure_among_completed"] = mean(ff) if ff else None
    return res


def actual(r: dict) -> dict:
    trunc = r["meta"]["stop_reason"] == "length"
    return {"truncated": trunc, "parse_failure": r["category"] == "parse_failure", "optimal": r["category"] == "optimal",
            "format_failure": None if trunc else r["category"] == "parse_failure"}


def paired(a: list[dict], b: list[dict], key: str, seed: int = 0, n_boot: int = 2000) -> dict:
    """wf3 (a) − wf2 (b) per state, averaged over formats. Bootstrap over states."""
    def cell_means(rs):
        c = defaultdict(list)
        for r in rs:
            v = at_cut(r)[key]
            if v is not None:
                c[(r["pool_key"][0], r["pool_key"][1])].append(v)
        return {k: mean(v) for k, v in c.items()}
    ca, cb = cell_means(a), cell_means(b)
    states = sorted({s for s, _ in ca} & {s for s, _ in cb})
    diffs = []
    for s in states:
        ks = [k for k in ca if k[0] == s and k in cb]
        if ks:
            diffs.append(mean(ca[k] - cb[k] for k in ks))
    rng = random.Random(seed)
    reps = sorted(mean(rng.choice(diffs) for _ in diffs) for _ in range(n_boot))
    return {"wf3_minus_wf2": mean(diffs), "ci95": [reps[int(0.025 * (n_boot - 1))], reps[int(0.975 * (n_boot - 1))]],
            "n_states": len(diffs)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wf3", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--wf2", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    main_s, arm, wf2 = load(a.wf3), load(a.arm), load(a.wf2)
    arm_states = {r["pool_key"][0] for r in arm}
    wf2_m = [r for r in wf2 if r["pool_key"][0] in arm_states]
    out = {
        "status": "DESCRIPTIVE attribution (frozen before wf3 data); not a criterion; not paper evidence",
        "budget_within_wf3_pilot": {"at_2048_actual": rates(main_s, actual), "at_1024_counterfactual": rates(main_s, at_cut),
                                     "pooled_truncation_2048": mean(actual(r)["truncated"] for r in main_s),
                                     "pooled_truncation_1024_counterfactual": mean(at_cut(r)["truncated"] for r in main_s),
                                     "new_tokens_max": max(r["meta"]["new_tokens"] for r in main_s)},
        "prompt_attribution_at_1024": {
            "n_states": len(arm_states),
            "wf2_by_format": rates(wf2_m, at_cut), "wf3_arm_by_format": rates(arm, at_cut),
            "paired": {k: paired(arm, wf2_m, k) for k in ("parse_failure", "format_failure", "truncated", "optimal")}},
        "prompt_arm_at_2048": rates(arm, actual),
    }
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
