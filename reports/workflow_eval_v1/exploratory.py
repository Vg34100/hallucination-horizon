"""Workflow evaluation v1: EXPLORATORY analyses, written AFTER the frozen analysis had been run and read (2026-10-21).
Not pre-specified; nothing here changes or replaces H-W1, H-W2, NC1 or NC2.

E1  paired optimal-rate (and dead-end-rate) differences between formats, per state, with state-bootstrap 95% CIs;
    the placebo difference json - json_keyorder is the empirical floor for a semantically null surface change.
E2  exact excess for each of the 6 primary-format pairs and for the placebo pair (state bootstrap CIs).
E3  per-state optimal-rate range across the 4 primary formats vs the json/json_keyorder absolute difference.

    PYTHONPATH=src python reports/workflow_eval_v1/exploratory.py --run <dir> --out <json>
"""

import argparse
import itertools
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

from state_interface.workflow.metrics import state_excess

PRIMARY = ("natural_language", "json", "key_value", "predicates")
PF = "<parse_failure>"


def boot(vals, rng, b=2000):
    n = len(vals)
    reps = sorted(mean(rng.choice(vals) for _ in range(n)) for _ in range(b))
    return [reps[int(0.025 * (b - 1))], reps[int(0.975 * (b - 1))]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cells = defaultdict(lambda: defaultdict(dict))
    for line in (Path(a.run) / "samples.jsonl").read_text().splitlines():
        r = json.loads(line)
        s0, ser, sid = r["pool_key"]
        if s0 == sid and r["index"] < 5:
            cells[s0][ser][r["index"]] = r
    states = sorted(cells)
    rng = random.Random(20261021)
    rate = lambda s, f, c: mean(cells[s][f][i]["category"] == c for i in range(5))  # noqa: E731
    act = lambda s, f: [cells[s][f][i]["parsed_action"] or PF for i in range(5)]  # noqa: E731
    out = {"status": "EXPLORATORY (post hoc, after the frozen analysis)", "n_states": len(states)}
    pairs = list(itertools.combinations(PRIMARY, 2)) + [("json", "json_keyorder")]
    e1 = {}
    for c in ("optimal", "dead_end"):
        for f, g in pairs:
            d = [rate(s, f, c) - rate(s, g, c) for s in states]
            e1[f"{c}:{f}-{g}"] = {"diff": mean(d), "ci95": boot(d, rng)}
    out["E1_paired_rate_differences"] = e1
    e2 = {}
    for f, g in pairs:
        ex = [state_excess({f: act(s, f), g: act(s, g)})[2] for s in states]
        e2[f"{f}|{g}"] = {"excess": mean(ex), "ci95": boot(ex, rng)}
    out["E2_pairwise_exact_excess"] = e2
    rng_ = [max(rate(s, f, "optimal") for f in PRIMARY) - min(rate(s, f, "optimal") for f in PRIMARY) for s in states]
    plc = [abs(rate(s, "json", "optimal") - rate(s, "json_keyorder", "optimal")) for s in states]
    out["E3_state_optimal_range"] = {"primary_range_mean": mean(rng_), "primary_range_ci95": boot(rng_, rng),
                                     "placebo_absdiff_mean": mean(plc), "placebo_absdiff_ci95": boot(plc, rng),
                                     "note": "a 4-way range is not comparable in scale to a 2-way absolute difference; descriptive"}
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    for k, v in e1.items():
        print(f"E1 {k:40s} {v['diff']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")
    for k, v in e2.items():
        print(f"E2 {k:40s} {v['excess']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]")
    print("E3", {k: v for k, v in out["E3_state_optimal_range"].items() if k != "note"})


if __name__ == "__main__":
    main()
