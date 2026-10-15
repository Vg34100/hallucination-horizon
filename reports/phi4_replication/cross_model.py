"""Pre-specified cross-model analyses for the Phi-4 replication (docs/phi4_replication/EXPERIMENT_SPEC.md §4).
Written before any Phi-4 evaluation output exists. Reads two frozen raw runs (read-only).

    python reports/phi4_replication/cross_model.py --qwen results/state_interface/poc_v2/si_poc_v2_qwen14b-hf-db1b8c434b \
        --phi4 results/state_interface/phi4_replication/<run_id> --out reports/phi4_replication/cross_model.json

1. Excess difference Phi-4 − Qwen (exact and quality), paired by state; bootstrap CI. Descriptive.
2. Optimal rate by serializer for each model, and per-state Spearman of optimal rates between models. Descriptive.
3. H-axis (fresh pre-specified test for Phi-4): on unique-optimal states whose optimal action is vertical,
   the per-state (mean over the three structured formats − NL) wrong-axis share among PARSED actions.
   One-sided: the 95% bootstrap lower bound > 0. Control: the same on horizontal-optimal unique states (reported only).
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase3_offline"))
from mitigation import spearman  # noqa: E402

PF = "<parse_failure>"
AXIS = {"N": "v", "S": "v", "E": "h", "W": "h"}
STRUCT = ("json", "key_value", "predicates")


def load(run: str):
    cells = defaultdict(lambda: defaultdict(list))
    info = {}
    for line in (Path(run) / "generations.jsonl").read_text().splitlines():
        g = json.loads(line)
        if g["status"] != "ok":
            continue
        cat = ("parse_failure" if not g["parse_ok"] else "optimal" if g["optimal_action"] else
               "valid_suboptimal" if g["valid_action"] else "invalid")
        cells[g["state_id"]][g["serializer_id"]].append((g["parsed_action"] or PF, cat))
        info[g["state_id"]] = g["optimal_actions"]
    return cells, info


def excess(cell: dict, idx: int) -> float:
    groups = [[x[idx] for x in cell[f]] for f in sorted(cell)]
    same = mean(mean(a != b for a, b in itertools.combinations(g, 2)) for g in groups)
    cross = mean(a != b for g1, g2 in itertools.combinations(groups, 2) for a in g1 for b in g2)
    return cross - same


def wrong_axis(xs, opt_axis):
    parsed = [a for a, _ in xs if a != PF]
    return sum(AXIS[a] != opt_axis for a in parsed) / len(parsed) if parsed else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen", required=True)
    ap.add_argument("--phi4", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    q, qi = load(a.qwen)
    p, pi = load(a.phi4)
    states = sorted(set(q) & set(p))
    assert len(states) == 200 and all(qi[s] == pi[s] for s in states)
    rng = random.Random(20261015)

    def boot(fn, ss=states):
        est = fn(ss)
        reps = sorted(fn([rng.choice(ss) for _ in ss]) for _ in range(2000))
        return {"estimate": est, "ci95": [reps[49], reps[1949]], "ci_lower_one_sided_95": reps[99], "n_states": len(ss)}

    res = {"status": "SECONDARY-CROSS-MODEL (pre-specified)", "qwen_run": a.qwen, "phi4_run": a.phi4}
    for name, idx in (("exact", 0), ("quality", 1)):
        res[f"excess_difference_phi4_minus_qwen_{name}"] = boot(lambda ss, i=idx: mean(excess(p[s], i) - excess(q[s], i) for s in ss))
    fmts = sorted(q[states[0]])
    opt = lambda c, f, s: mean(cat == "optimal" for _, cat in c[s][f])  # noqa: E731
    res["optimal_rate_by_serializer"] = {m: {f: mean(opt(c, f, s) for s in states) for f in fmts} for m, c in (("qwen", q), ("phi4", p))}
    res["spearman_per_state_optimal_rate_between_models"] = {
        f: boot(lambda ss, f=f: spearman([opt(q, f, s) for s in ss], [opt(p, f, s) for s in ss])) for f in fmts}
    for label, axis in (("H_axis_vertical_PRESPECIFIED", "v"), ("CONTROL_horizontal", "h")):
        ss = [s for s in states if len(pi[s]) == 1 and AXIS[pi[s][0]] == axis]

        def diff(sub, axis=axis):
            vals = []
            for s in sub:
                nl = wrong_axis(p[s]["natural_language"], axis)
                st = [wrong_axis(p[s][f], axis) for f in STRUCT]
                if nl is None or any(x is None for x in st):
                    continue
                vals.append(mean(st) - nl)
            return mean(vals)
        res[f"phi4_{label}"] = boot(diff, ss)
        res[f"qwen_{label}_reference"] = {"estimate": mean(
            mean(wrong_axis(q[s][f], axis) for f in STRUCT) - wrong_axis(q[s]["natural_language"], axis)
            for s in ss if all(wrong_axis(q[s][f], axis) is not None for f in STRUCT + ("natural_language",)))}
    res["H_axis_supported"] = res["phi4_H_axis_vertical_PRESPECIFIED"]["ci_lower_one_sided_95"] > 0
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
