"""EXPLORATORY offline format-ensembling analysis (docs/research_phase3/OFFLINE_MITIGATION_PLAN.md).

    python reports/phase3_offline/mitigation.py --run results/state_interface/poc_v2/si_poc_v2_qwen14b-hf-db1b8c434b \
        --out reports/phase3_offline/mitigation_qwen14b_poc_v2.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, pvariance

PF = "<parse_failure>"


def p_majority_optimal(votes: list[str], optimal: set[str]) -> float:
    """Exact probability that a majority vote with uniform random tie-breaking picks an optimal action."""
    c = Counter(votes)
    top = max(c.values())
    winners = [a for a, n in c.items() if n == top]
    return sum(a in optimal for a in winners) / len(winners)


def rank(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(a: list[float], b: list[float]) -> float:
    ra, rb = rank(a), rank(b)
    ma, mb = mean(ra), mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den if den else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    gens = [json.loads(l) for l in (Path(args.run) / "generations.jsonl").read_text().splitlines()]
    cells: dict = defaultdict(lambda: defaultdict(list))
    optimal: dict[str, set[str]] = {}
    for g in gens:
        if g["status"] != "ok":
            continue
        cells[g["state_id"]][g["serializer_id"]].append(g["parsed_action"] or PF)
        optimal[g["state_id"]] = set(g["optimal_actions"])
    fmts = sorted(next(iter(cells.values())))
    per_state = {}
    for s, c in cells.items():
        opt = optimal[s]
        assert all(len(c[f]) == 5 for f in fmts), s
        cross = mean(p_majority_optimal(list(combo), opt) for combo in itertools.product(*(c[f] for f in fmts)))
        single = {f: mean(p_majority_optimal(list(sub), opt) for sub in itertools.combinations(c[f], 4)) for f in fmts}
        one = {f: mean(a in opt for a in c[f]) for f in fmts}
        pairs = [(a, b) for f1, f2 in itertools.combinations(fmts, 2) for a in c[f1] for b in c[f2]]
        agreement = mean(a == b for a, b in pairs)
        per_state[s] = {"cross_ensemble": cross, "single_ensemble": single, "single_sample": one,
                        "cross_format_agreement": agreement, "mean_optimal": mean(one.values())}
    states = sorted(per_state)
    rng = random.Random(20261014)

    def boot(fn) -> dict:
        est = fn(states)
        reps = sorted(fn([rng.choice(states) for _ in states]) for _ in range(2000))
        return {"estimate": est, "ci95": [reps[49], reps[1949]]}

    best_post_hoc = max(fmts, key=lambda f: mean(per_state[s]["single_ensemble"][f] for s in states))
    res = {
        "status": "EXPLORATORY (docs/research_phase3/OFFLINE_MITIGATION_PLAN.md)", "run": args.run, "n_states": len(states),
        "E2_single_sample_optimal": {f: boot(lambda ss, f=f: mean(per_state[s]["single_sample"][f] for s in ss)) for f in fmts},
        "E1_cross_format_majority_of_4": boot(lambda ss: mean(per_state[s]["cross_ensemble"] for s in ss)),
        "E1_single_format_majority_of_4": {f: boot(lambda ss, f=f: mean(per_state[s]["single_ensemble"][f] for s in ss)) for f in fmts},
        "E1_cross_minus_single": {f: boot(lambda ss, f=f: mean(per_state[s]["cross_ensemble"] - per_state[s]["single_ensemble"][f] for s in ss)) for f in fmts},
        "E1_cross_minus_mean_single": boot(lambda ss: mean(per_state[s]["cross_ensemble"] - mean(per_state[s]["single_ensemble"].values()) for s in ss)),
        "E1_cross_minus_best_single_post_hoc": {"best_format_post_hoc": best_post_hoc, **boot(
            lambda ss: mean(per_state[s]["cross_ensemble"] - per_state[s]["single_ensemble"][best_post_hoc] for s in ss))},
        "E3_spearman_agreement_vs_optimal": boot(lambda ss: spearman([per_state[s]["cross_format_agreement"] for s in ss],
                                                                    [per_state[s]["mean_optimal"] for s in ss])),
        "E4_variance_across_states": {"cross_ensemble": pvariance([per_state[s]["cross_ensemble"] for s in states]),
                                      **{f: pvariance([per_state[s]["single_ensemble"][f] for s in states]) for f in fmts}},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
