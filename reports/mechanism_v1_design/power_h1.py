"""Power of the frozen mechanism v1 H1 test (CPU only; no model; pre-data). docs/mechanism_v1/EXPERIMENT_SPEC.md §7.

H1 statistic: mean over the 24 vertical-optimal states of d_s = mean over the 2 conventions of
[WA(pred, bare) - WA(pred, labelled)], 5 samples per cell, i.e. 10 samples per arm per state.
Test: one-sided sign-flip permutation, alpha = 0.05 (as in analysis/mechanism.py).

Behaviour model (an ASSUMPTION): each state has its own bare wrong-axis probability p_s ~ Beta(a, b), and the
labelled arm has max(p_s - delta, 0). Two base-rate scenarios:
  high: mean 0.40 (Beta(1.2, 1.8)), near the POC v2 predicates vertical WA (0.51 of parsed choices);
  low:  mean 0.20 (Beta(0.8, 3.2)), if fresh states show less wrong-axis behaviour.

    python reports/mechanism_v1_design/power_h1.py --out reports/mechanism_v1_design/power_h1.json
"""

import argparse
import json
import random
from statistics import mean

SCENARIOS = {"high_base_0.40": (1.2, 1.8), "low_base_0.20": (0.8, 3.2)}
DELTAS = (0.0, 0.05, 0.10, 0.15, 0.20)


def power(rng, a, b, delta, n_states=24, k=10, reps=1000, perms=1000):
    hits = 0
    for _ in range(reps):
        d = []
        for _ in range(n_states):
            p = rng.betavariate(a, b)
            q = max(p - delta, 0.0)
            d.append(sum(rng.random() < p for _ in range(k)) / k - sum(rng.random() < q for _ in range(k)) / k)
        est = mean(d)
        ge = sum(mean(x * rng.choice((-1, 1)) for x in d) >= est - 1e-12 for _ in range(perms))
        hits += (ge + 1) / (perms + 1) <= 0.05
    return hits / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=1000)
    args = ap.parse_args()
    rng = random.Random(20261014)
    res = {"assumption": __doc__, "reps": args.reps, "permutations": 1000, "results": {}}
    for name, (a, b) in SCENARIOS.items():
        res["results"][name] = {str(dl): power(rng, a, b, dl, reps=args.reps) for dl in DELTAS}
        print(name, res["results"][name], flush=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
