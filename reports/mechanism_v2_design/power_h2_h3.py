"""Power of the mechanism H2 and H3 tests for the v2 main design (CPU; no model; pre-data).
docs/mechanism_v2/EXPERIMENT_SPEC.md §6. H1 power is unchanged from reports/mechanism_v1_design/power_h1.json because
the H1 design (24 vertical-optimal states, 10 samples per arm per state) is unchanged.

H2: d_s = WS(ydown) - WS(yup), each arm pooling 2 formats x 2 labellings x 5 samples = 20 samples per state.
H3: d_s = [WA(pred,bare)-WA(pred,lab)] - [WA(nl,bare)-WA(nl,lab)], 10 samples per arm per format per state.
Both are one-sided sign-flip permutation tests at alpha 0.05 over the 24 vertical-optimal states, as in
analysis/mechanism.py.

Behaviour model (ASSUMPTIONS, not pilot estimates):
  H2: per-state y-up wrong-sign probability p_s ~ Beta(a, b), mean 0.10 or 0.20; y-down = min(p_s + delta, 1).
  H3: NL bare WA ~ Beta mean 0.15 with no labelling effect; predicates bare WA ~ Beta mean 0.40 with effect delta.

    python reports/mechanism_v2_design/power_h2_h3.py --out reports/mechanism_v2_design/power_h2_h3.json
"""

import argparse
import json
import random
from statistics import mean

DELTAS = (0.0, 0.05, 0.10, 0.15, 0.20)


def _perm_p(rng, d, perms):
    est = mean(d)
    ge = sum(mean(x * rng.choice((-1, 1)) for x in d) >= est - 1e-12 for _ in range(perms))
    return (ge + 1) / (perms + 1)


def _rate(rng, p, k):
    return sum(rng.random() < p for _ in range(k)) / k


def power_h2(rng, a, b, delta, n=24, k=20, reps=400, perms=500):
    hits = 0
    for _ in range(reps):
        d = []
        for _ in range(n):
            p = rng.betavariate(a, b)
            d.append(_rate(rng, min(p + delta, 1.0), k) - _rate(rng, p, k))
        hits += _perm_p(rng, d, perms) <= 0.05
    return hits / reps


def power_h3(rng, delta, n=24, k=10, reps=400, perms=500):
    hits = 0
    for _ in range(reps):
        d = []
        for _ in range(n):
            pn = rng.betavariate(0.9, 5.1)
            pp = rng.betavariate(1.2, 1.8)
            d.append((_rate(rng, pp, k) - _rate(rng, max(pp - delta, 0), k)) - (_rate(rng, pn, k) - _rate(rng, pn, k)))
        hits += _perm_p(rng, d, perms) <= 0.05
    return hits / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = random.Random(20261016)
    res = {"assumption": __doc__, "reps": 400, "permutations": 500,
           "H2": {"base_0.10": {str(d): power_h2(rng, 0.8, 7.2, d) for d in DELTAS},
                  "base_0.20": {str(d): power_h2(rng, 1.0, 4.0, d) for d in DELTAS}},
           "H3": {str(d): power_h3(rng, d) for d in DELTAS}}
    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "assumption"}, indent=2))


if __name__ == "__main__":
    main()
