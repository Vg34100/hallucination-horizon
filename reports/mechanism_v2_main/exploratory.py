"""Mechanism v2 main: EXPLORATORY (post hoc, written 2026-10-21 after the frozen analysis was read; not pre-specified).

X1 direction-bias decomposition. Labelling could lower vertical-state wrong-axis choices either by better axis
   binding or by a general shift towards vertical moves. A pure vertical shift of size b raises the vertical-choice
   share on BOTH state types by b: H1 = +b on vertical states and control = -b on horizontal states. We report:
     bias_est    = -control                (labelled - bare vertical-choice share on horizontal states)
     binding_est = H1 - bias_est = H1 + control (the part of H1 not explained by a uniform shift to vertical)
   two-sample state bootstrap (vertical and horizontal states resampled independently), B = 4000.
X2 residual gap: WA(predicates, labelled) - WA(NL, labelled) on vertical states, averaged over conventions (paired).
"""
import json, random, sys
from statistics import mean
sys.path.insert(0, "src")
from state_interface.analysis.mechanism import load_cells

AXIS = {"N": "v", "S": "v", "E": "h", "W": "h"}


def boot2(a, b, f, rng, n=4000):
    reps = sorted(f(mean(rng.choice(a) for _ in a), mean(rng.choice(b) for _ in b)) for _ in range(n))
    return [reps[int(0.025 * (n - 1))], reps[int(0.975 * (n - 1))]]


def boot1(a, rng, n=4000):
    reps = sorted(mean(rng.choice(a) for _ in a) for _ in range(n))
    return [reps[int(0.025 * (n - 1))], reps[int(0.975 * (n - 1))]]


def main(run, out):
    rates, opt = load_cells(run)
    rng = random.Random(20261021)
    vert = sorted(s for s in rates if AXIS[opt[s]] == "v")
    horiz = sorted(s for s in rates if AXIS[opt[s]] == "h")
    wa = lambda s, f, l: mean(rates[s][(f, c, l)]["wrong_axis"] for c in ("yup", "ydown"))  # noqa: E731
    h1 = [wa(s, "predicates", "bare") - wa(s, "predicates", "labelled") for s in vert]
    ctl = [wa(s, "predicates", "bare") - wa(s, "predicates", "labelled") for s in horiz]
    res = {"status": "EXPLORATORY (post hoc)",
           "X1_H1": mean(h1), "X1_control": mean(ctl),
           "X1_bias_est": -mean(ctl), "X1_bias_ci95": [-x for x in reversed(boot1(ctl, rng))],
           "X1_binding_est": mean(h1) + mean(ctl), "X1_binding_ci95": boot2(h1, ctl, lambda a, b: a + b, rng)}
    gap = [wa(s, "predicates", "labelled") - wa(s, "natural_language", "labelled") for s in vert]
    gap_b = [wa(s, "predicates", "bare") - wa(s, "natural_language", "bare") for s in vert]
    res.update({"X2_residual_gap_labelled": mean(gap), "X2_ci95": boot1(gap, rng),
                "X2_gap_bare": mean(gap_b), "X2_bare_ci95": boot1(gap_b, rng),
                "X2_share_of_bare_gap_closed_by_labels": 1 - mean(gap) / mean(gap_b)})
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
