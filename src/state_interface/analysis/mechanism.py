"""Mechanism v1 analysis (``mechanism_analysis/v1``; docs/mechanism_v1/EXPERIMENT_SPEC.md §4).

Design: unique-optimal states × format {natural_language, predicates} × convention {yup, ydown} ×
labelling {bare, labelled} × 5 samples. Per (state, cell), with denominator = all samples (parse
failures count as neither error type):

* wrong-axis rate (WA): share of choices on the other axis than the optimal action
  (E/W when the optimal action is N/S, and vice versa);
* wrong-sign rate (WS): share of choices that are the opposite direction on the optimal axis
  (S when N is optimal, ...);
* optimal, illegal and parse-failure rates.

Tests (one-sided; per-state paired differences; percentile bootstrap over states, B = 2000; sign-flip
permutation test over states, 10,000 draws; minimum p ≈ 1e-4):
* H1 PRIMARY: on vertical-optimal states in predicates, WA(bare) − WA(labelled), averaged over the two
  conventions, is > 0.
* H2 SECONDARY: on vertical-optimal states, WS(ydown) − WS(yup), averaged over formats and labelling, is > 0.
* H3 SECONDARY: the H1 labelling effect is larger in predicates than in NL (difference of differences > 0).
Everything else is descriptive.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

AXIS = {"N": "v", "S": "v", "E": "h", "W": "h"}
OPP = {"N": "S", "S": "N", "E": "W", "W": "E"}
FORMATS = ("natural_language", "predicates")
CONVS = ("yup", "ydown")
LABELS = ("bare", "labelled")


def _cell(ser: str) -> tuple[str, str, str]:
    for f in FORMATS:
        if ser.startswith(f + "_"):
            conv, lab = ser[len(f) + 1:].split("_")
            return f, conv, lab
    raise ValueError(ser)


def load_cells(run_dir: str | Path) -> tuple[dict, dict]:
    """-> (rates[state][(fmt, conv, lab)] = dict, optimal_action[state])"""
    gens = [json.loads(l) for l in (Path(run_dir) / "generations.jsonl").read_text().splitlines()]
    acts: dict = defaultdict(lambda: defaultdict(list))
    opt: dict[str, str] = {}
    for g in gens:
        if g.get("status") != "ok":
            continue
        (o,) = g["optimal_actions"]  # unique-optimal bank by construction
        opt[g["state_id"]] = o
        acts[g["state_id"]][_cell(g["serializer_id"])].append((g["parsed_action"], g.get("valid_action")))
    rates: dict = defaultdict(dict)
    for s, cells in acts.items():
        o = opt[s]
        for c, xs in cells.items():
            n = len(xs)
            parsed = [a for a, _ in xs if a]
            rates[s][c] = {
                "n": n,
                "wrong_axis": sum(AXIS[a] != AXIS[o] for a in parsed) / n,
                "wrong_sign": sum(a == OPP[o] for a in parsed) / n,
                "optimal": sum(a == o for a in parsed) / n,
                "illegal": sum(v is False for a, v in xs if a) / n,
                "parse_failure": (n - len(parsed)) / n,
                "wrong_axis_parsed_only": (sum(AXIS[a] != AXIS[o] for a in parsed) / len(parsed)) if parsed else None,
            }
    return rates, opt


def _test(diffs: list[float], rng: random.Random, n_boot: int = 2000, n_perm: int = 10000) -> dict[str, Any]:
    est = mean(diffs)
    n = len(diffs)
    boots = sorted(mean(rng.choice(diffs) for _ in range(n)) for _ in range(n_boot))
    ge = sum(mean(d * rng.choice((-1, 1)) for d in diffs) >= est - 1e-12 for _ in range(n_perm))
    return {"estimate": est, "ci95": [boots[int(0.025 * (n_boot - 1))], boots[int(0.975 * (n_boot - 1))]],
            "ci_lower_one_sided_95": boots[int(0.05 * (n_boot - 1))], "p_one_sided": (ge + 1) / (n_perm + 1), "n_states": n}


def analyze(run_dir: str | Path, seed: int = 20261018) -> dict[str, Any]:
    rates, opt = load_cells(run_dir)
    rng = random.Random(seed)
    vert = [s for s in rates if AXIS[opt[s]] == "v"]
    horiz = [s for s in rates if AXIS[opt[s]] == "h"]

    def m(s, metric, fmt=None, conv=None, lab=None):
        cells = [c for c in rates[s] if (fmt is None or c[0] == fmt) and (conv is None or c[1] == conv) and (lab is None or c[2] == lab)]
        return mean(rates[s][c][metric] for c in cells)

    h1 = [m(s, "wrong_axis", "predicates", lab="bare") - m(s, "wrong_axis", "predicates", lab="labelled") for s in vert]
    h2 = [m(s, "wrong_sign", conv="ydown") - m(s, "wrong_sign", conv="yup") for s in vert]
    h3 = [(m(s, "wrong_axis", "predicates", lab="bare") - m(s, "wrong_axis", "predicates", lab="labelled"))
          - (m(s, "wrong_axis", "natural_language", lab="bare") - m(s, "wrong_axis", "natural_language", lab="labelled")) for s in vert]
    desc = {}
    for subset, states in (("vertical_optimal", vert), ("horizontal_optimal", horiz)):
        desc[subset] = {f"{f}|{c}|{l}": {k: mean(rates[s][(f, c, l)][k] for s in states)
                                         for k in ("optimal", "wrong_axis", "wrong_sign", "illegal", "parse_failure")}
                        for f in FORMATS for c in CONVS for l in LABELS if states}
    return {
        "analysis_version": "mechanism_analysis/v1", "n_states": len(rates), "n_vertical": len(vert), "n_horizontal": len(horiz),
        "H1_PRIMARY_predicates_label_effect_on_wrong_axis_vertical": _test(h1, rng),
        "H2_SECONDARY_ydown_minus_yup_wrong_sign_vertical": _test(h2, rng),
        "H3_SECONDARY_label_effect_predicates_minus_nl": _test(h3, rng),
        "CONTROL_horizontal_predicates_label_effect_on_wrong_axis":
            _test([m(s, "wrong_axis", "predicates", lab="bare") - m(s, "wrong_axis", "predicates", lab="labelled") for s in horiz], rng)
            if horiz else None,
        "descriptive_means": desc,
    }
