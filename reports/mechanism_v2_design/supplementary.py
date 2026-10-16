"""Mechanism v2 MAIN pre-specified supplementary analyses (docs/mechanism_v2/EXPERIMENT_SPEC.md §4.2).
Frozen before any v2 output. The PRIMARY/SECONDARY tests are the unchanged src/state_interface/analysis/mechanism.py.

Every quantity below is per state on the vertical-optimal states (and on the horizontal control where stated).
Each gets a percentile bootstrap CI over states (B = 2000) and a one-sided sign-flip p-value (10,000), exactly as
in mechanism.py. They are SUPPLEMENTARY: they qualify H1-H3 and do not replace them.

S1  parsed-only versions of H1, H2 and H3 (denominator: parsed samples; cells with no parsed sample are skipped)
S2  parse-failure confound: PF(pred, bare) - PF(pred, labelled); truncation and format failure separately
S3  budget robustness: H1 recomputed at the 1,024-token counterfactual (new_tokens > 1,024 -> parse failure)
S4  length: mean input and output tokens per cell; output-token difference bare - labelled in predicates
S5  per-direction descriptive WA/WS (N, S, E, W optimal)

    PYTHONPATH=src python reports/mechanism_v2_design/supplementary.py --run <dir> --out <json>
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

from state_interface.analysis.mechanism import _test

AXIS = {"N": "v", "S": "v", "E": "h", "W": "h"}
OPP = {"N": "S", "S": "N", "E": "W", "W": "E"}


def _split(ser: str) -> tuple[str, str, str]:
    for f in ("natural_language", "predicates"):
        if ser.startswith(f + "_"):
            conv, lab = ser[len(f) + 1:].split("@")[0].split("_")
            return f, conv, lab
    raise ValueError(ser)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    gens = [json.loads(l) for l in (Path(a.run) / "generations.jsonl").read_text().splitlines()]
    pm = lambda g: g.get("provider_metadata") or {}
    by = defaultdict(list)  # (state, fmt, conv, lab) -> generations
    opt = {}
    for g in gens:
        by[(g["state_id"], *_split(g["serializer_id"]))].append(g)
        opt[g["state_id"]] = g["optimal_actions"][0]
    states = sorted(opt)

    def rate(xs, kind, cut=None):
        parsed = lambda g: g["parse_ok"] and not (cut and pm(g).get("new_tokens", 0) > cut)
        o = opt[xs[0]["state_id"]]
        if kind == "wa":
            return mean(parsed(g) and AXIS[g["parsed_action"]] != AXIS[o] for g in xs)
        if kind == "ws":
            return mean(parsed(g) and g["parsed_action"] == OPP[o] for g in xs)
        if kind == "pf":
            return mean(not parsed(g) for g in xs)
        if kind == "trunc":
            return mean(pm(g).get("stop_reason") == "length" for g in xs)
        if kind == "fmt":
            return mean((not g["parse_ok"]) and pm(g).get("stop_reason") != "length" for g in xs)
        if kind == "out":
            return mean(pm(g).get("new_tokens", 0) for g in xs)
        if kind in ("wa_p", "ws_p"):
            p = [g for g in xs if g["parse_ok"]]
            if not p:
                return None
            return mean((AXIS[g["parsed_action"]] != AXIS[o]) if kind == "wa_p" else (g["parsed_action"] == OPP[o]) for g in p)
        raise ValueError(kind)

    def m(s, kind, fmt=None, conv=None, lab=None, cut=None):
        vals = [rate(xs, kind, cut) for (st, f, c, l), xs in by.items()
                if st == s and (fmt is None or f == fmt) and (conv is None or c == conv) and (lab is None or l == lab)]
        vals = [v for v in vals if v is not None]
        return mean(vals) if vals else None

    rng = random.Random(20261023)
    vert = [s for s in states if AXIS[opt[s]] == "v"]
    horiz = [s for s in states if AXIS[opt[s]] == "h"]

    def test(pop, fn):
        d = [x for x in (fn(s) for s in pop) if x is not None]
        return _test(d, rng) if d else None

    def h1(kind, cut=None):
        def fn(s):
            v = [m(s, kind, "predicates", c, "bare", cut) for c in ("yup", "ydown")], [m(s, kind, "predicates", c, "labelled", cut) for c in ("yup", "ydown")]
            if None in v[0] + v[1]:
                return None
            return mean(v[0]) - mean(v[1])
        return fn

    def h2(kind):
        def fn(s):
            a_, b_ = m(s, kind, conv="ydown"), m(s, kind, conv="yup")
            return None if None in (a_, b_) else a_ - b_
        return fn

    def h3(kind):
        def fn(s):
            v = [m(s, kind, f, None, l) for f in ("predicates", "natural_language") for l in ("bare", "labelled")]
            return None if None in v else (v[0] - v[1]) - (v[2] - v[3])
        return fn

    res = {
        "status": "SUPPLEMENTARY (pre-specified); qualifies H1-H3; primary tests are analysis/mechanism.py",
        "n_states": len(states), "n_vertical": len(vert), "n_horizontal": len(horiz),
        "S1_parsed_only": {"H1": test(vert, h1("wa_p")), "H2": test(vert, h2("ws_p")), "H3": test(vert, h3("wa_p")),
                           "H1_control_horizontal": test(horiz, h1("wa_p"))},
        "S2_parse_failure_bare_minus_labelled_predicates_vertical": {
            k: test(vert, (lambda kind: lambda s: m(s, kind, "predicates", None, "bare") - m(s, kind, "predicates", None, "labelled"))(k))
            for k in ("pf", "trunc", "fmt")},
        "S3_H1_at_1024_counterfactual": test(vert, h1("wa", cut=1024)),
        "S4_output_tokens_bare_minus_labelled_predicates_vertical": test(
            vert, lambda s: m(s, "out", "predicates", None, "bare") - m(s, "out", "predicates", None, "labelled")),
        "S4_tokens_by_cell": {f"{f}|{c}|{l}": {"input": mean(pm(g).get("input_tokens", 0) for k, xs in by.items() if k[1:] == (f, c, l) for g in xs),
                                               "output": mean(pm(g).get("new_tokens", 0) for k, xs in by.items() if k[1:] == (f, c, l) for g in xs)}
                              for f in ("natural_language", "predicates") for c in ("yup", "ydown") for l in ("bare", "labelled")},
        "S5_by_optimal_direction": {d: {f"{f}|{c}|{l}": {"wa": mean(m(s, "wa", f, c, l) for s in states if opt[s] == d),
                                                        "ws": mean(m(s, "ws", f, c, l) for s in states if opt[s] == d)}
                                        for f in ("natural_language", "predicates") for c in ("yup", "ydown") for l in ("bare", "labelled")}
                                    for d in "NSEW" if any(opt[s] == d for s in states)},
    }
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: v for k, v in res.items() if not k.startswith(("S4_tokens", "S5"))}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
