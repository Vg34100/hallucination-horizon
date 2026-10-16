"""Workflow evaluation v1 analysis (docs/workflow_v1/EVAL_v1_SPEC.md §5). FROZEN before any evaluation output.

PRIMARY  H-W1: exact-action matched-state excess over the 4 primary wf3 formats (NL, JSON, KV, predicates).
         wf_analysis/v1 estimator (= POC v2): state-stratified permutation test (1000), percentile state bootstrap
         CI (2000). Supported iff one-sided p < 0.05 AND CI lower bound > 0.
SECONDARY H-W2: decision-quality excess (optimal / suboptimal / dead_end / illegal / parse_failure), same test.
NEGATIVE CONTROL NC1: excess within the placebo pair {json, json_keyorder} (exact and quality); expected ~0.
          NC2: per-state [mean over the 6 primary-format pairs of the pair excess] - [placebo-pair excess];
          bootstrap CI and one-sided sign-flip p (10,000). Interpreted as "format changes move the policy more than
          a semantically null surface change".
DESCRIPTIVE: rates by serializer with state-bootstrap CIs (optimal, suboptimal, dead_end, illegal, parse_failure,
          truncation); well-formed-only exact excess; excess and optimal rate by d0 stratum ({3,4} vs {5,6,7}) and by
          dead-end presence; exact baselines (uniform-legal, uniform-catalogue, first-legal-in-catalogue-order);
          output tokens by serializer.

    PYTHONPATH=src python reports/workflow_eval_v1/analysis.py --run <dir> --bank <bank> --out <json>
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

from state_interface.workflow.env import WorkflowState, all_actions, ground_truth
from state_interface.workflow.metrics import excess_analysis, state_excess

PRIMARY = ("json", "key_value", "natural_language", "predicates")
PLACEBO = ("json", "json_keyorder")
CATS = ("optimal", "suboptimal", "dead_end", "illegal", "parse_failure")
PF = "<parse_failure>"


def _boot(vals, rng, b=2000):
    n = len(vals)
    reps = sorted(mean(rng.choice(vals) for _ in range(n)) for _ in range(b))
    return [reps[int(0.025 * (b - 1))], reps[int(0.975 * (b - 1))]]


def _signflip(vals, rng, n=10000):
    est = mean(vals)
    ge = sum(mean(v * rng.choice((-1, 1)) for v in vals) >= est - 1e-12 for _ in range(n))
    return (ge + 1) / (n + 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--permutations", type=int, default=1000)
    a = ap.parse_args()
    run = Path(a.run)
    k = json.loads((run / "config.json").read_text())["config"]["samples_per_cell"]
    cells = defaultdict(lambda: defaultdict(dict))
    for line in (run / "samples.jsonl").read_text().splitlines():
        r = json.loads(line)
        s0, ser, sid = r["pool_key"]
        if s0 == sid and r["index"] < k:
            cells[s0][ser][r["index"]] = r
    bank = {json.loads(l)["state_id"]: json.loads(l) for l in Path(a.bank).read_text().splitlines() if l.strip()}
    states = sorted(cells)
    sers = sorted({ser for d in cells.values() for ser in d})
    act = lambda s, ser: [cells[s][ser][i]["parsed_action"] or PF for i in range(k)]  # noqa: E731
    cat = lambda s, ser: [cells[s][ser][i]["category"] for i in range(k)]  # noqa: E731
    rng = random.Random(20261025)
    out = {"status": "workflow evaluation v1 analysis (frozen before data)", "run": str(run), "n_states": len(states),
           "serializers": sers, "samples_per_cell": k}
    prim = [f for f in PRIMARY if f in sers]
    out["H_W1_PRIMARY_exact_excess"] = excess_analysis({s: {f: act(s, f) for f in prim} for s in states}, 20261025, a.permutations)
    out["H_W2_quality_excess"] = excess_analysis({s: {f: cat(s, f) for f in prim} for s in states}, 20261026, a.permutations)
    r1 = out["H_W1_PRIMARY_exact_excess"]
    out["H_W1_supported"] = r1["p_one_sided"] < 0.05 and r1["excess_ci95"][0] > 0
    if all(f in sers for f in PLACEBO):
        out["NC1_placebo_pair_exact_excess"] = excess_analysis({s: {f: act(s, f) for f in PLACEBO} for s in states}, 20261027, a.permutations)
        out["NC1_placebo_pair_quality_excess"] = excess_analysis({s: {f: cat(s, f) for f in PLACEBO} for s in states}, 20261028, a.permutations)
        diffs = []
        for s in states:
            pair_ex = [state_excess({f: act(s, f), g: act(s, g)})[2] for f, g in itertools.combinations(prim, 2)]
            diffs.append(mean(pair_ex) - state_excess({f: act(s, f) for f in PLACEBO})[2])
        out["NC2_format_pairs_minus_placebo_pair"] = {"estimate": mean(diffs), "ci95": _boot(diffs, rng),
                                                      "p_one_sided": _signflip(diffs, rng), "n_states": len(diffs)}
    # descriptive rates with CIs
    rates = {}
    for f in sers:
        row = {}
        for c in CATS:
            v = [mean(x == c for x in cat(s, f)) for s in states]
            row[c] = {"rate": mean(v), "ci95": _boot(v, rng)}
        tv = [mean((cells[s][f][i]["meta"] or {}).get("stop_reason") == "length" for i in range(k)) for s in states]
        row["truncation"] = mean(tv)
        row["output_tokens_mean"] = mean((cells[s][f][i]["meta"] or {}).get("new_tokens", 0) for s in states for i in range(k))
        rates[f] = row
    out["rates_by_serializer"] = rates
    wf = {}
    for s in states:
        c = {f: [x for x in act(s, f) if x != PF] for f in prim}
        if all(len(v) >= 2 for v in c.values()):
            wf[s] = c
    out["well_formed_only_exact_excess"] = excess_analysis(wf, 20261029, a.permutations) if wf else None
    d0 = {s: bank[s]["ground_truth"]["shortest_distance"] for s in states}
    strata = {"d0_3_4": [s for s in states if d0[s] <= 4], "d0_5_7": [s for s in states if d0[s] >= 5],
              "has_dead_end_action": [s for s in states if bank[s]["metadata"]["has_dead_end_action"]],
              "no_dead_end_action": [s for s in states if not bank[s]["metadata"]["has_dead_end_action"]]}
    out["strata"] = {}
    for name, ss in strata.items():
        if len(ss) < 5:
            out["strata"][name] = {"n_states": len(ss)}
            continue
        ex = [state_excess({f: act(s, f) for f in prim})[2] for s in ss]
        out["strata"][name] = {"n_states": len(ss), "exact_excess": mean(ex), "ci95": _boot(ex, rng),
                               "optimal_rate": mean(mean(x == "optimal" for x in cat(s, f)) for s in ss for f in prim)}
    base = {"uniform_legal": [], "uniform_catalogue": [], "first_legal_in_catalogue_order": []}
    for s in states:
        st = WorkflowState.from_dict(bank[s]["state"])
        gt = ground_truth(st)
        base["uniform_legal"].append(len(gt.optimal_actions) / len(gt.legal_actions))
        base["uniform_catalogue"].append(len(gt.optimal_actions) / len(all_actions(st)))
        first = next(x for x in all_actions(st) if x in gt.legal_actions)
        base["first_legal_in_catalogue_order"].append(float(first in gt.optimal_actions))
    out["baselines_optimal_rate"] = {k2: mean(v) for k2, v in base.items()}
    out["baselines_note"] = "Exact. A format-independent policy has zero excess by construction; the optimal policy has optimal rate 1."
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({x: y for x, y in out.items() if x not in ("rates_by_serializer", "strata")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
