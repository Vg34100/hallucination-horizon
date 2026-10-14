"""DESIGN-ONLY power and compute simulation for the rollout experiment (no model calls, no GPU).

Behaviour model (an assumption, not data about the rollout states):
each position an agent reaches gets a "profile" = one POC v2 state of the
same (tied, detour) class, drawn at random and shared by all four serializers
(this keeps POC v2's cross-serializer correlation and state heterogeneity).
At that position serializer s then emits a quality category with that POC v2
cell's smoothed 5-sample frequencies (optimal / valid-suboptimal / illegal /
parse failure), mapped onto the position's own action sets. Output-token
counts are resampled from the same POC v2 cell, and a refill of 5 samples
costs 0.054 s x the longest of its 5 outputs (fit to the POC v2 batch latencies).

Start states come from a design-only bank (same generator config as the
evaluation bank, different seed), so the evaluation bank is never looked at.

    PYTHONPATH=src python reports/rollout_v1_design/power_sim.py [--reps 300] [--perms 200]
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import statistics
from pathlib import Path

from state_interface.analysis.metrics import QUALITY_CATEGORIES, quality_outcome
from state_interface.config import StateBankConfig
from state_interface.gridworld import successor
from state_interface.optimal_actions import compute_ground_truth
from state_interface.rollouts.engine import Draw, run_episode, step_cap, summarize_episode
from state_interface.rollouts.stats import format_effect_test, success_excess_test
from state_interface.state import ACTIONS
from state_interface.state_bank import describe_state, generate_state_bank

ROOT = Path(__file__).resolve().parents[2]
POC = ROOT / "results/state_interface/poc_v2/si_poc_v2_qwen14b-hf-db1b8c434b"
SERS = ["natural_language", "json", "key_value", "predicates"]
SEC_PER_TOKEN = 0.054
OUT = Path(__file__).with_name("power_sim_results.json")


def load_library():
    states = {json.loads(l)["state_id"]: json.loads(l) for l in open(POC / "states.jsonl")}
    cells = collections.defaultdict(lambda: collections.defaultdict(list))
    for l in open(POC / "generations.jsonl"):
        r = json.loads(l)
        cells[r["state_id"]][r["serializer_id"]].append((quality_outcome(r), r["provider_metadata"]["new_tokens"]))
    lib = collections.defaultdict(list)
    for sid, per in cells.items():
        m = states[sid]["metadata"]
        prof = {}
        for s in SERS:
            c = collections.Counter(q for q, _ in per[s])
            prof[s] = ({k: (c[k] + 0.25) / 6.0 for k in QUALITY_CATEGORIES}, [t for _, t in per[s]])
        lib[(m["has_tied_optimal"], m["difficulty_class"])].append(prof)
    return lib


def design_bank(n: int):
    cfg = StateBankConfig.from_dict({
        "name": "rollout_design_only", "path": "/dev/null", "n_states": n, "base_seed": 777001,
        "grid_sizes": [[4, 4], [5, 4], [4, 5], [5, 5]], "wall_densities": [0.1, 0.15, 0.2],
        "min_distance": 3, "max_distance": 6, "min_branching_factor": 2, "max_branching_factor": 3,
        "detour_fraction": 0.35, "tied_fraction": 0.25, "balance_unique_direction": True})
    return generate_state_bank(cfg)[0]


def simulate(starts, E, lib, rng_seed, mult=2, off=4, null=False, attenuation=0.0):
    """Returns per-state per-serializer episode summaries and the compute cost."""
    rng = random.Random(rng_seed)
    prof_cache, pools, data = {}, collections.Counter(), []
    cost_s, refills, decisions = 0.0, 0, 0
    for st in starts:
        per = {}
        for s in SERS:
            ptr = collections.Counter()
            eps = []
            for e in range(E):
                def draw(state, t):
                    nonlocal cost_s, refills, decisions
                    key = state.state_id()
                    if key not in prof_cache:
                        gt = compute_ground_truth(state)
                        meta = describe_state(state, gt)
                        # attenuated alternative: a share of positions has no format effect at all
                        prof_cache[key] = (rng.choice(lib[(meta["has_tied_optimal"], meta["difficulty_class"])]), gt,
                                           rng.random() < attenuation)
                    prof, gt, flat = prof_cache[key]
                    ser = "natural_language" if (null or flat) else s
                    probs, toks = prof[ser]
                    pk = (st.state_id, s, key)
                    if ptr[pk] % 5 == 0:  # refill of 5
                        refills += 1
                        cost_s += SEC_PER_TOKEN * max(rng.choice(toks) for _ in range(5))
                    ptr[pk] += 1
                    decisions += 1
                    cat = rng.choices(QUALITY_CATEGORIES, [probs[k] for k in QUALITY_CATEGORIES])[0]
                    opt = list(gt.optimal_actions)
                    sub = [a for a in gt.valid_actions if a not in opt]
                    bad = [a for a in ACTIONS if successor(state, a) is None]
                    if cat == "parse_failure":
                        return Draw(None)
                    if cat == "invalid" and bad:
                        return Draw(rng.choice(bad))
                    if cat in ("invalid", "valid_suboptimal") and sub:
                        return Draw(rng.choice(sub))
                    return Draw(rng.choice(opt))
                cap = step_cap(st.ground_truth.shortest_distance, mult, off)
                eps.append(summarize_episode(run_episode(st.state, cap, draw)))
            per[s] = eps
        data.append(per)
    return data, {"refills": refills, "decisions": decisions, "gpu_hours": cost_s / 3600}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--perms", type=int, default=200)
    ap.add_argument("--designs", default="20x2,30x2,40x2,50x2,60x3", help="NxE,...")
    ap.add_argument("--scenarios", default="full,attenuated,null")
    ap.add_argument("--cap", default="2,4", help="multiplier,offset")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    mult, off = (int(x) for x in args.cap.split(","))
    lib = load_library()
    bank = design_bank(300)
    designs = [tuple(int(x) for x in d.split("x")) for d in args.designs.split(",")]
    out = {"assumptions": __doc__, "reps": args.reps, "perms": args.perms, "cap": [mult, off], "designs": {}}
    scen = {"full": (False, 0.0), "attenuated": (False, 0.5), "null": (True, 0.0)}
    for name in args.scenarios.split(","):
        null, att = scen[name]
        for n, E in designs:
            p_fmt, p_exc, succ, cost, ranges = [], [], collections.defaultdict(list), [], []
            for rep in range(args.reps):
                seed = int(hashlib.sha256(f"{n}|{E}|{rep}|{name}".encode()).hexdigest()[:12], 16)
                r = random.Random(seed)
                starts = r.sample(bank, n)
                data, c = simulate(starts, E, lib, seed, mult, off, null=null, attenuation=att)
                cost.append(c)
                outcomes = [{s: [ep["success"] for ep in per[s]] for s in SERS} for per in data]
                p_fmt.append(format_effect_test(outcomes, SERS, args.perms, random.Random(seed + 1))["p_value"])
                p_exc.append(success_excess_test(outcomes, SERS, args.perms, random.Random(seed + 2))["p_value"])
                rates = {s: statistics.mean(statistics.mean(o[s]) for o in outcomes) for s in SERS}
                for s in SERS:
                    succ[s].append(rates[s])
                ranges.append(max(rates.values()) - min(rates.values()))
            key = f"{name} N={n} E={E} cap={mult}d+{off}"
            out["designs"][key] = {
                "power_format_effect_alpha05": sum(p <= 0.05 for p in p_fmt) / len(p_fmt),
                "power_success_excess_alpha05": sum(p <= 0.05 for p in p_exc) / len(p_exc),
                "mean_success_rate": {s: round(statistics.mean(v), 3) for s, v in succ.items()},
                "mean_success_range": round(statistics.mean(ranges), 3),
                "decisions_mean": round(statistics.mean(c["decisions"] for c in cost)),
                "refill_batches_mean": round(statistics.mean(c["refills"] for c in cost)),
                "gpu_hours_mean": round(statistics.mean(c["gpu_hours"] for c in cost), 2),
                "gpu_hours_p90": round(sorted(c["gpu_hours"] for c in cost)[int(0.9 * len(cost))], 2),
            }
            print(key, json.dumps(out["designs"][key]), flush=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
