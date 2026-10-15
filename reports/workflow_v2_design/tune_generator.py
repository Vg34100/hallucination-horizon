"""Generator tuning for workflow wf2 calibration banks (CPU only; no model; docs/workflow_v1/DESIGN_v2_AMENDMENT.md).

Every candidate setting is evaluated against the pre-specified design criteria F1-F5 on a DESIGN-ONLY bank
(seed 7001, 24 states). The calibration bank itself is then generated with a fresh seed from the first setting
(in the fixed list order below) that passes. Every setting tried is logged.

    PYTHONPATH=src python reports/workflow_v2_design/tune_generator.py --out reports/workflow_v2_design/tuning_log.json
"""

import argparse
import json
import time
from dataclasses import replace

from state_interface.workflow.env import GeneratorConfig, generate_bank
from state_interface.workflow.feasibility import bank_feasibility

BASE = GeneratorConfig(name="design", base_seed=7001, n_states=24, min_distance=3, max_distance=7, dead_end_fraction=0.5)
# Fixed list, written before running. Order = preference: smallest change from wf1 first.
CANDIDATES = [
    ("A_wf1_min_legal3", dict(min_legal=3)),
    ("B_tasks6-8_legal3_opt0.5", dict(n_tasks=(6, 8), min_legal=3, max_optimal_fraction=0.5)),
    ("C_tasks7-9_legal3_opt0.34", dict(n_tasks=(7, 9), min_legal=3, max_optimal_fraction=0.34)),
    ("D_tasks7-9_legal3_opt0.34_goals2", dict(n_tasks=(7, 9), min_legal=3, max_optimal_fraction=0.34, goal_choices=(1, 2, 2))),
    ("E_tasks7-9_legal3_opt0.34_scarce", dict(n_tasks=(7, 9), min_legal=3, max_optimal_fraction=0.34, credits=(2, 5), revoke_prob=0.35)),
    ("F_tasks7-9_legal4_opt0.5", dict(n_tasks=(7, 9), min_legal=4, max_optimal_fraction=0.5)),
    # Round 2 (added after round 1 showed F2 binding in every setting; same thresholds). Levers: more distractor
    # tasks (single goal), scarcer credits, more revocations, more dead-end start states.
    ("G_tasks8-10_goal1_opt0.34", dict(n_tasks=(8, 10), min_legal=3, max_optimal_fraction=0.34, goal_choices=(1,))),
    ("H_G+scarce_revoke0.4", dict(n_tasks=(8, 10), min_legal=3, max_optimal_fraction=0.34, goal_choices=(1,),
                                  credits=(1, 4), revoke_prob=0.4)),
    ("I_H+dead0.75", dict(n_tasks=(8, 10), min_legal=3, max_optimal_fraction=0.34, goal_choices=(1,),
                          credits=(1, 4), revoke_prob=0.4, dead_end_fraction=0.75)),
    ("J_tasks7-9_scarce_revoke0.4_dead0.75", dict(n_tasks=(7, 9), min_legal=3, max_optimal_fraction=0.34,
                                                  credits=(1, 4), revoke_prob=0.4, dead_end_fraction=0.75)),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    log = []
    for name, kw in CANDIDATES:
        t0 = time.time()
        cfg = replace(BASE, **kw)
        try:
            recs, stats = generate_bank(cfg)
        except RuntimeError as e:
            log.append({"name": name, "settings": kw, "error": str(e)})
            print(name, "GENERATION FAILED", e)
            continue
        f = bank_feasibility(recs, "wf2")
        row = {"name": name, "settings": kw, "all_pass": f["all_pass"], "seconds": round(time.time() - t0, 1),
               "criteria": f["criteria"], "descriptive": f["descriptive"], "rejections": stats["rejections"]}
        log.append(row)
        c = f["criteria"]
        print(f"{name}: pass={f['all_pass']} F1={c['F1']['value']:.3f} F2={c['F2']['value']:.3f} "
              f"F3={c['F3']['pass']} (dead {c['F3']['dead_end_share']:.2f}, d0 {c['F3']['distinct_d0']}) "
              f"F4={c['F4']['pass']} F5={c['F5']['max_prompt_chars']} tied={f['descriptive']['tied_optimal_share']:.2f} "
              f"[{row['seconds']} s]", flush=True)
    with open(a.out, "w") as fh:
        json.dump({"design_seed": BASE.base_seed, "candidates": log}, fh, indent=2, default=list)


if __name__ == "__main__":
    main()
