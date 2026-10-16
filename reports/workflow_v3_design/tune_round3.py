"""Round-3 generator tuning for the workflow EVALUATION bank (CPU only; no model). docs/workflow_v1/DESIGN_v3.md §4
amendment: F2 is judged on >= 3 DESIGN-ONLY banks (seeds 7101, 7102, 7103; 24 states each; never used again); a
setting passes if F1, F3, F4, F5 pass on every bank and the 95% upper bound of the pooled mean F2 (state-level
normal approximation) is <= 0.40. Candidates are a fixed list written before running; the FIRST passing one in
list order is used. Every result is logged. Thresholds are unchanged from wf2.

    PYTHONPATH=src python reports/workflow_v3_design/tune_round3.py --out reports/workflow_v3_design/tuning_round3.json
"""

import argparse
import json
import statistics as st
from dataclasses import replace

from state_interface.workflow.env import GeneratorConfig, generate_bank
from state_interface.workflow.feasibility import bank_feasibility

J = dict(n_tasks=(7, 9), min_legal=3, max_optimal_fraction=0.34, credits=(1, 4), revoke_prob=0.4, dead_end_fraction=0.75)
CANDIDATES = [
    ("J_reference", dict(J)),
    ("K_J+d0_4-8", dict(J, min_distance=4, max_distance=8)),
    ("L_J+dead0.9", dict(J, dead_end_fraction=0.9)),
    ("M_J+d0_4-8+dead0.9", dict(J, min_distance=4, max_distance=8, dead_end_fraction=0.9)),
]
SEEDS = (7101, 7102, 7103)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    log, chosen = [], None
    for name, kw in CANDIDATES:
        banks, f2_states, ok_other = [], [], True
        for seed in SEEDS:
            cfg = replace(GeneratorConfig(name="design3", base_seed=seed, n_states=24), **kw)
            try:
                recs, _ = generate_bank(cfg)
            except RuntimeError as e:
                banks.append({"seed": seed, "error": str(e)})
                ok_other = False
                continue
            f = bank_feasibility(recs, "wf3")
            c = f["criteria"]
            ok_other &= all(c[k]["pass"] for k in ("F1", "F3", "F4", "F5"))
            f2_states += [p["random_legal_success"] for p in f["per_state"]]
            banks.append({"seed": seed, "F1": c["F1"]["value"], "F2": c["F2"]["value"], "F3": c["F3"], "F5": c["F5"]["max_prompt_chars"],
                          "other_pass": all(c[k]["pass"] for k in ("F1", "F3", "F4", "F5")), "d0_counts": f["descriptive"]["d0_counts"]})
        if f2_states:
            m = st.mean(f2_states)
            ub = m + 1.645 * st.stdev(f2_states) / len(f2_states) ** 0.5
        else:
            m = ub = None
        passed = ok_other and ub is not None and ub <= 0.40
        row = {"name": name, "settings": {k: v for k, v in kw.items()}, "banks": banks, "F2_pooled_mean": m,
               "F2_upper_95": ub, "pass": passed}
        log.append(row)
        print(name, "pass" if passed else "fail", m, ub, [b.get("F2") for b in banks], flush=True)
        if passed and chosen is None:
            chosen = name
    with open(a.out, "w") as fh:
        json.dump({"rule": __doc__, "seeds": SEEDS, "chosen": chosen, "log": log}, fh, indent=2, default=list)
    print("CHOSEN", chosen)


if __name__ == "__main__":
    main()
