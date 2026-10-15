"""Feasibility checks for workflow banks and pilots (``wf_feasibility/v1``).

Criteria are pre-specified in docs/workflow_v1/DESIGN_v2_AMENDMENT.md:

* design level (F1-F5): exact random-policy baselines, structure, integrity and prompt size, evaluated on a
  calibration bank with no model involved;
* pilot level (P1-P4): parse failures, competence above the uniform-legal baseline, no ceiling and
  truncation, evaluated on a real-model pilot run.

Every baseline is exact: computed by enumeration and dynamic programming, never by simulation.
"""

from __future__ import annotations

import functools
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from state_interface.workflow.env import WorkflowState, all_actions, apply, ground_truth, legal_actions
from state_interface.workflow.render import INTERFACES, PROMPT_PREFIX

FEASIBILITY_VERSION = "wf_feasibility/v1"
DESIGN_THRESHOLDS = {"F1_max_uniform_legal_optimal": 0.35, "F2_max_random_legal_success": 0.40,
                     "F3_min_legal": 3, "F3_min_distinct_d0": 3, "F3_min_dead_end_share": 0.40,
                     "F5_max_prompt_chars": 4000}
PILOT_THRESHOLDS = {"P1_max_parse_failure_per_format": 0.10, "P3_max_pooled_optimal": 0.95, "P4_max_truncation": 0.05}


# ------------------------------------------------------------------------------- baselines --
def uniform_legal_optimal(s: WorkflowState) -> float:
    gt = ground_truth(s)
    return len(gt.optimal_actions) / len(gt.legal_actions)


def uniform_catalogue_optimal(s: WorkflowState) -> float:
    return len(ground_truth(s).optimal_actions) / len(all_actions(s))


def random_policy_success(s: WorkflowState, cap: int, catalogue: bool = False) -> float:
    """Exact probability that a memoryless uniform-random policy reaches the goal within ``cap`` steps.

    ``catalogue=False``: uniform over the legal actions; a state with none is stuck.
    ``catalogue=True``: uniform over the full action catalogue; an illegal choice consumes a step, as in the
    episode rules.
    """
    acts = all_actions(s)

    @functools.lru_cache(maxsize=None)
    def p(key: tuple, k: int) -> float:
        st = WorkflowState(s.tasks, s.perm_costs, s.goal, key[0], key[1], key[2])
        if st.is_goal():
            return 1.0
        if k == 0:
            return 0.0
        legal = legal_actions(st)
        if catalogue:
            return mean(p(apply(st, a).dynamic_key(), k - 1) if a in legal else p(key, k - 1) for a in acts)
        if not legal:
            return 0.0
        return mean(p(apply(st, a).dynamic_key(), k - 1) for a in legal)

    return p(s.dynamic_key(), cap)


def independent_ground_truth(s: WorkflowState) -> tuple[int | None, list[str], list[str]]:
    """Shortest distance, optimal and dead-end sets by memoised forward search. This is independent of the BFS in
    ``env.distances``: the state space is acyclic, because ``done`` only grows and credits only fall."""

    @functools.lru_cache(maxsize=None)
    def d(key: tuple) -> int | None:
        st = WorkflowState(s.tasks, s.perm_costs, s.goal, key[0], key[1], key[2])
        if st.is_goal():
            return 0
        best = None
        for a in legal_actions(st):
            x = d(apply(st, a).dynamic_key())
            if x is not None and (best is None or x + 1 < best):
                best = x + 1
        return best

    D = d(s.dynamic_key())
    succ = {a: d(apply(s, a).dynamic_key()) for a in legal_actions(s)}
    return D, sorted(a for a, v in succ.items() if D is not None and v == D - 1), sorted(a for a, v in succ.items() if v is None)


# ---------------------------------------------------------------------------- design level --
def bank_feasibility(records: list[dict[str, Any]], interface: str, cap_mult: int = 2, cap_offset: int = 4) -> dict[str, Any]:
    itf = INTERFACES[interface]
    sers = list(itf["serializers"])
    per = []
    gt_ok = cert_ok = wrapper_ok = verbatim_ok = True
    max_chars = 0
    for r in records:
        s = WorkflowState.from_dict(r["state"])
        gt = r["ground_truth"]
        D, opt, dead = independent_ground_truth(s)
        if (D, opt, dead) != (gt["shortest_distance"], sorted(gt["optimal_actions"]), sorted(gt["dead_end_actions"])):
            gt_ok = False
        texts = {}
        for k in sers:
            try:
                texts[k] = itf["certify"](s, k)
            except AssertionError:
                cert_ok = False
                continue
            if not all(a in texts[k] for a in legal_actions(s)):
                verbatim_ok = False
        prompts = {k: itf["prompt"](s, k) for k in texts}
        if len({p.replace(texts[k], "<STATE>") for k, p in prompts.items()}) != 1 or not all(p.startswith(PROMPT_PREFIX) for p in prompts.values()):
            wrapper_ok = False
        max_chars = max([max_chars] + [len(p) for p in prompts.values()])
        cap = cap_mult * gt["shortest_distance"] + cap_offset
        per.append({"state_id": r["state_id"], "d0": gt["shortest_distance"], "n_legal": len(gt["legal_actions"]),
                    "n_optimal": len(gt["optimal_actions"]), "has_dead_end": bool(gt["dead_end_actions"]),
                    "uniform_legal_optimal": uniform_legal_optimal(s),
                    "uniform_catalogue_optimal": uniform_catalogue_optimal(s),
                    "random_legal_success": random_policy_success(s, cap),
                    "random_catalogue_success": random_policy_success(s, cap, catalogue=True)})
    T = DESIGN_THRESHOLDS
    f1 = mean(x["uniform_legal_optimal"] for x in per)
    f2 = mean(x["random_legal_success"] for x in per)
    min_legal = min(x["n_legal"] for x in per)
    distinct_d0 = len({x["d0"] for x in per})
    dead_share = mean(x["has_dead_end"] for x in per)
    crit = {
        "F1": {"value": f1, "threshold": T["F1_max_uniform_legal_optimal"], "pass": f1 <= T["F1_max_uniform_legal_optimal"]},
        "F2": {"value": f2, "threshold": T["F2_max_random_legal_success"], "pass": f2 <= T["F2_max_random_legal_success"]},
        "F3": {"min_legal": min_legal, "distinct_d0": distinct_d0, "dead_end_share": dead_share,
               "pass": min_legal >= T["F3_min_legal"] and distinct_d0 >= T["F3_min_distinct_d0"] and dead_share >= T["F3_min_dead_end_share"]},
        "F4": {"ground_truth_matches_independent_solver": gt_ok, "all_renderings_certify": cert_ok,
               "wrapper_byte_identical": wrapper_ok, "legal_labels_verbatim_in_every_format": verbatim_ok,
               "pass": gt_ok and cert_ok and wrapper_ok and verbatim_ok},
        "F5": {"max_prompt_chars": max_chars, "threshold": T["F5_max_prompt_chars"], "pass": max_chars <= T["F5_max_prompt_chars"]},
    }
    return {"version": FEASIBILITY_VERSION, "interface": interface, "n_states": len(per),
            "all_pass": all(c["pass"] for c in crit.values()), "criteria": crit,
            "descriptive": {"uniform_catalogue_optimal": mean(x["uniform_catalogue_optimal"] for x in per),
                            "random_catalogue_success": mean(x["random_catalogue_success"] for x in per),
                            "mean_legal": mean(x["n_legal"] for x in per),
                            "d0_counts": {str(d): sum(x["d0"] == d for x in per) for d in sorted({x["d0"] for x in per})},
                            "tied_optimal_share": mean(x["n_optimal"] > 1 for x in per)},
            "per_state": per}


# ----------------------------------------------------------------------------- pilot level --
def pilot_feasibility(run_dir: str | Path, bank_path: str | Path, seed: int = 0, n_boot: int = 2000) -> dict[str, Any]:
    """P1-P4 on the single-step samples (the first ``samples_per_cell`` pool samples at each start state)."""
    run_dir = Path(run_dir)
    k = json.loads((run_dir / "config.json").read_text())["config"]["samples_per_cell"]
    bank = {json.loads(l)["state_id"]: json.loads(l) for l in Path(bank_path).read_text().splitlines() if l.strip()}
    cells: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    all_samples = []
    for line in (run_dir / "samples.jsonl").read_text().splitlines():
        r = json.loads(line)
        all_samples.append(r)
        s0, ser, sid = r["pool_key"]
        if s0 == sid and r["index"] < k:
            cells[s0][ser].append(r)
    sers = sorted({ser for d in cells.values() for ser in d})
    pf = {ser: mean(mean(x["category"] == "parse_failure" for x in cells[s][ser]) for s in cells) for ser in sers}
    opt_state = {s: mean(x["category"] == "optimal" for ser in sers for x in cells[s][ser]) for s in cells}
    base_state = {s: uniform_legal_optimal(WorkflowState.from_dict(bank[s]["state"])) for s in cells}
    diffs = [opt_state[s] - base_state[s] for s in cells]
    rng = random.Random(seed)
    reps = sorted(mean(rng.choice(diffs) for _ in diffs) for _ in range(n_boot))
    trunc = mean((x.get("meta") or {}).get("stop_reason") == "length" for x in all_samples)
    pooled = mean(opt_state.values())
    T = PILOT_THRESHOLDS
    crit = {
        "P1": {"parse_failure_by_format": pf, "pass": all(v <= T["P1_max_parse_failure_per_format"] for v in pf.values())},
        "P2": {"pooled_optimal": pooled, "uniform_legal_baseline": mean(base_state.values()),
               "difference": mean(diffs), "ci95": [reps[int(0.025 * (n_boot - 1))], reps[int(0.975 * (n_boot - 1))]],
               "pass": reps[int(0.025 * (n_boot - 1))] > 0},
        "P3": {"pooled_optimal": pooled, "pass": pooled <= T["P3_max_pooled_optimal"]},
        "P4": {"truncation_rate": trunc, "pass": trunc <= T["P4_max_truncation"]},
    }
    return {"version": FEASIBILITY_VERSION, "n_states": len(cells), "samples_per_cell": k,
            "all_pass": all(c["pass"] for c in crit.values()), "criteria": crit}
