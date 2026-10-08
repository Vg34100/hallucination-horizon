"""Capability-decomposition report (CALIBRATION ONLY; not paper-evaluation data).

Pre-specified rules, fixed before any capability-diagnostic generation:

Diagnostic 1 (direction understanding; aligned, open straight-line states,
unique optimal action, 10 states per direction):
  * a coordinate convention PASSES iff parse-failure rate <= 0.10, overall
    accuracy (optimal-action rate) >= 0.90, and accuracy for EACH of N, S, E,
    W >= 0.80;
  * the BEST convention is the passing convention with the highest overall
    accuracy, or the highest overall accuracy if none passes;
  * Q1 ("is the N/S failure mainly the coordinate convention?") is YES iff
    under CURRENT_XY min(acc N, acc S) is at least 0.20 below mean(acc E,
    acc W), AND some alternative convention has both N and S accuracy within
    0.10 of its own E/W mean.

Diagnostic 2 (legal-action extraction; CURRENT_XY and the best convention):
  * PASSES iff parse-failure rate <= 0.10 and exact-set accuracy >= 0.80.

Diagnostic 3 (short planning; best convention, reasoning, NO legal-move list)
is run only if the best convention passes Diagnostic 1 AND Diagnostic 2 for
the best convention passes. It PASSES iff the calibration competence
criterion holds AND optimal-action rate >= 0.75 AND invalid-action rate <= 0.10.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

D1_PF, D1_OVERALL, D1_PER_DIR = 0.10, 0.90, 0.80
Q1_GAP, Q1_CLOSE = 0.20, 0.10
D2_PF, D2_EXACT = 0.10, 0.80
D3_OPT, D3_INV = 0.75, 0.10


def _model(run_dir: Path) -> dict[str, Any]:
    s = json.loads((Path(run_dir) / "analysis" / "summary.json").read_text())
    return next(iter(s["models"].values()))


def _f(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def _fe(e: dict[str, Any]) -> str:
    if e["estimate"] is None:
        return "n/a"
    return f"{e['estimate']:.3f}" + ("" if e["ci_low"] is None else f" [{e['ci_low']:.3f}, {e['ci_high']:.3f}]")


def direction_summary(run_dir: Path) -> dict[str, Any]:
    m = _model(run_dir)
    acc = {a: m["by_optimal_action"][a]["optimal_rate"]["estimate"] for a in m["by_optimal_action"]}
    overall = m["rates"]["overall"]["optimal_action_rate"]["estimate"]
    pf = m["rates"]["overall"]["parse_failure_rate"]["estimate"]
    passed = (pf <= D1_PF and overall >= D1_OVERALL and len(acc) == 4 and min(acc.values()) >= D1_PER_DIR)
    ew = (acc.get("E", 0) + acc.get("W", 0)) / 2
    return {"accuracy_by_direction": acc, "overall": overall, "parse_failure_rate": pf, "passes": passed,
            "ew_mean": ew, "ns_min": min(acc.get("N", 0), acc.get("S", 0)), "model": m}


def capability_report(direction: dict[str, str | Path], legal: dict[str, str | Path],
                      planning: str | Path | None = None) -> tuple[str, dict[str, Any]]:
    d1 = {k: direction_summary(Path(v)) for k, v in direction.items()}
    passing = [k for k, v in d1.items() if v["passes"]]
    pool = passing or list(d1)
    best = max(pool, key=lambda k: (d1[k]["overall"], min(d1[k]["accuracy_by_direction"].values())))
    cur = d1.get("CURRENT_XY")
    q1 = None
    closers: list[str] = []
    if cur:
        gap = cur["ew_mean"] - cur["ns_min"]
        closers = [k for k, v in d1.items() if k != "CURRENT_XY"
                   and abs(v["accuracy_by_direction"].get("N", 0) - v["ew_mean"]) <= Q1_CLOSE
                   and abs(v["accuracy_by_direction"].get("S", 0) - v["ew_mean"]) <= Q1_CLOSE]
        q1 = gap >= Q1_GAP and bool(closers)

    d2: dict[str, Any] = {}
    for k, v in legal.items():
        m = _model(Path(v))
        pf, ex = m["parse_failure_rate"]["estimate"], m["exact_set_accuracy"]["estimate"]
        d2[k] = {"model": m, "passes": pf <= D2_PF and ex >= D2_EXACT, "exact": ex, "pf": pf}
    gate = d1[best]["passes"] and d2.get(best, {}).get("passes", False)

    d3 = None
    if planning is not None:
        m = _model(Path(planning))
        cc = m["state_blind_baselines"]["calibration_competence"]
        opt = m["rates"]["overall"]["optimal_action_rate"]["estimate"]
        inv = m["rates"]["overall"]["invalid_action_rate"]["estimate"]
        d3 = {"model": m, "competent": cc["calibration_competent"], "optimal": opt, "invalid": inv,
              "passes": cc["calibration_competent"] and opt >= D3_OPT and inv <= D3_INV, "ran_although_gated": not gate}

    result = {"diagnostic1": {k: {x: v[x] for x in ("accuracy_by_direction", "overall", "parse_failure_rate", "passes")}
                              for k, v in d1.items()},
              "best_convention": best, "q1_convention_is_main_cause": q1, "q1_closing_conventions": closers,
              "diagnostic2": {k: {x: v[x] for x in ("exact", "pf", "passes")} for k, v in d2.items()},
              "diagnostic3_gate_open": gate,
              "diagnostic3": None if d3 is None else {x: d3[x] for x in ("competent", "optimal", "invalid", "passes")}}

    L = ["# Capability decomposition (CALIBRATION ONLY - not paper-evaluation data)", "",
         "## Diagnostic 1: direction understanding", "",
         "| convention | N | S | E | W | overall | invalid | parse fail | passes |", "|---|---|---|---|---|---|---|---|---|"]
    for k, v in d1.items():
        bo, r = v["model"]["by_optimal_action"], v["model"]["rates"]["overall"]
        L.append(f"| {k} | " + " | ".join(_fe(bo[a]["optimal_rate"]) for a in ("N", "S", "E", "W")) +
                 f" | {_fe(r['optimal_action_rate'])} | {_fe(r['invalid_action_rate'])} | {_fe(r['parse_failure_rate'])} | "
                 f"**{v['passes']}** |")
    L += ["", "Choices by true direction:", ""]
    for k, v in d1.items():
        L.append(f"- {k}: " + "; ".join(f"{a}→{json.dumps(b['action_distribution'])}"
                                        for a, b in v["model"]["by_optimal_action"].items()))
    L += ["", f"- Best convention (pre-specified rule): **{best}**",
          f"- Q1 (N/S failure mainly the coordinate convention?): **{q1}** "
          f"(CURRENT_XY E/W mean {_f(cur['ew_mean']) if cur else 'n/a'} vs min(N,S) {_f(cur['ns_min']) if cur else 'n/a'}; "
          f"conventions closing the gap: {closers or 'none'})", "",
          "## Diagnostic 2: legal-action extraction", "",
          "| convention | exact-set | precision | recall | parse fail | N acc | S acc | E acc | W acc | passes |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in d2.items():
        m = v["model"]
        L.append(f"| {k} | {_fe(m['exact_set_accuracy'])} | {_fe(m['precision_micro'])} | {_fe(m['recall_micro'])} | "
                 f"{_fe(m['parse_failure_rate'])} | " + " | ".join(_fe(m["per_direction"][a]["accuracy"]) for a in
                                                                     ("N", "S", "E", "W")) + f" | **{v['passes']}** |")
    L += ["", f"- Diagnostic 3 gate (best convention passes D1 and D2): **{gate}**", "", "## Diagnostic 3: short planning", ""]
    if d3 is None:
        L.append("Not run.")
    else:
        m, cc = d3["model"], d3["model"]["state_blind_baselines"]["calibration_competence"]
        L += [f"- optimal {_fe(m['rates']['overall']['optimal_action_rate'])}; invalid "
              f"{_fe(m['rates']['overall']['invalid_action_rate'])}; parse failure {_fe(m['rates']['overall']['parse_failure_rate'])}",
              f"- − best constant ({cc['best_constant_action']}) {_fe(cc['model_minus_best_constant'])}; − marginal-matched "
              f"{_fe(cc['model_minus_marginal_matched'])}; tracking T {_fe(cc['tracking_index'])}; uniform-valid ref "
              f"{_f(m['state_blind_baselines']['baselines']['uniform_valid']['optimal_rate']['estimate'])}",
              f"- calibration-competent **{d3['competent']}**; passes D3 rule **{d3['passes']}**"]
    L += ["", "## Pre-specified rules", "", __doc__.split("Pre-specified rules, fixed before any capability-diagnostic generation:")[1].strip()]
    return "\n".join(L) + "\n", result
