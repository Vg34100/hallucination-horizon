"""Calibration report: competence diagnosis across elicitation conditions.

CALIBRATION ONLY: these runs are not paper-evaluation data.

The conditions are nested, each changing one thing:

    CURRENT        natural_language@v1 + minimal_action_only/v1 (direct answer)
    REASONING      natural_language@v1 + brief_reasoning_final/v1      (+ reasoning)
    ASCII          ascii_grid@v1       + brief_reasoning_final/v1      (+ map representation)
    EXPLICIT_VALID natural_language@v1 + brief_reasoning_final_valid_actions/v1 (+ legal-move list)

Effects (paired over the identical calibration states, state-clustered bootstrap):

    A (elicitation)          = REASONING - CURRENT
    B (representation)       = ASCII - REASONING
    C (legal-action extract) = EXPLICIT_VALID - REASONING

Decision rule (pre-specified before any calibration generation):
  * If no condition is calibration-competent -> D (model incapable under these conditions).
  * Otherwise the main explanation is the competent condition whose effect
    (optimal-rate gain over its reference) is largest: REASONING -> A,
    ASCII -> B, EXPLICIT_VALID -> C. Other effects are reported as secondary.
  * CURRENT itself passing (no intervention needed) is reported as
    "baseline competent" and the decision falls back to the largest effect.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from state_interface.analysis.metrics import bootstrap_ci, mean_stat
from state_interface.analysis.run_analysis import _fmt, _fmt_est
from state_interface.results import dedupe_ok_records, read_jsonl

CONDITIONS = ("CURRENT", "REASONING", "ASCII", "EXPLICIT_VALID")
EFFECTS = {"A": ("REASONING", "CURRENT", "direct-answer elicitation"),
           "B": ("ASCII", "REASONING", "coordinate/state representation"),
           "C": ("EXPLICIT_VALID", "REASONING", "legal-action extraction")}


def _per_state_optimal(run_dir: Path) -> dict[str, float]:
    recs, _ = dedupe_ok_records(list(read_jsonl(run_dir / "generations.jsonl")))
    by: dict[str, list[bool]] = {}
    for r in recs:
        by.setdefault(r["state_id"], []).append(bool(r["optimal_action"]))
    return {s: sum(v) / len(v) for s, v in by.items()}


def calibration_report(runs: dict[str, str | Path], n_boot: int = 2000, seed: int = 20261006) -> tuple[str, dict]:
    runs = {k: Path(v) for k, v in runs.items()}
    summaries = {k: json.loads((d / "analysis" / "summary.json").read_text()) for k, d in runs.items()}
    models = {k: next(iter(s["models"].values())) for k, s in summaries.items()}
    per_state = {k: _per_state_optimal(d) for k, d in runs.items()}
    state_sets = {k: frozenset(v) for k, v in per_state.items()}
    same_states = len(set(state_sets.values())) == 1
    rng = random.Random(seed)

    effects: dict[str, Any] = {}
    for label, (treat, ref, name) in EFFECTS.items():
        if treat not in per_state or ref not in per_state:
            continue
        common = sorted(set(per_state[treat]) & set(per_state[ref]))
        diffs = [per_state[treat][s] - per_state[ref][s] for s in common]
        lo, hi = bootstrap_ci(diffs, mean_stat, n_boot, 0.95, rng)
        effects[label] = {"explanation": name, "treatment": treat, "reference": ref,
                          "optimal_rate_gain": {"estimate": mean_stat(diffs), "ci_low": lo, "ci_high": hi,
                                                "n_states": len(common)}}
    competent = {k: m["state_blind_baselines"]["calibration_competence"]["calibration_competent"]
                 for k, m in models.items()}
    eligible = [lab for lab, e in effects.items() if competent.get(e["treatment"])]
    if not eligible:
        decision = "D"
    else:
        decision = max(eligible, key=lambda lab: effects[lab]["optimal_rate_gain"]["estimate"])
    result = {"decision": decision, "competent": competent, "effects": effects, "identical_states": same_states}

    lines = ["# Calibration report (NOT paper-evaluation data)", "",
             f"Identical calibration states across conditions: **{same_states}**", ""]
    for k, d in runs.items():
        m, ident = models[k], json.loads((d / "config.json").read_text())["identity"]
        lines.append(f"- **{k}**: run `{summaries[k]['run_id']}`; serializer "
                     f"{[s['id'] + '@' + s['version'] for s in ident['serializers']]}; template "
                     f"`{ident['prompt_template']}`; parser `{ident['parser']}`; max_tokens "
                     f"{ident['models'][0]['generation']['max_tokens']}; {m['n_states']} states x "
                     f"{ident['samples_per_cell']} samples")
    lines += ["", "| condition | optimal | invalid | parse failure | best const (diff) | marginal-matched diff | "
              "uniform-valid ref (diff) | tracking T | competent |", "|---|---|---|---|---|---|---|---|---|"]
    for k, m in models.items():
        sb = m["state_blind_baselines"]
        cc = sb["calibration_competence"]
        r = m["rates"]["overall"]
        lines.append(
            f"| {k} | {_fmt_est(r['optimal_action_rate'])} | {_fmt_est(r['invalid_action_rate'])} | "
            f"{_fmt_est(r['parse_failure_rate'])} | {cc['best_constant_action']}: {_fmt_est(cc['model_minus_best_constant'])} | "
            f"{_fmt_est(cc['model_minus_marginal_matched'])} | "
            f"{_fmt(sb['baselines']['uniform_valid']['optimal_rate']['estimate'])} "
            f"({_fmt_est(sb['baselines']['uniform_valid']['model_minus_baseline_optimal'])}) | "
            f"{_fmt_est(cc['tracking_index'])} | **{cc['calibration_competent']}** |")
    lines += ["", "| condition | action distribution | P(choose a \\| a optimal / valid-suboptimal / invalid) |",
              "|---|---|---|"]
    for k, m in models.items():
        cond = m["state_blind_baselines"]["action_conditional_choice"]
        lines.append(f"| {k} | {json.dumps(m['action_distribution']['overall'])} | " + "; ".join(
            f"{a}: " + "/".join(_fmt(cond[a][c]['p_choose'], 2) for c in ("when_optimal", "when_valid_suboptimal",
                                                                          "when_invalid")) for a in cond) + " |")
    lines += ["", "## Paired effects (optimal-rate gain, state-clustered 95% CI)", ""]
    for lab, e in effects.items():
        lines.append(f"- **{lab}** ({e['explanation']}): {e['treatment']} − {e['reference']} = "
                     f"{_fmt_est(e['optimal_rate_gain'])}; treatment competent: {competent.get(e['treatment'])}")
    lines += ["", f"## Pre-specified decision: **{decision}**", "", __doc__.split("Decision rule")[1].strip(), ""]
    return "\n".join(lines) + "\n", result
