"""Final competence gate evaluation (CALIBRATION ONLY; not paper-evaluation data).

Thresholds come from the saved gate file (``configs/final_competence/gate_v1.json``).
That file was written before the calibration bank and any model outputs
existed. Its SHA-256 is checked against the recorded ``.sha256`` file.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from state_interface.analysis.run_analysis import _fmt, _fmt_est


def _gate(gate_path: Path) -> tuple[dict[str, Any], str, bool]:
    raw = gate_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    recorded = gate_path.with_suffix(".sha256")
    matches = recorded.exists() and recorded.read_text().split()[0] == sha
    return json.loads(raw), sha, matches


def evaluate_final_gate(run_dir: str | Path, gate_path: str | Path) -> tuple[str, dict[str, Any]]:
    run_dir, gate_path = Path(run_dir), Path(gate_path)
    gate, sha, sha_ok = _gate(gate_path)
    crit = gate["criteria"]
    summary = json.loads((run_dir / "analysis" / "summary.json").read_text())
    model_id, m = next(iter(summary["models"].items()))
    rates = m["rates"]["overall"]
    sb = m["state_blind_baselines"]
    cc = sb["calibration_competence"]
    opt, inv, pf = (rates[k]["estimate"] for k in ("optimal_action_rate", "invalid_action_rate", "parse_failure_rate"))
    checks = {
        f"1. parse failure <= {crit['max_parse_failure_rate']}": pf <= crit["max_parse_failure_rate"],
        f"2. optimal-action rate >= {crit['min_optimal_action_rate']}": opt >= crit["min_optimal_action_rate"],
        f"3. invalid-action rate <= {crit['max_invalid_action_rate']}": inv <= crit["max_invalid_action_rate"],
        "4. CI low(model - best constant) > 0": (cc["model_minus_best_constant"]["ci_low"] or -1)
        > crit["model_minus_best_constant_ci_low_gt"],
        "5. CI low(model - marginal-matched) > 0": (cc["model_minus_marginal_matched"]["ci_low"] or -1)
        > crit["model_minus_marginal_matched_ci_low_gt"],
        "6. CI low(tracking index T) > 0": (cc["tracking_index"]["ci_low"] or -1) > crit["tracking_index_ci_low_gt"],
    }
    passed = all(checks.values())
    result = {"gate_id": gate["gate_id"], "gate_sha256": sha, "gate_sha256_matches_recorded": sha_ok,
              "run_id": summary["run_id"], "model_id": model_id, "checks": checks, "passed": passed,
              "optimal": opt, "invalid": inv, "parse_failure": pf}

    L = [f"# Final competence gate: `{summary['run_id']}` (CALIBRATION ONLY - not paper-evaluation data)", "",
         f"Gate `{gate['gate_id']}` (sha256 `{sha[:16]}…`, matches recorded hash: **{sha_ok}**; defined "
         f"{gate['defined_at_utc']}).", "", "| criterion | value | pass |", "|---|---|---|"]
    vals = [_fmt_est(rates["parse_failure_rate"]), _fmt_est(rates["optimal_action_rate"]),
            _fmt_est(rates["invalid_action_rate"]),
            f"{cc['best_constant_action']}: {_fmt_est(cc['model_minus_best_constant'])}",
            _fmt_est(cc["model_minus_marginal_matched"]), _fmt_est(cc["tracking_index"])]
    for (name, ok), v in zip(checks.items(), vals):
        L.append(f"| {name} | {v} | {'PASS' if ok else '**FAIL**'} |")
    L += ["", f"## Gate result: **{'PASSED' if passed else 'FAILED'}**", "",
          "## Baselines", "", "| policy | optimal | invalid | model − policy (optimal) |", "|---|---|---|---|"]
    for name, b in sb["baselines"].items():
        tag = " (reference only, not gated)" if name == "uniform_valid" else ""
        L.append(f"| {name}{tag} | {_fmt_est(b['optimal_rate'])} | {_fmt_est(b['invalid_rate'])} | "
                 f"{_fmt_est(b['model_minus_baseline_optimal'])} |")
    L += ["", "## Choice conditional on action status", "",
          "| action | P(choose \\| optimal) | P(choose \\| valid-suboptimal) | P(choose \\| invalid) |", "|---|---|---|---|"]
    for a, c in sb["action_conditional_choice"].items():
        L.append(f"| {a} | " + " | ".join(f"{_fmt(c[k]['p_choose'])} (n={c[k]['n_states']})"
                                          for k in ("when_optimal", "when_valid_suboptimal", "when_invalid")) + " |")
    L += ["", f"- action distribution: {json.dumps(m['action_distribution']['overall'])}",
          f"- tracking index T: {_fmt_est(cc['tracking_index'])}", "",
          "## By (unique) optimal direction", "", "| optimal | states | optimal rate | invalid | choices |", "|---|---|---|---|---|"]
    for a, b in m.get("by_optimal_action", {}).items():
        L.append(f"| {a} | {b['n_states']} | {_fmt_est(b['optimal_rate'])} | {_fmt_est(b['invalid_rate'])} | "
                 f"{json.dumps(b['action_distribution'])} |")
    L += ["", "## Subsets", "", "| subset | states | optimal | invalid | parse failure |", "|---|---|---|---|---|"]
    for g in ("unique_optimal", "tied_optimal", "direct", "detour"):
        sg = m["subgroups"].get(g)
        if sg:
            r = sg["rates"]["overall"]
            L.append(f"| {g} | {sg['n_states']} | {_fmt_est(r['optimal_action_rate'])} | "
                     f"{_fmt_est(r['invalid_action_rate'])} | {_fmt_est(r['parse_failure_rate'])} |")
    return "\n".join(L) + "\n", result
