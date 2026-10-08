"""Side-by-side comparison of analysed runs (reads each run's summary.json).

Comparisons are descriptive. Runs on the same state subset share states, but
no paired cross-model test is computed here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from state_interface.analysis.run_analysis import _fmt, _fmt_est

SUBGROUPS = ("unique_optimal", "tied_optimal", "detour", "direct", "greedy_misleading_EXPLORATORY")


def _load(run_dir: str | Path) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    run_dir = Path(run_dir)
    summary = json.loads((run_dir / "analysis" / "summary.json").read_text(encoding="utf-8"))
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    return [(model_id, m, {"run_id": summary["run_id"], "identity": config["identity"],
                           "analysis_version": summary["analysis_version"], "serializers": summary["serializers"]})
            for model_id, m in summary["models"].items()]


def compare_runs(run_dirs: list[str | Path]) -> str:
    cols = [c for d in run_dirs for c in _load(d)]
    names = [c[0] for c in cols]
    sers = cols[0][2]["serializers"]
    lines = ["# Run comparison", ""]
    for model_id, _, meta in cols:
        ident = meta["identity"]
        lines.append(f"- `{model_id}`: run `{meta['run_id']}` ({meta['analysis_version']}), bank "
                     f"`{ident['state_bank']['jsonl_sha256'][:12]}`, subset {ident.get('state_subset')}, "
                     f"selected-states sha `{str(ident.get('selected_state_ids_sha256'))[:12]}`, "
                     f"template `{ident['prompt_template']}`, samples {ident['samples_per_cell']}, seed {ident['seed']}")
    same_states = len({c[2]["identity"].get("selected_state_ids_sha256") for c in cols}) == 1
    lines += ["", f"Identical state set across runs: **{same_states}**", ""]

    def table(title: str, rows: list[tuple[str, Callable[[dict[str, Any]], str]]]) -> None:
        lines.extend([f"## {title}", "", "| metric | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"])
        for label, fn in rows:
            vals = []
            for _, m, _ in cols:
                try:
                    vals.append(fn(m))
                except (KeyError, TypeError):
                    vals.append("n/a")
            lines.append(f"| {label} | " + " | ".join(vals) + " |")
        lines.append("")

    sb = lambda m: m["state_blind_baselines"]  # noqa: E731
    comp_rows = [
        ("state-dependent competence (gate)", lambda m: f"**{sb(m)['state_dependent_competence']}**"),
        ("beats all state-blind baselines", lambda m: str(sb(m)["beats_all_state_blind_baselines"])),
        ("choice tracks state", lambda m: str(sb(m)["choice_tracks_state"])),
    ]
    for b in ("constant_N", "constant_S", "constant_E", "constant_W", "uniform_valid", "uniform_label",
              "marginal_matched"):
        comp_rows.append((f"model − {b} (optimal)",
                          lambda m, b=b: _fmt_est(sb(m)["baselines"][b]["model_minus_baseline_optimal"])))
    for a in ("N", "S", "E", "W"):
        comp_rows.append((f"P(choose {a} | {a} optimal / valid-subopt / invalid)", lambda m, a=a: " / ".join(
            _fmt(sb(m)["action_conditional_choice"][a][k]["p_choose"])
            for k in ("when_optimal", "when_valid_suboptimal", "when_invalid"))))
    table("Competence (state-blind baselines)", comp_rows)

    rate_rows = [("action distribution (all)", lambda m: json.dumps(m["action_distribution"]["overall"]))]
    rate_rows += [(f"action distribution ({s})", lambda m, s=s: json.dumps(m["action_distribution"]["by_serializer"][s]))
                  for s in sers]
    for key, label in (("optimal_action_rate", "optimal"), ("invalid_action_rate", "invalid"),
                       ("parse_failure_rate", "parse failure")):
        rate_rows.append((f"{label} rate (all)", lambda m, k=key: _fmt_est(m["rates"]["overall"][k])))
        rate_rows += [(f"{label} rate ({s})", lambda m, k=key, s=s: _fmt_est(m["rates"]["by_serializer"][s][k]))
                      for s in sers]
    table("Rates and action distributions", rate_rows)

    def sens_rows(get: Callable[[dict[str, Any]], dict[str, Any]]) -> list[tuple[str, Callable]]:
        rows = []
        for blk, lab in (("exact_action_disagreement", "exact"), ("quality_disagreement", "quality")):
            for part in ("same_serializer", "cross_serializer", "excess"):
                rows.append((f"{lab}: {part}", lambda m, b=blk, p=part: _fmt_est(get(m)[b][p])))
            rows.append((f"{lab}: permutation p", lambda m, b=blk: _fmt(
                get(m)[b]["permutation_test"]["excess_p_value_one_sided"], 4)))
        rows += [
            ("JS mean pairwise", lambda m: _fmt_est(get(m)["jensen_shannon"]["mean_pairwise_js"])),
            ("JS permutation-null mean / p", lambda m: f"{_fmt(get(m)['jensen_shannon']['permutation_null_mean'])}"
                                                       f" / {_fmt(get(m)['jensen_shannon']['p_value_one_sided'], 4)}"),
            ("optimal retention same / cross", lambda m: f"{_fmt_est(get(m)['optimal_action_retention']['same_serializer'])}"
                                                         f" / {_fmt_est(get(m)['optimal_action_retention']['cross_serializer'])}"),
            ("optimal rate", lambda m: _fmt_est(get(m)["rates"]["overall"]["optimal_action_rate"])),
            ("invalid rate", lambda m: _fmt_est(get(m)["rates"]["overall"]["invalid_action_rate"])),
            ("n states", lambda m: str(get(m)["n_states"])),
        ]
        return rows

    table("Representation sensitivity (all states)", sens_rows(lambda m: m))
    for g in SUBGROUPS:
        table(f"Subgroup: {g}", sens_rows(lambda m, g=g: m["subgroups"][g]))

    pair_rows = []
    for i, a in enumerate(sers):
        for b in sers[i:]:
            pair_rows.append((f"exact {a} × {b}", lambda m, a=a, b=b: _fmt_est(m["pairwise_exact_disagreement"][a][b])))
    for i, a in enumerate(sers):
        for b in sers[i:]:
            pair_rows.append((f"quality {a} × {b}", lambda m, a=a, b=b: _fmt_est(m["pairwise_quality_disagreement"][a][b])))
    table("Serializer pairs (diagonal = same-serializer)", pair_rows)
    return "\n".join(lines) + "\n"
