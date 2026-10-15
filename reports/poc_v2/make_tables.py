"""Publication tables for POC v2, generated from saved analysis outputs only.

    python reports/poc_v2/make_tables.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ANALYSIS = ROOT / "results/state_interface/poc_v2_analysis/si_poc_v2_qwen14b-hf-db1b8c434b/analysis"
OUT = ROOT / "reports/poc_v2/tables"
OUT.mkdir(parents=True, exist_ok=True)
SERS = ["natural_language", "json", "key_value", "predicates"]
LABEL = {"natural_language": "Natural language", "json": "JSON", "key_value": "Key-value", "predicates": "Predicates"}

S = json.loads((ANALYSIS / "summary.json").read_text())
M = next(iter(S["models"].values()))
EXP = json.loads((OUT / "exploratory_format_contrasts.json").read_text())
DIR = json.loads((OUT / "exploratory_direction_by_format.json").read_text())


def f(e, nd=3, signed=False):
    if e is None or e.get("estimate") is None:
        return "n/a"
    fmt = f"{{:{'+' if signed else ''}.{nd}f}}"
    if e.get("ci_low") is None:
        return fmt.format(e["estimate"])
    return f"{fmt.format(e['estimate'])} [{fmt.format(e['ci_low'])}, {fmt.format(e['ci_high'])}]"


def p(x):
    return "n/a" if x is None else ("< 0.001" if x <= 0.001 else f"{x:.3f}")


def write(name, title, note, header, rows):
    md = [f"### {title}", "", note, "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    (OUT / f"{name}.md").write_text("\n".join(md) + "\n")
    with open(OUT / f"{name}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    return "\n".join(md)


tables = []
note_ci = ("Point estimates with 95% percentile bootstrap CIs resampling the 200 states (B = 2000). "
           "p: one-sided state-stratified permutation test (1000 permutations; minimum attainable p ≈ 0.001).")

# Table 1: primary
rows = []
for name, key in (("Exact action (primary)", "exact_action_disagreement"), ("Decision quality", "quality_disagreement")):
    b = M[key]
    rows.append([name, f(b["same_serializer"]), f(b["cross_serializer"]), f(b["excess"], signed=True),
                 p(b["permutation_test"]["excess_p_value_one_sided"])])
tables.append(write("table1_primary", "Table 1. Primary result: same- vs cross-serializer disagreement (Qwen2.5-14B-Instruct, 200 states × 4 serializers × 5 samples)",
                    note_ci + " Pre-specified primary estimand: exact-action excess (parse failure = its own outcome).",
                    ["Outcome", "Same serializer", "Cross serializer", "Excess (cross − same)", "p"], rows))

# Table 2: secondary pre-specified
ret = M["optimal_action_retention"]
js = M["jensen_shannon"]
rows = [["Optimal-action retention, same serializer", f(ret["same_serializer"])],
        ["Optimal-action retention, cross serializer", f(ret["cross_serializer"])],
        ["Per-state optimality spread (max − min across serializers)", f(M["optimality_spread"])],
        ["Mean pairwise Jensen–Shannon divergence (base 2)", f(js["mean_pairwise_js"])],
        ["  JS permutation-null mean / p", f"{js['permutation_null_mean']:.3f} / {p(js['p_value_one_sided'])}"],
        ["Overall optimal-action rate", f(M["rates"]["overall"]["optimal_action_rate"])],
        ["Overall illegal-action rate", f(M["rates"]["overall"]["invalid_action_rate"])],
        ["Overall parse-failure rate", f(M["rates"]["overall"]["parse_failure_rate"])]]
tables.append(write("table2_secondary", "Table 2. Pre-specified secondary metrics", note_ci, ["Metric", "Estimate [95% CI]"], rows))

# Table 3: by serializer
rbs = M["supplementary"]["records_by_serializer"]
rows = []
for s in SERS:
    r = M["rates"]["by_serializer"][s]
    d = rbs[s]
    rows.append([LABEL[s], f(r["optimal_action_rate"]), f(r["invalid_action_rate"]), f(r["parse_failure_rate"]),
                 d["token_limit_truncations"], f"{d['input_tokens']['mean']:.0f}", f"{d['output_tokens']['mean']:.0f}"])
tables.append(write("table3_by_serializer", "Table 3. Rates by serializer (pre-specified) with token statistics (supplementary)",
                    note_ci + " Truncations: generations that reached the 1024-token cap (of 1000 per serializer).",
                    ["Serializer", "Optimal", "Illegal", "Parse failure", "Truncations", "Input tokens (mean)", "Output tokens (mean)"], rows))

# Table 4: subgroups
rows = []
for name, g in (("All", M), ("Unique-optimal", M["subgroups"]["unique_optimal"]), ("Tied-optimal", M["subgroups"]["tied_optimal"]),
                ("Direct", M["subgroups"]["direct"]), ("Detour", M["subgroups"]["detour"])):
    rows.append([name, g["n_states"], f(g["exact_action_disagreement"]["same_serializer"]),
                 f(g["exact_action_disagreement"]["excess"], signed=True), f(g["quality_disagreement"]["excess"], signed=True),
                 f(g["rates"]["overall"]["optimal_action_rate"]),
                 " / ".join(f"{g['rates']['by_serializer'][s]['optimal_action_rate']['estimate']:.2f}" for s in SERS)])
tables.append(write("table4_subgroups", "Table 4. Pre-specified subsets", note_ci,
                    ["Subset", "States", "Same-serializer disagreement", "Exact excess", "Quality excess", "Optimal rate",
                     "Optimal rate NL / JSON / KV / Pred"], rows))

# Table 5: pairwise matrices
rows = []
for a in SERS:
    rows.append([LABEL[a]] + [f"{M['pairwise_exact_disagreement'][a][b]['estimate']:.3f}" for b in SERS]
                + [f"{M['pairwise_quality_disagreement'][a][b]['estimate']:.3f}" for b in SERS])
tables.append(write("table5_pairwise", "Table 5. Pairwise disagreement matrices (diagonal = same serializer)",
                    "Mean over states. Left block: exact action; right block: decision quality.",
                    ["", *[f"Exact: {LABEL[s]}" for s in SERS], *[f"Quality: {LABEL[s]}" for s in SERS]], rows))

# Table 6: supplementary
sup = M["supplementary"]
wf = sup["wellformed_exact_disagreement"]
sl = sup["state_level_excess"]
rows = [["Well-formed outputs only: same / cross", f"{f(wf['same_serializer'])} / {f(wf['cross_serializer'])}"],
        ["Well-formed outputs only: excess", f(wf["excess"], signed=True)],
        ["Mean fraction of outputs well-formed", f"{wf['mean_fraction_of_outputs_wellformed']:.3f}"]]
for k, lab in (("exact_action", "exact action"), ("decision_quality", "decision quality")):
    v = sl[k]
    rows.append([f"State-level {lab} excess: median [IQR]", f"{v['median']:.3f} [{v['q25']:.3f}, {v['q75']:.3f}]"])
    rows.append([f"State-level {lab} excess: share positive / zero / negative",
                 f"{v['frac_positive']:.3f} / {v['frac_zero']:.3f} / {v['frac_negative']:.3f}"])
    rows.append([f"State-level {lab} excess: range", f"{v['min']:.3f} to {v['max']:.3f}"])
tables.append(write("table6_supplementary", "Table 6. Supplementary diagnostics (specified before results; not the primary estimand)",
                    note_ci, ["Diagnostic", "Value"], rows))

# Table 7: exploratory
rows = [[k.replace("natural_language", "NL").replace("key_value", "KV").replace("predicates", "Pred").replace("json", "JSON"),
         f(v, signed=True), f(EXP["paired_invalid_rate_differences"][k], signed=True)] for k, v in EXP["paired_optimal_rate_differences"].items()]
rows += [["Excess, three structured serializers only (NL removed)", f(EXP["structured_only_excess"]["exact"], signed=True),
          f(EXP["structured_only_excess"]["quality"], signed=True) + " (quality)"]]
rows += [[f"Excess without {LABEL[x.split('without ')[1]]}", f(v["exact"], signed=True), f(v["quality"], signed=True) + " (quality)"]
         for x, v in EXP["leave_one_format_out_excess"].items() if "natural_language" not in x]
for a in "NSEW":
    rows.append([f"Unique-optimal {a}: optimal rate NL / JSON / KV / Pred",
                 " / ".join(f"{DIR[a][s]['estimate']:.2f}" for s in SERS), ""])
for s in SERS:
    wa = DIR["wrong_axis_choices"][s]
    rows.append([f"Wrong-axis choices, {LABEL[s]} (N/S-optimal → E/W; E/W-optimal → N/S)",
                 f"{wa['vertical_optimal_chose_horizontal']:.3f}", f"{wa['horizontal_optimal_chose_vertical']:.3f}"])
tables.append(write("table7_exploratory", "Table 7. EXPLORATORY analyses (not pre-specified; interpret with caution)",
                    "Paired state-clustered bootstrap CIs (B = 2000, seed 20261008). Rows 1–6: paired difference in optimal rate | illegal rate.",
                    ["Contrast", "Estimate", "Second estimate"], rows))

(OUT / "ALL_TABLES.md").write_text("\n\n".join(tables) + "\n")
print("\n\n".join(tables[:4]))
