"""Figures for the POC v2 results report. Reads only saved analysis outputs.

    python reports/poc_v2/make_figures.py   (needs matplotlib)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ANALYSIS = ROOT / "results/state_interface/poc_v2_analysis/si_poc_v2_qwen14b-hf-db1b8c434b/analysis"
OUT = ROOT / "reports/poc_v2/figures"
OUT.mkdir(parents=True, exist_ok=True)

SERS = ["natural_language", "json", "key_value", "predicates"]
LABEL = {"natural_language": "Natural language", "json": "JSON", "key_value": "Key-value", "predicates": "Predicates"}
COLOR = {"natural_language": "#2a78d6", "json": "#eb6834", "key_value": "#1baf7a", "predicates": "#eda100"}  # fixed order
INK, INK2, GRID, SURF, NEUTRAL = "#0b0b0b", "#52514e", "#e4e3dd", "#fcfcfb", "#2a78d6"

plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.facecolor": SURF, "figure.facecolor": SURF,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "font.family": "DejaVu Sans"})

summary = json.loads((ANALYSIS / "summary.json").read_text())
m = next(iter(summary["models"].values()))


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def ci(e):
    return e["estimate"], e["estimate"] - e["ci_low"], e["ci_high"] - e["estimate"]


# ---- Figure 1: primary effect (A: same vs cross; B: excess overall + pre-specified subgroups)
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [1, 1.25]})
rows = [("Exact action", m["exact_action_disagreement"]), ("Decision quality", m["quality_disagreement"])]
for i, (name, blk) in enumerate(rows):
    for j, (part, mk, col) in enumerate((("same_serializer", "o", INK2), ("cross_serializer", "s", NEUTRAL))):
        est, lo, hi = ci(blk[part])
        y = i + (j - 0.5) * 0.28
        a.errorbar(est, y, xerr=[[lo], [hi]], fmt=mk, ms=6, color=col, ecolor=col, elinewidth=1.6, capsize=0)
        a.text(est + hi + 0.004, y, f"{est:.3f}", ha="left", va="center", fontsize=7.5, color=INK2)
a.set_yticks(range(len(rows)), [r[0] for r in rows])
a.set_ylim(-0.6, 1.7)
a.invert_yaxis()
a.set_xlabel("Disagreement (P two outputs differ)")
a.set_title("A  Same- vs cross-serializer", loc="left", fontsize=9.5, color=INK)
a.plot([], [], "o", color=INK2, label="Same serializer (resampling)")
a.plot([], [], "s", color=NEUTRAL, label="Cross serializer")
a.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=1)
a.set_xlim(0.24, 0.49)
groups = [("All states (n=200)", m), ("Unique-optimal (n=149)", m["subgroups"]["unique_optimal"]),
          ("Tied-optimal (n=51)", m["subgroups"]["tied_optimal"]), ("Direct (n=130)", m["subgroups"]["direct"]),
          ("Detour (n=70)", m["subgroups"]["detour"])]
for i, (name, g) in enumerate(groups):
    for j, (key, mk) in enumerate((("exact_action_disagreement", "o"), ("quality_disagreement", "D"))):
        est, lo, hi = ci(g[key]["excess"])
        y = i + (j - 0.5) * 0.3
        b.errorbar(est, y, xerr=[[lo], [hi]], fmt=mk, ms=5.5, color=NEUTRAL if j == 0 else INK2,
                   ecolor=NEUTRAL if j == 0 else INK2, elinewidth=1.6, capsize=0)
b.axvline(0, color=INK2, lw=0.8)
b.set_yticks(range(len(groups)), [g[0] for g in groups])
b.invert_yaxis()
b.set_xlabel("Excess = cross − same (95% CI, states resampled)")
b.set_title("B  Excess representation sensitivity", loc="left", fontsize=9.5, color=INK)
b.plot([], [], "o", color=NEUTRAL, label="Exact action")
b.plot([], [], "D", color=INK2, label="Decision quality")
b.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2)
fig.tight_layout()
save(fig, "fig1_primary_effect")

# ---- Figure 2: serializer comparison (small multiples, one axis each)
metrics = [("optimal_action_rate", "Optimal-action rate"), ("invalid_action_rate", "Illegal-action rate"),
           ("parse_failure_rate", "Parse-failure rate")]
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
for ax, (key, title) in zip(axes, metrics):
    for i, s in enumerate(SERS):
        est, lo, hi = ci(m["rates"]["by_serializer"][s][key])
        ax.barh(i, est, height=0.62, color=COLOR[s], edgecolor=SURF, linewidth=2)
        ax.errorbar(est, i, xerr=[[lo], [hi]], fmt="none", ecolor=INK, elinewidth=1.1, capsize=0)
        ax.text(est + hi + 0.01 * (1 if key == "optimal_action_rate" else 0.25), i, f"{est:.3f}", va="center",
                fontsize=7.5, color=INK2)
    ax.set_title(title, loc="left", fontsize=9.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 1.0 if key == "optimal_action_rate" else 0.2)
axes[0].set_yticks(range(len(SERS)), [LABEL[s] for s in SERS])
axes[0].invert_yaxis()
fig.suptitle("Same 200 states, same exposed facts: rates by serializer (95% CI, states resampled)",
             x=0.01, ha="left", fontsize=9.5, color=INK)
fig.tight_layout()
save(fig, "fig2_serializer_rates")

# ---- Figure 3: pairwise exact-action disagreement heatmap (sequential blue, annotated)
import matplotlib.colors as mcolors  # noqa: E402

ramp = mcolors.LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
mat = [[m["pairwise_exact_disagreement"][a][b]["estimate"] for b in SERS] for a in SERS]
fig, ax = plt.subplots(figsize=(4.4, 3.6))
im = ax.imshow(mat, cmap=ramp, vmin=0.2, vmax=0.5)
for i in range(4):
    for j in range(4):
        v = mat[i][j]
        ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8,
                color="#ffffff" if v > 0.38 else INK, fontweight="bold" if i == j else "normal")
ax.set_xticks(range(4), [LABEL[s] for s in SERS], rotation=30, ha="right")
ax.set_yticks(range(4), [LABEL[s] for s in SERS])
ax.grid(False)
ax.set_title("Exact-action disagreement\n(diagonal = same serializer)", loc="left", fontsize=9.5)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cb.outline.set_visible(False)
fig.tight_layout()
save(fig, "fig3_pairwise_disagreement")

# ---- Figure 4: state-level distribution of the per-state excess (supplementary)
import csv  # noqa: E402

vals = [float(r["excess"]) for r in csv.DictReader(open(ANALYSIS / "state_level.csv")) if r["excess"] not in ("", "None")]
fig, ax = plt.subplots(figsize=(5.2, 2.6))
bins = [x / 40 for x in range(-6, 22)]
ax.hist(vals, bins=bins, color=NEUTRAL, edgecolor=SURF, linewidth=1.5)
mean = sum(vals) / len(vals)
med = sorted(vals)[len(vals) // 2] if len(vals) % 2 else sum(sorted(vals)[len(vals) // 2 - 1: len(vals) // 2 + 1]) / 2
ax.axvline(0, color=INK2, lw=0.8)
ax.axvline(mean, color=INK, lw=1.2, ls="--")
ax.axvline(med, color=INK2, lw=1.2, ls=":")
top = ax.get_ylim()[1]
ax.annotate(f"mean {mean:.3f} (dashed)", xy=(mean, top * 0.9), xytext=(0.2, top * 0.86), fontsize=7.5, color=INK,
            arrowprops=dict(arrowstyle="-", color=INK, lw=0.6))
ax.annotate(f"median {med:.3f} (dotted)", xy=(med, top * 0.66), xytext=(0.2, top * 0.66), fontsize=7.5, color=INK2,
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
ax.set_xlabel("Per-state exact-action excess (cross − same)")
ax.set_ylabel("States")
ax.set_title("Supplementary: the effect is concentrated in a subset of states (n=200)", loc="left", fontsize=9.5)
ax.grid(axis="x", visible=False)
fig.tight_layout()
save(fig, "fig4_state_level_excess")

# ---- Figure 5 (EXPLORATORY): wrong-axis choices by serializer
ex = json.loads((ROOT / "reports/poc_v2/tables/exploratory_direction_by_format.json").read_text())["wrong_axis_choices"]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4), sharey=True)
for ax, (key, title) in zip(axes, (("vertical_optimal_chose_horizontal", "Optimal move N/S: chose E/W"),
                                   ("horizontal_optimal_chose_vertical", "Optimal move E/W: chose N/S"))):
    for i, s in enumerate(SERS):
        v = ex[s][key]
        ax.barh(i, v, height=0.62, color=COLOR[s], edgecolor=SURF, linewidth=2)
        ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=7.5, color=INK2)
    ax.set_xlim(0, 0.6)
    ax.set_title(title, loc="left", fontsize=9.5)
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(range(len(SERS)), [LABEL[s] for s in SERS])
axes[0].invert_yaxis()
fig.suptitle("EXPLORATORY: share of parsed choices on the wrong axis (unique-optimal states)", x=0.01, ha="left",
             fontsize=9.5, color=INK)
fig.tight_layout()
save(fig, "fig5_exploratory_wrong_axis")
print("figures written to", OUT)
