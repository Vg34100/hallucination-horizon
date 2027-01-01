# Single-swap study v1 results

Spec: `docs/swap_v1/SPEC.md` (committed before any data, 6d9e09d). Machine: luso (RTX 3090 Ti, driver 575.57.08),
project venv (torch 2.11.0+cu128, transformers 5.17.0). Numbers: `analysis_frozen.json`.

## Runs

* **Step 1** (2026-12-31 01:19–01:33): `si_swap_v1_repro_qwen14b-hf-ad2d9e82af`, json@v2 on 20 states. **PASS**:
  100/100 token-identical to order v1 stage A, same load fingerprint `f7daa1e3489477e5` (`repro_check.json`).
* **Step 2a** (2027-01-01 00:38–11:24): `si_swap_v1_qwen14b-hf-9bcd7e8263`, 4 swap arms, 4,000/4,000 ok, single
  fingerprint `f7daa1e3489477e5`, uninterrupted. A first start at 00:34 exited in 4 s before creating a run (environment
  not loaded; `reports/ops/JOBS.md`). Reference rows (`json@v2`, `json_innerorder@v2`): order v1 stage A.

## Pre-registered results

| arm (vs json) | optimal-rate diff | 95% CI | Holm p | exact excess | 95% CI | Holm p | reading |
|---|---|---|---|---|---|---|---|
| all four (`json_innerorder`, S0) | −0.143 | [−0.184, −0.099] | — | +0.093 | | | reference |
| `grid`: height before width | **−0.093** | [−0.134, −0.053] | 0.0004 | +0.047 | [0.026, 0.070] | 0.004 | **harmful, main driver** |
| `delta`: dy before dx | **−0.068** | [−0.102, −0.035] | 0.0004 | +0.017 | [0.001, 0.035] | 0.036 | **harmful** (just under the half-of-S0 driver bar, 0.072) |
| `axes`: y line before x line | −0.010 | [−0.040, +0.019] | 0.96 | −0.005 | [−0.016, 0.007] | 0.80 | not harmful |
| `origin`: corner before position | +0.013 | [−0.017, +0.046] | 0.96 | +0.008 | [−0.006, 0.022] | 0.25 | not harmful |

* **S2, y-first contrast:** +0.070 [0.046, 0.095], p = 0.0001: **supported**. With `origin` not harmful, the SPEC
  reading is *y-before-x ordering is what hurts*. Qualification: of the three y-first swaps only two hurt. The `axes`
  swap, which only reorders two direction labels, costs nothing. The two harmful swaps reorder **numbers** the model
  uses: the grid size and the per-action coordinate steps.
* **S3, additivity:** −0.015 [−0.098, +0.073]. The single-swap costs add up to the all-four cost
  (−0.093 − 0.068 − 0.010 + 0.013 = −0.158 vs −0.143); no sign of interaction.

Optimal-action rates: json 0.676, origin 0.689, axes 0.666, delta 0.608, grid 0.583, all four 0.533. The lost
optimal moves become valid but suboptimal moves (json 0.273 → grid 0.350, delta 0.332); invalid moves and parse
failures barely change.

## Exploratory (not pre-registered)

Optimal-rate difference vs json by grid shape (states: 94 square, 46 wide, 60 tall):

| shape | grid swap | delta swap | all four |
|---|---|---|---|
| square (width = height) | −0.087 | −0.100 | −0.140 |
| wide | −0.087 | −0.035 | −0.083 |
| tall | −0.107 | −0.043 | −0.193 |

The grid swap costs as much on square grids, where the two numbers are equal and nothing can be misread, as on
non-square ones. So the cost does not come from confusing width with height; reordering the keys alone disrupts
the model's planning. Subgroups are small; treat this as a lead, not a finding.

## Reading

The order v1 inner-swap effect is almost entirely two swaps: **height before width** (about 9 points) and **dy
before dx** (about 7). Reordering descriptive labels (`axes`, `origin`) does nothing. Together with order v1 and
placebo v1: Qwen2.5-14B's matched-state sensitivity is largely sensitivity to the order in which numeric
coordinate fields are listed, when that order departs from the x-then-y convention of the positions.
