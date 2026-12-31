# Single-swap study v1: which inner key swap hurts the agent? (designed 2026-12-31; NOT run)

Pre-registration. Written, tested and committed before any swap-study output exists. Nothing here may change after
the first step-1 row is written; any later change is a logged amendment.

## 1. Why

Order study v1 (`reports/order_v1/RESULTS.md`, luso) found that `json_innerorder@v2`, which reverses four inner key
orders of `json@v2` at once, lowers Qwen2.5-14B's optimal-action rate from 0.676 to 0.533 (−0.143 [−0.188, −0.096])
and has exact excess +0.093. Reordering top-level blocks costs far less. The four inner swaps are:

| arm | object | `json@v2` order | swapped order |
|---|---|---|---|
| `json_swapgrid@v2` | `grid` | `width, height` | `height, width` |
| `json_swaporigin@v2` | `origin` | `position, corner` | `corner, position` |
| `json_swapaxes@v2` | `axes` | `x_increases_toward, y_increases_toward` | y first |
| `json_swapdelta@v2` | every action delta | `dx, dy` | `dy, dx` |

Positions are written `[x, y]` (`position_format: ["x", "y"]`). Three swaps put a y key before its x key (`grid`,
`axes`, `delta`); `origin` does not. The exploratory hypothesis from order v1 is that **y-before-x** ordering, which
conflicts with the `[x, y]` positions, is what hurts. This study tests each swap alone.

## 2. Design

* Model, bank, prompt, parser, sampler, seeds and generation settings: exactly order v1 stage A (which is exactly
  POC v2): 200 POC v2 states × 5 samples, Qwen2.5-14B NF4, project venv. Configs differ from
  `configs/order_v1/order_v1_A_qwen14b.json` only in `_comment`, `name`, `serializers`, `output_dir` and, for step 1,
  `max_states` (tested).
* Each swap arm renders the same values, lists, list order, top-level order and line count as `json@v2`, changes
  exactly one inner key order, and certifies on all 200 states (tested). Code:
  `src/state_interface/renderers/swap_v1.py`.
* The `json@v2` and `json_innerorder@v2` reference rows come from order v1 stage A **if** luso still reproduces those
  rows token for token (step 1). Otherwise they are regenerated in the same run as the swaps (step 2b). The
  generation seed depends only on (run seed, model, state, serializer, sample), so a reproduction row has the same
  seed as the stage A row.
* Expected run ids: step 1 `si_swap_v1_repro_qwen14b-hf-ad2d9e82af`, step 2a `si_swap_v1_qwen14b-hf-9bcd7e8263`,
  step 2b `si_swap_v1_fresh_qwen14b-hf-f9dc8f0a59`.

## 3. Machine rule

Every step runs on **luso** (RTX 3090 Ti, the machine of order v1) in the project venv built from
`requirements-hf.lock.txt`. Rows from this study are combined only with order v1 stage A rows, and only after a
step-1 PASS. They are never combined with rows from the 5080 (POC v2, placebo v1).

## 4. Procedure (each step needs approval to launch)

1. **Step 1, reproduction check** (`launch.sh repro`): `configs/swap_v1/swap_v1_repro_qwen14b.json`, `json@v2` on
   the first 20 POC v2 states, 100 generations (about 20 min at luso's 11 s/gen). Then
   `reports/swap_v1/repro_check.py --repro <run> --frozen <order v1 stage A run>`, which applies the frozen placebo
   v1 rule: **PASS** iff every prompt hash and seed match, at least 95% of rows are token-identical and at least 95%
   have the same exact-action outcome. The result file is committed before step 2.
2. Then exactly one of:
   * **Step 2a (on PASS):** `configs/swap_v1/swap_v1_qwen14b.json`, the 4 swap arms, 4,000 generations (about
     12 h). Analysis `--ref` is the order v1 stage A run.
   * **Step 2b (on FAIL):** `configs/swap_v1/swap_v1_fresh_qwen14b.json`, `json@v2`, `json_innerorder@v2` and the
     4 swap arms, 6,000 generations (about 18 h). Analysis `--ref` is the same run.
3. Analysis: `reports/swap_v1/analysis.py --swaps <step-2 run> --ref <reference run> --out <json>`.

`launch.sh` refuses step 2a without a committed PASS, step 2b without a committed FAIL, and a second step 1. The study
ends after one step-2 branch; step 1 is not repeated to obtain a PASS. Launch through luso's GPU queue, e.g.
`gpu-queue run swap-2a --need-gb 13 -- bash reports/swap_v1/launch.sh 2a <log>`.

## 5. Analysis (frozen in `reports/swap_v1/analysis.py`)

Primary metric: **optimal-rate difference**, per state mean(optimal) for the arm minus mean(optimal) for `json@v2`,
averaged over states. Secondary: exact-action excess within {json, arm}, the POC v2 estimand. Bootstrap CIs: 2,000
state resamples; sign-flip p: 10,000; permutation p: 1,000 state-stratified. RNG seed 20261231.

* **S0, reference:** `json_innerorder` vs `json` (optimal-rate difference, excess). In step 2a these are the
  stage A numbers again.
* **S1, per swap:** optimal-rate difference (two-sided sign-flip) and exact excess (one-sided permutation), Holm over
  the 4 swaps, separately per family. A swap is **harmful** iff its optimal-rate difference is negative with Holm
  p < 0.05. A harmful swap is a **main driver** iff its drop is at least half the `json_innerorder` drop.
* **S2, y-first contrast:** per state, the `origin` difference minus the mean of the `grid`, `axes` and `delta`
  differences. **Supported** iff one-sided p < 0.05 and CI lower > 0 (y-first swaps hurt more than the non-axis swap).
* **S3, additivity (descriptive):** per state, the sum of the 4 swap differences minus the `json_innerorder`
  difference. Near 0: the costs add up. Negative: the singles together cost more than all four at once (overlap).
  Positive: the combination costs more than its parts (interaction).
* Descriptive: quality-outcome rates per arm with state-bootstrap CIs.

Power, rough: order v1's optimal-rate CIs on 200 states were about ±4.5 points, so a single swap that costs 5 points
or more should come out harmful; smaller costs may not.

## 6. Interpretation, fixed now

| result | reading |
|---|---|
| S2 supported, `origin` not harmful | y-before-x ordering is what hurts; the hypothesis holds |
| only `delta` harmful (or the only main driver) | the action-step convention is the weak point: the model misapplies `dy, dx` steps to `[x, y]` positions |
| only `axes` or only `grid` harmful | the frame description, not the action steps, is the weak point |
| `origin` harmful as much as the others, S2 not supported | any inner reorder hurts; the effect is not specific to y-before-x |
| no swap harmful, S0 drop present | the cost needs several swaps together (S3 positive), or is spread thin over all four |
| S3 clearly positive | the swaps interact: the combination is worse than the parts |

## 7. Never done

* No model output is repaired, and no fallback action is substituted.
* No frozen POC v2, placebo v1 or order v1 file or row is modified.
* No row from another machine enters this analysis.
* Swap-study serializers are never added to the primary serializer set.
