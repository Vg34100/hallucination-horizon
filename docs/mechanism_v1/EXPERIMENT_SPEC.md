# Mechanism v1: do coordinate-axis binding and sign convention explain format sensitivity?

Status: **design, code, banks and analysis frozen 2026-10-14 (local), before any mechanism output.**
* Pilot: `configs/mechanism_v1/mechanism_pilot_qwen14b.json`. EXPLORATORY / calibration only.
* Main experiment: `configs/mechanism_v1/mechanism_v1_qwen14b.json`.

Neither has been run. Neither may run concurrently with another GPU job.

## 1. Motivation (exploratory observations; not evidence for any mechanism)

* **POC v2, Qwen2.5-14B, post hoc.** When the optimal move is vertical (N/S), the share of parsed choices on the
  *horizontal* axis is:

  | NL | JSON | key-value | predicates |
  |---|---|---|---|
  | 0.10 | 0.32 | 0.34 | 0.51 |

  Example A in the POC v2 report reasons "move west twice to get from (1, 3) to (1, 1)": the y-difference is
  attributed to the x-axis.
* **Calibration, Qwen2.5-7B, natural language only.** With a y-down frame (origin north-west), N-optimal states
  were answered **S** 43/50 times. That error is on the *right axis* with the *wrong sign*. It is consistent with
  a Cartesian "north = +y" prior, and the y-up frame removed it.

These suggest two separable error types with possibly different causes:

| error | definition |
|---|---|
| **wrong-axis (WA)** | E/W chosen when N/S is optimal, or N/S when E/W is optimal |
| **wrong-sign (WS)** | the opposite direction on the optimal axis |

## 2. Hypotheses (fixed before data)

* **H1 (axis binding; PRIMARY).** Part of the structured-format WA errors arises because bare coordinate tuples
  leave the model to bind tuple positions to axes. Labelling every coordinate with its axis, `(x=1, y=3)` instead
  of `(1, 3)`, reduces WA on vertical-optimal states in predicates.
  * Prediction: WA(bare) − WA(labelled) > 0.
  * Expected size if H1 explains most of the predicates excess: up to about 0.2–0.4, given WA ≈ 0.5 in predicates
    against 0.1 in NL.
  * If H1 is false (WA errors come from planning or attention failures that labels do not touch), the difference
    is ≈ 0.
* **H2 (sign convention; SECONDARY).** A y-down frame increases WS on vertical-optimal states relative to y-up,
  averaged over formats and labelling. It is predicted from the Qwen-7B calibration and tests whether the
  Cartesian prior persists at 14B and in predicates.
* **H3 (format specificity; SECONDARY).** The labelling effect on WA is larger in predicates than in natural
  language: a difference of differences > 0. Natural language already has low WA.

**Interpretation limits (fixed now).**
* A positive H1 shows that *axis labelling changes the error rate*. It does **not** show that the model
  internally "binds tuple positions". Labels could act through other routes, such as more salient axis tokens or a
  longer input.
* A null H1 does not rule out axis confusion. It rules out *this* remedy at this sample size.
* WA choices are never presented as proof of a reasoning mechanism.

## 3. Design

**Why a factorial design rather than a simple matched comparison.** A single y-up vs y-down contrast changes
the sign mapping but not axis binding. It can therefore test H2 but cannot separate WA from WS causes, which is
exactly the confusion we want to avoid. Crossing convention with axis labelling isolates each factor while
everything else stays fixed. Format is a third factor, with two levels:
* natural language, where the effect is smallest;
* predicates, where it is largest.

JSON and key-value are left out to keep cost bounded; this is a stated limitation. Total: 2 × 2 × 2 = 8 certified
serializers (`renderers/mechanism_v1.py`, `*@mech1`).

| factor | levels | what changes in the text |
|---|---|---|
| convention | y-up (frozen v2 frame) / y-down (canonical frame) | the origin corner word, the y-direction word, the N/S `dy` signs, and every y coordinate (y′ = H−1−y). Walls are transformed consistently. |
| labelling | bare / labelled | `(a, b)` → `(x=a, y=b)` for every coordinate pair, including the origin. Nothing else changes. |
| format | natural language / predicates | as in POC v2 |

* **Held fixed:** the physical problem, the correct action, the legal-action set (exposed identically), the
  prompt wrapper, the parser, the sampling, the model and the action labels and their order.
* **Certification:** each variant decodes to exactly the canonical facts plus legal actions
  (`tests/test_mechanism_serializers.py`).
* **Byte identity:** the (y-up, bare) cells are byte-identical to the frozen `natural_language@v2` and
  `predicates@v2`. Tests also enforce that labelling only inserts `x=` and `y=`, and that the convention changes
  only the frame lines and the N/S delta lines.

**Confound control.**
* *Prompt length:* labelling adds about 2 tokens per coordinate. Input token counts are reported per cell.
* *Action mapping:* every variant states the four action deltas in its own frame. No extra instruction is added
  anywhere.
* *Calibration history:* the y-up frame was chosen on Qwen-7B natural language. This favours y-up for NL, which
  is why H2 is secondary.

**States.**
* Main: fresh bank `mechanism_v1`, 48 states, seed 20261018.
* Pilot: `mechanism_pilot_v1`, 8 states, seed 20261017.
* Both are **unique-optimal only**, balanced 12 (2) per optimal direction, with the same generator settings as
  `poc_v2` otherwise.
* Both exclude every earlier bank, and the main bank also excludes the pilot bank. No state was chosen using
  model output.
* Main composition: 32 direct and 16 detour states.

**Model and decoding.** The frozen POC v2 path: Qwen2.5-14B-Instruct NF4/bf16, `brief_reasoning_final/v1`,
strict `final_line/v1`, T 0.7, top-p 0.95, 1024 tokens, `per_row_seeded_batch/v2` batch 5, 5 samples per cell.
Qwen is the model in which the pattern was observed. A Phi-4 arm is optional and would only be added after the
Phi-4 replication.

**Size and cost.**
* Main: 48 × 8 × 5 = 1,920 generations. About 3.0–3.5 GPU-hours at the POC v2 rate of 28.8 s per batch.
* Pilot: 320 generations, about 30 minutes.

## 4. Analysis (`analysis/mechanism.py`, `mechanism_analysis/v1`)

* **Per-state rates.** For each (state, cell) over its 5 samples: WA, WS, optimal, illegal and parse failure.
  The denominator is all samples, and parse failures count as neither error type. A parsed-only WA sensitivity
  version is reported as supplementary.
* **H1 (PRIMARY).**
  * Population: vertical-optimal states (24).
  * Per-state difference: d_s = mean over conventions of [WA(pred, bare) − WA(pred, labelled)].
  * Estimate: the mean of d_s, with a percentile bootstrap CI over states (B = 2000).
  * Test: a one-sided sign-flip permutation test (10,000 draws) at α = 0.05.
* **H2 and H3 (SECONDARY).** The same machinery on their own per-state differences. No multiplicity correction
  across secondaries; they are reported as secondary.
* **Control (descriptive).** The H1 contrast on horizontal-optimal states.
* **Descriptive.** All cell means. Exact-action disagreement between conventions and between labellings, using
  the POC v2 estimand within each factor, is supplementary.
* **Built-in checks.**
  * A synthetic planted effect is detected and a synthetic null is not (`tests/test_mechanism_analysis.py`).
  * The full fake-provider pipeline gives H1 ≈ 0 (p = 0.66).
  * That check caught a real tooling bug, now fixed and recorded here. The fake provider could not decode
    labelled or y-down renderings, so those cells became parse failures and a spurious "effect" appeared.
    **Lesson:** always compare parse-failure rates across cells before reading WA contrasts.

## 5. Pilot (EXPLORATORY; run only after the Phi-4 replication finishes)

* **Purpose:** infrastructure and feasibility only.
  * The decoding path works with the 8 serializers.
  * Parse failures are not cell-dependent.
  * Token lengths are as expected.
  * WA occurs at a measurable rate in predicates on fresh states, which justifies the main experiment's cost.
* **The pilot does not test H1–H3**, and no pilot number may be used to change the main design.
* **Go rule for the main experiment (fixed now):**
  * pilot parse-failure rate ≤ 0.10 in every cell; and
  * at least one predicates vertical-optimal WA choice (bare or labelled) across the pilot.

  If the second condition fails, the main experiment would mostly measure zeros. Report this and reconsider,
  rather than run it.

## 7. Pre-data amendment (2026-10-14; no mechanism output from any real model exists)

Trigger: findings M1 and M2 of the independent audit (`docs/reviews/2026-10-14_cross_session_audit.md`).
**The hypotheses H1–H3, the banks (`mechanism_v1`, `mechanism_pilot_v1`), the serializers (`*@mech1`), the
analysis (`mechanism_analysis/v1`) and the configs are unchanged.** This section adds documentation only.

### 7.1 Wall ordering also differs between conventions (M1)

§3 states that the convention changes "only the frame lines and the N/S delta lines" (plus the y coordinates).
That is incomplete.
* Walls are listed in canonical sorted order *within each frame*, so when y′ = H−1−y the **order of the wall list
  changes too**.
* In natural language this is the order inside `There are walls at …`. In predicates it is the order of the
  `wall(x, y).` lines.
* The physical wall set is identical, and certification checks this.

**Consequence.** Any convention effect (H2) is the joint effect of the frame declaration, the delta signs, the y
values and the wall-list order. These cannot be separated in this design.
* H2 is therefore interpreted as an effect of the *whole convention rendering*, not of the sign word alone.
* H1 (labelling) is unaffected: labelling is compared *within* each convention, where wall order is identical
  across the bare and labelled cells.

### 7.2 Statistical power (M2)

There was no power analysis before this amendment.
* Script: `reports/mechanism_v1_design/power_h1.py`. Output: `reports/mechanism_v1_design/power_h1.json`.
* Simulation: 400 replicates × 1000 sign flips per setting, seed 20261014.
* It uses the frozen H1 design: 24 vertical-optimal states and 10 samples per arm per state.
* Per-state bare wrong-axis probabilities are drawn from a Beta distribution (an **assumption**). The labelled
  arm is lower by δ.

| true δ (bare − labelled WA) | power, base WA ≈ 0.40 | power, base WA ≈ 0.20 |
|---|---|---|
| 0 (type I) | 0.048 | 0.045 |
| 0.05 | 0.30 | 0.35 |
| 0.10 | 0.74 | 0.80 |
| 0.15 | 0.95 | 0.95 |
| 0.20 | ≥ 0.99 | ≥ 0.99 |

**Interpretation fixed now.**
* H1 is adequately powered for δ ≥ 0.15 and moderately for δ = 0.10. It is **underpowered for δ ≤ 0.05**.
* A non-significant H1 result therefore rules out only large labelling effects. It must be reported as "no
  evidence of an effect ≥ about 0.15", never as evidence that axis labelling has no effect.
* H3 (a difference of differences) has lower power than H1. H2's power depends on the unknown wrong-sign base
  rate; it is not simulated here and is secondary.
* The pilot cannot estimate δ: it is not used to test H1–H3. The main design is **not** changed in response to
  this analysis.

### 7.3 Runtime estimates (unchanged design)

| run | generations | batches of 5 | estimated runtime |
|---|---|---|---|
| pilot | 320 | 64 | about 25–45 min, at 23–41 s per batch (rollout v1 Qwen mean 22 s, p90 41.5 s; POC v2 mean 28.8 s) |
| main | 1,920 | 384 | about 2.5–4.4 h |

The main run still needs the pilot go-rule and explicit user approval.
