# Mechanism v2: axis labelling, coordinate convention and format. Corrected design (frozen 2026-10-16 before any v2 output)

**Status: FROZEN before any `mech2` model output.**
* Mechanism v1 (`docs/mechanism_v1/EXPERIMENT_SPEC.md`), its pilot run and its NO-GO result
  (`docs/mechanism_v1/PILOT_RESULTS.md`) are unchanged.
* User approval (2026-10-16):
  * **one** corrected pilot, about 30–60 GPU-min;
  * if and only if its go rule passes, **one** main study with Qwen, provided the projection is ≤ 4 GPU-hours.

## 1. Scientific question and hypotheses: unchanged from v1

The hypotheses are taken verbatim from v1 §2; only the design changes in §2 below.

* **H1 (PRIMARY):** axis labelling, `(x=1, y=3)` vs `(1, 3)`, reduces wrong-axis (WA) choices on
  vertical-optimal states in predicates. The prediction is WA(bare) − WA(labelled) > 0, averaged over the two
  conventions.
* **H2 (SECONDARY):** the y-down convention increases wrong-sign (WS) choices on vertical-optimal states,
  relative to y-up, averaged over format and labelling.
* **H3 (SECONDARY):** the labelling effect on WA is larger in predicates than in NL.

**Interpretation limits (unchanged).**
* These are effects of **controlled input interventions**.
* A positive H1 does not show that the model internally "binds tuple positions".
* A null H1 rules out only effects of the size the design can detect (§6).

## 2. What changes from v1, and why

| change | v1 | v2 | justification (written before v2 data) |
|---|---|---|---|
| output budget | 1,024 | **1,536 for all 8 cells** | In the v1 pilot, 10 of 11 truncations were in predicates (`PILOT_RESULTS.md` §3). Truncation is a *format-dependent* censoring of the answer. Because parse failures count as neither WA nor WS, extra truncation in bare predicates mechanically lowers WA(bare) and biases H1 towards the null. 1,536 is 4× the v1 pilot median (382 tokens) and 1.8× its 95th percentile (870). 2,048 was rejected on cost: the projected main runtime upper bound was 4.2 h against the 4-h cap; 1,536 projects ≤ 3.8 h |
| wall-list order | sorted within each frame, so the physical presentation order differed between conventions (audit M1) | **one physical order in all cells**: the frozen y-up order (south row first, then west → east) | Removes the wall-order confound from the convention contrast (H2), which now changes only the frame declaration, the N/S delta signs and the y values. y-up cells stay byte-identical to `*@mech1` and frozen `*@v2`. H1 is unaffected either way, since labelling is compared within a convention |
| answer instruction | `brief_reasoning_final/v1` | **unchanged** | Non-truncation answer-format failures were 3/320 (0.9%) in the v1 pilot, so there is no answer-format problem in the gridworld. Keeping the template keeps every y-up bare cell byte-identical to POC v2. A new instruction would remove that anchor without a demonstrated need |
| parser | `final_line/v1` (strict) | unchanged | — |
| outcome reporting | WA, WS, illegal, parse failure | **plus** parse failures split into truncation and answer-format failure; 1,024-token counterfactual; tokens per cell | addresses "do parse failures or response length explain apparent differences" |
| pilot bank | `mechanism_pilot_v1` | **`mechanism_pilot_v2`** (fresh; 8 unique-optimal states, 2 per direction; seed 20261022; excludes every earlier bank including `mechanism_v1` and `mechanism_pilot_v1`) | fresh calibration-only states |
| main bank | `mechanism_v1` (48 states; never evaluated by any model) | **the same, unchanged bank** | It was generated before any mechanism output and has never been read by a model; reusing it is not data reuse |

**Serializers `*@mech2`** (`src/state_interface/renderers/mechanism_v2.py`; `tests/test_mechanism_v2.py`). Tests
check that:
* every variant certifies (decode(render(s)) = canonical facts plus legal actions);
* y-up cells are identical to `mech1`;
* y-down cells differ from `mech1` only in wall order;
* the physical wall sequence matches cell by cell across conventions;
* the decoder rejects the frame-sorted order;
* the labelling bijection is strict.

Certification passed on all 2,048 renderings of `mechanism_pilot_v1`, `mechanism_v1` and `poc_v2`, and on 64/64 and
384/384 for the v2 pilot and main configs.

**Residual asymmetry, stated now.**
* With one physical order, the y-up wall list *looks* sorted by its own coordinates, while the y-down list has
  descending y.
* "Sortedness in the frame's own coordinates" is therefore part of the convention manipulation.
* This cannot be removed without an arbitrary order that changes the y-up anchor cells. H2 remains a
  whole-rendering effect, now without the confound of physical presentation order.

## 3. Model and decoding

* The frozen POC v2 path: Qwen2.5-14B-Instruct @ `cf98f3b3…`, NF4/bf16, `per_row_seeded_batch/v2` batch 5, T 0.7,
  top-p 0.95.
* 1,536 tokens; 5 samples per cell.
* Pilot seed 20261022; main seed 20261023.

## 4. Analysis

### 4.1 Primary and secondary (unchanged code)

* `src/state_interface/analysis/mechanism.py` (`mechanism_analysis/v1`), unchanged.
* H1 is tested on the 24 vertical-optimal states, as d_s = mean over conventions of [WA(pred, bare) −
  WA(pred, labelled)].
* Denominator: all samples.
* Percentile bootstrap CI over states (B = 2000), and a one-sided sign-flip permutation test (10,000) at α = 0.05.
* H2 and H3 are secondary, with no multiplicity correction; they are labelled secondary.

### 4.2 Supplementary (pre-specified; `reports/mechanism_v2_design/supplementary.py`)

| id | analysis |
|---|---|
| S1 | parsed-only H1, H2, H3, plus the horizontal control |
| S2 | parse-failure confound: PF(pred, bare) − PF(pred, labelled) on vertical states, split into truncation and format failure |
| S3 | H1 at the 1,024-token counterfactual (budget robustness) |
| S4 | input and output tokens per cell; output-token difference bare − labelled in predicates |
| S5 | WA and WS by optimal direction (descriptive) |

**Reading rule (fixed now).** H1 is reported as a labelling effect only if:
* the primary test passes; **and**
* S1 (parsed-only) has the same sign.

If S2 shows a parse-failure difference whose CI excludes 0, the H1 result is reported together with that caveat.

## 5. Pilot go rule (fixed before the v2 pilot)

The pilot is `configs/mechanism_v2/mechanism_pilot_v2_qwen14b.json`: 8 states × 8 cells × 5 = **320 generations**.
Expected run id: `si_mech_v2_pilot_qwen14b-hf-dc10bda06f`. Checker:
`reports/mechanism_v2_design/pilot_check_v2.py`.

| id | rule |
|---|---|
| G1 | parse-failure rate ≤ 0.10 in **every** cell (unchanged) |
| G2 | ≥ 1 predicates wrong-axis choice on a vertical-optimal state (unchanged) |
| G3 | truncation at 1,536 ≤ 0.05 in every cell (new: the cause of the v1 failure) |
| G4 | projected main runtime = mean pilot batch latency × 384 batches + 5 min ≤ **4.0 h** (new: the user's cost cap) |

**Decision.**
* All pass → the main study may be launched, as approved, with `configs/mechanism_v2/mechanism_v2_qwen14b.json`
  (expected id `si_mech_v2_qwen14b-hf-3b109d8eb9`).
* Any fails → stop and report. There is no further revision in this session.
* The pilot does not test H1–H3, and no pilot number may change the main design.

## 6. Power (design-only; assumptions, not pilot estimates)

| test | δ = 0.05 | 0.10 | 0.15 | 0.20 | source |
|---|---|---|---|---|---|
| H1 (base WA 0.40 / 0.20) | 0.30 / 0.35 | 0.74 / 0.80 | 0.95 / 0.95 | ≥ 0.99 | `reports/mechanism_v1_design/power_h1.json` (design unchanged) |
| H2 (base WS 0.10 / 0.20) | 0.74 / 0.61 | 0.99 / 0.96 | 1.00 | 1.00 | `reports/mechanism_v2_design/power_h2_h3.json` |
| H3 (NL label effect 0) | 0.21 | 0.59 | 0.83 | 0.98 | same |

Type-I rates in simulation were 0.02–0.055.

**Detectable effects (≈ 80% power):**
* H1: δ ≈ 0.10–0.12;
* H2: δ ≈ 0.06–0.07;
* H3: δ ≈ 0.14–0.15.

A non-significant H1 is reported as "no evidence of a labelling effect ≥ about 0.12", never as "no effect". The
sample size is fixed and is not changed after the pilot.

## 7. Runtime

* Pilot: about 35–45 min (v1 pilot: 34 min at 1,024).
* Main: projected by G4 from the pilot. The design-time estimate from the v1 pilot is 3.4 h at 1,024 and ≤ 3.8 h
  at 1,536.
* Each run is resumable with the identical command.
* Runs are strictly sequential with every other GPU job.
