# Workflow evaluation v1 (wf3, Qwen2.5-14B): RESULTS

**Frozen spec:** `EVAL_v1_SPEC.md` (commit `2200cdb`, before any evaluation output).
**Frozen analysis:** `reports/workflow_eval_v1/analysis.py` (sha `aa60c05a…`, unchanged).
**Pre-registered verdict:**
* **H-W1 SUPPORTED.**
* **The negative control NC1 is also positive**, so by the spec's own rule (§3) H-W1 cannot be read as pure format
  sensitivity.
* **NC2, real format pairs vs the placebo pair, is NOT significant.**

## 1. Provenance and integrity

| item | value |
|---|---|
| run | `results/workflow_eval_v1/wf3_eval_v1_qwen14b-b1f8cf3169` (expected id ✔) |
| design | 200 fresh states (`workflow_eval_v1`, sha `db592c76…`) × 5 serializers (NL, JSON, KV, predicates, placebo `json_keyorder`) × 5 samples = 5,000 single-step generations; Qwen2.5-14B @ `cf98f3b3…`, NF4, `per_row_seeded_batch/v2` batch 5, T 0.7, top-p 0.95, 2,048 tokens, prompt `wf_brief_reasoning_final/v3` |
| session 1 | 2026-10-16 12:43–14:38 PDT; 3,205 rows. Stopped by a WSL/Windows shutdown at 14:39; not a model or runner error |
| interruption audit (before resuming) | 641 complete 5-sample cells, forming a contiguous prefix in the planned order; seeds, prompt hashes and fingerprint all correct; 0 errors. No outcome field was read |
| session 2 | 2026-10-21 10:06–13:03 PDT; resumed with the identical launcher and command (preflight ok: config, bank, HF check, clean tree). Only the 1,795 missing rows were generated; completed cells were neither discarded nor regenerated |
| verification | `reports/workflow_v2_pilot/verify_pilot.py` → `reports/workflow_eval_v1/verification.json`: **PASS**. 5,000/5,000; 0 state, prompt-hash, seed, re-parse or re-score mismatches; every legal label verbatim; one load fingerprint `d497f945…`; 5 distinct prompts per state. A separate count gave 1,000 pools × 5, 0 duplicate (pool, index) pairs, and 0 missing |
| stop reasons | 4,999 `eos`, 1 `length` (a JSON sample; counted as a parse failure, never repaired) |
| runtime | about 1.9 h (session 1) + 2.95 h (session 2) = **4.9 h** (cap 8 h). Session 2 averaged 29.5 s per batch vs 10.8 s in session 1, with the same output lengths (156 vs 161 tokens); probably GPU memory pressure from host processes after the restart. The outputs are unaffected: per-row seeds and one fingerprint |
| raw data | read-only; `reports/workflow_eval_v1/raw_results.SHA256SUMS`; archive `~/pilot_archive/wf3_eval_v1_qwen14b-b1f8cf3169_raw.tar.gz` (sha in `raw_results.SHA256SUMS.archive`), plus the console log |

## 2. Pre-specified results (`reports/workflow_eval_v1/analysis_results.json`)

95% percentile state-bootstrap CIs; one-sided state-stratified permutation p-values (1,000 permutations, minimum
attainable 0.001).

| test | same-format | cross-format | **excess** | 95% CI | p (one-sided) | verdict |
|---|---|---|---|---|---|---|
| **H-W1 primary**: exact action, 4 formats | 0.274 | 0.301 | **+0.028** | [0.018, 0.039] | 0.001 | **supported** (p < 0.05 and CI lower bound > 0) |
| H-W2: decision-quality category | 0.250 | 0.280 | +0.030 | [0.019, 0.040] | 0.001 | positive |
| **NC1**: placebo pair {JSON, JSON key order}, exact | 0.236 | 0.252 | **+0.017** | [0.004, 0.031] | 0.007 | **positive (CI lower bound > 0)** |
| NC1: placebo pair, quality | 0.214 | 0.233 | +0.019 | [0.005, 0.034] | 0.001 | positive |
| **NC2**: mean primary-pair excess − placebo-pair excess | — | — | **+0.011** | [−0.005, +0.026] | 0.090 (sign-flip) | **not significant** |
| well-formed-only exact excess | 0.273 | 0.301 | +0.028 | [0.017, 0.038] | 0.001 | unchanged; parse failures play no role |

**Strata** (descriptive):
* exact excess at d0 3–4: +0.027 [0.016, 0.040], 128 states; at d0 5–7: +0.029 [0.010, 0.050], 72 states.
* states with a dead-end action: +0.030 [0.019, 0.041], 180 states; states without one: +0.008 [−0.013, 0.030],
  20 states.

### Rates by serializer (state-bootstrap 95% CIs)

| serializer | optimal | suboptimal | dead end | illegal | parse failure | mean output tokens |
|---|---|---|---|---|---|---|
| natural language | **0.807** [0.767, 0.845] | 0.078 | **0.111** [0.079, 0.146] | 0.004 | 0.000 | 151 |
| JSON | 0.748 [0.704, 0.791] | 0.063 | 0.165 [0.124, 0.205] | 0.023 | 0.001 | 158 |
| JSON, key order (placebo) | 0.735 [0.686, 0.785] | 0.078 | 0.173 [0.132, 0.216] | 0.014 | 0.000 | 140 |
| key-value | 0.730 [0.683, 0.775] | 0.097 | 0.154 [0.115, 0.193] | 0.019 | 0.000 | 159 |
| predicates | **0.690** [0.648, 0.730] | 0.108 | **0.183** [0.146, 0.223] | 0.019 | 0.000 | 188 |

**Exact baselines (optimal rate):**
* uniform over legal actions 0.300;
* uniform over the catalogue 0.100;
* the first legal action in catalogue order 0.345.

Every format is far above these.

## 3. Exploratory analyses (post hoc; `reports/workflow_eval_v1/exploratory.py`)

These were written after the frozen analysis had been read. They are not confirmatory and use no multiplicity
correction (14 rate comparisons).

**E1. Paired optimal-rate differences** (per state; bootstrap CI):

| pair | Δ optimal | Δ dead end |
|---|---|---|
| NL − predicates | **+0.117 [+0.079, +0.156]** | −0.072 [−0.100, −0.043] |
| NL − KV | +0.077 [+0.042, +0.111] | −0.043 [−0.067, −0.020] |
| NL − JSON | +0.059 [+0.024, +0.094] | −0.054 [−0.079, −0.029] |
| JSON − predicates | +0.058 [+0.017, +0.099] | −0.018 [−0.045, +0.010] |
| KV − predicates | +0.040 [−0.001, +0.081] | −0.029 [−0.057, −0.001] |
| JSON − KV | +0.018 [−0.018, +0.051] | +0.011 [−0.014, +0.035] |
| **placebo: JSON − JSON key order** | **+0.013 [−0.020, +0.048]** | −0.008 [−0.032, +0.016] |

**E2. Exact excess per format pair:**
* NL|JSON +0.025; NL|KV +0.018; NL|predicates +0.037; JSON|KV +0.022; JSON|predicates +0.035;
  KV|predicates +0.030.
* **Placebo +0.017** [0.003, 0.031].
* Only the pairs involving predicates clearly exceed the placebo in point estimate. All CIs overlap the placebo's.

**E3. Per-state optimal-rate spread:**
* across the 4 formats: 0.343 [0.306, 0.377];
* placebo |JSON − JSON key order|: 0.149 [0.124, 0.176].

These are not on a common scale (a 4-way range vs a 2-way difference), so E3 is descriptive.

## 4. Interpretation

1. **The matched-state excess appears in a second, non-spatial domain, but it is about half the gridworld size.**
   * Workflow: +0.028. POC v2 gridworld: +0.061; same model, same estimator.
   * The CIs do not overlap.
   * The domains, prompts and difficulty differ, so this is a contrast, not a test.
2. **The estimator also responds to a semantically null change.**
   * Reordering the JSON keys (the same JSON value) produced a significant excess of +0.017. That is about 60% of
     the H-W1 effect.
   * The pre-registered comparison NC2, real format pairs minus the placebo pair, is +0.011 and not significant
     (p = 0.09).
   * **So the pre-registered evidence does not show that information-equivalent format changes alter the
     next-action *distribution* more than an arbitrary surface perturbation of the same format.**
   * This is a negative finding for the strong reading of H-W1, and it applies equally to the uncalibrated POC v2
     estimate. POC v2 had no placebo arm, so its +0.061 has no measured floor.
3. **The format does change *decision quality*, and the placebo does not (exploratory).**
   * Optimal rates: NL 0.807 > JSON 0.748 ≈ KV 0.730 > predicates 0.690.
   * Dead ends mirror this: NL 0.111 vs predicates 0.183.
   * NL − predicates is +0.117 with a CI far from 0, while the placebo difference is +0.013 [−0.020, 0.048].
   * The ordering (NL best, predicates worst) matches the gridworld POC v2 (NL 0.834 … predicates 0.602) and the
     rollout success ordering.
   * Because this comparison is post hoc, it is a **hypothesis for confirmation**, not a confirmatory result.
4. **What reflects the observation format, and what the shared wf3 prompt and response protocol?**
   * The instruction, wrapper, parser, decoding and states are byte-identical across the five serializers
     (certified). So every *within-run* difference between formats is caused by the observation rendering, given
     the wf3 protocol.
   * The wf3 prompt sets the *regime* in which those differences are measured. The attribution arm
     (`PILOT_v3_RESULTS.md` §4) showed that wf3 shortened reasoning about 2.7×, cut illegal moves and raised dead
     ends relative to wf2.
   * The size, and possibly the ranking, of the format effects may depend on that regime. **We have no
     prompt × format design**, so no claim is made beyond wf3.
   * Parse failures are essentially 0 (1/5,000), so **none of the format effects come from answer-format
     compliance or truncation**. That was the confound that made wf2 unusable.
   * Predicates elicit longer outputs (188 vs 151 tokens) and the most dead ends. Whether output length mediates
     the quality gap is not tested.
5. **Power.**
   * The design detects an excess of about 0.02 with 80% power. NC2's CI upper bound is 0.026, so a
     format-beyond-placebo excess larger than about 0.026 is unlikely.
   * A smaller real difference cannot be excluded.

## 5. Consequences for the paper

* **Strengthened:** observation format changes Qwen's decision *quality* in a second, non-spatial domain, with zero
  parse-failure confound. The ranking matches the gridworld. This is exploratory and needs confirmation.
* **Weakened:** the paper's main estimator, the matched-state disagreement excess, is not specific to
  information-bearing format changes. A null key-order change produces about 60% of the workflow effect. Claims
  framed as "format changes the action distribution beyond resampling noise" must be qualified: the right null
  includes semantically irrelevant surface changes, not only resampling.
* **Needed:** a gridworld placebo arm (the same 200 POC v2 states, a key-order or whitespace-equivalent variant)
  to calibrate the +0.061. Also a confirmatory test of the format quality-gap pattern on fresh states, with a
  placebo floor written into the primary hypothesis.

**Not done:** the closed-loop episode component (spec §8; 4–6 GPU-h) still needs separate approval.
