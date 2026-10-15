# Phi-4 independent-model replication of POC v2

Status: **written 2026-10-14 (local; 2026-10-15 UTC), before any Phi-4 output exists**, whether calibration,
smoke or evaluation. The gate rules in §2 and the analysis in §4 are fixed before the gate runs. The launch
decision in §3 follows mechanically from the gate result.

## 1. Question

Does the POC v2 matched-state effect replicate in a model family that played no part in interface calibration?
The effect is cross-serializer action disagreement above same-serializer resampling disagreement, when
information-equivalent observations are certified.

* Qwen2.5-14B-Instruct result: excess +0.061 [+0.046, +0.077], p < 0.001 (`reports/poc_v2/RESULTS_REPORT.md`).
* This experiment changes **only the model**. Same bank, serializers, prompt, parser, sampling, sampler, seed
  formula and analysis.

## 2. Compatibility checks and competence gate (CALIBRATION ONLY)

Model: `microsoft/phi-4`.
* Revision pinned: `2db69c1c3e91a05d2c64a3185acfbaf36f744e25`, checked against the HF API on 2026-10-15.
* MIT licence, not gated.
* Loaded with NF4 4-bit quantization, bf16 compute and double quantization: the same `hf` block as Qwen apart from
  the repo and revision.

Steps, in order. Any failure stops the sequence and is reported.

1. **Preflight** (`check-models`, no weights loaded). Record:
   * the tokenizer class, chat-template SHA-256, EOS and pad ids;
   * the model-card generation defaults that are *not* applied.
2. **Exact-input audit** (`benchmarks/input_audit.py --chat-format phi4_chatml`) on consumed calibration states.
   It checks:
   * one user turn, no system turn (Phi-4's template adds none) and the assistant header at the end;
   * that the user content equals the experiment prompt byte for byte;
   * lossless tokenisation;
   * no leaked planning words;
   * that all four v2 serializers decode to identical facts.

   The marker table is the only tooling change (`CHAT_FORMATS`). Qwen's table is unchanged.
3. **Sampler checks** (`benchmarks/batching.py` on the consumed `final_competence_v1` bank):
   * (A) the batch-1 custom loop is token-identical to `generate()`;
   * (C) the batched path is deterministic for fixed seeds;
   * (D) the result is invariant to group size;
   * (E) a row is independent of its companion rows.

   **Required:** C, D and E all true, and A identical in at least 7 of 8 cases. One divergence would be tolerated
   only with a documented numerical cause.
   Then `benchmarks/batch_numerics.py` measures the TV distance between batch-1 and batch-5 next-token
   distributions. It is reported only, not gated, as for Qwen.
4. **Fresh gate bank** `final_competence_v3`:
   * 40 states, seed 20261015;
   * the same generator settings as `final_competence_v2`;
   * excludes **every** earlier bank, including `poc_v2` and `rollout_v1`;
   * read-only; SHA-256 in its manifest.

   It is never used for anything except this gate.
5. **Gate** = the unchanged `final_competence_gate/v1` (`configs/final_competence/gate_v1.json`, SHA-256
   `84612f3a…`), on two paths:
   * the sequential path (`configs/phi4/final_competence_phi4.json`);
   * the exact batched paper path (`configs/phi4/final_competence_phi4_batched.json`).

   Both use the frozen candidate interface that Qwen2.5-14B passed: `natural_language_yup_legal@v1`,
   `brief_reasoning_final/v1`, `final_line/v1`, T 0.7, top-p 0.95, 1024 tokens, 5 samples per state.

   **Pass rule: both runs pass all six criteria.**

   Criteria:
   * parse failures ≤ 0.10;
   * optimal-action rate ≥ 0.75;
   * invalid-action rate ≤ 0.10;
   * the CI lower bounds of model − best constant, model − marginal-matched and tracking index T are all > 0.

## 3. Decision rules (fixed now)

* **Gate fails** (on either path):
  * Do not run the replication.
  * Report the failing criteria and diagnose the failure on the calibration outputs only: parse failures,
    truncation, invalid moves, direction errors.
  * Do not change the serializers, prompt, parser, temperature or token budget to make Phi-4 pass.
  * Recommend whether the pre-identified backup (`google/gemma-3-12b-it`, `docs/rollout_v1/REPLICATION_PLAN.md`)
    is justified.
* **Gate passes:**
  * Run `configs/phi4/poc_v2_phi4.json`: 200 `poc_v2` states × 4 serializers × 5 samples = 4,000 generations,
    in one detached tmux session, with no interim look at scientific results.
  * **Cost rule:** estimate GPU hours from the batched gate (mean batch latency × 800 batches + load). If the
    estimate is more than 1.5× the Qwen run (6.4 h), i.e. above 9.6 h, ask the user before launching.
* **Nothing from `poc_v2` is used to choose any Phi-4 setting.** No Phi-4 output on `poc_v2` exists before
  launch.

## 4. Analysis (pre-specified)

Analysis `poc_analysis/v4`, the code used for Qwen, run unchanged on the Phi-4 run directory:

| label | quantity |
|---|---|
| PRIMARY | exact-action excess (cross − same), counting parse failures as a category; state-clustered bootstrap CI (B = 2000); one-sided state-stratified permutation test (1000) |
| SECONDARY | decision-quality excess; optimal-action retention; optimality spread; JS against its permutation null; optimal / illegal / parse-failure rates by serializer; unique / tied / direct / detour subsets |
| SUPPLEMENTARY | parse failures and truncations by serializer; token counts; well-formed-only excess; state-level distribution of the excess |

**Replication criterion (fixed now).** The effect *replicates* if the PRIMARY one-sided p < 0.05 **and** the
95% CI lower bound is above 0. A positive but non-significant estimate is reported as "not replicated at this
sample size", not as evidence of absence. The magnitude is compared with Qwen descriptively.

**Cross-model analyses (SECONDARY-CROSS-MODEL; computed on the two frozen runs after Phi-4 completes):**

1. **Excess difference**, Phi-4 − Qwen. Paired by state (same 200 states), with a state-clustered bootstrap CI.
   Descriptive: no directional hypothesis.
2. **Agreement of the format ranking.** Each model's four optimal rates, and their per-state Spearman
   correlation. Descriptive.
3. **Wrong-axis replication test (H-axis).** POC v2 found this exploratorily for Qwen. For Phi-4 it is a fresh,
   pre-specified test.
   * Population: unique-optimal states whose optimal action is vertical (N or S).
   * Quantity: the share of *parsed* actions on the horizontal axis (E/W) per (state, serializer).
   * H-axis: the mean over the three structured formats exceeds natural language.
   * Statistic: the state-mean of (mean structured − NL) wrong-axis share.
   * Test: a one-sided state-clustered bootstrap CI (95% lower bound > 0).
   * Control: the same quantity on horizontal-optimal unique states, where the wrong axis is N/S. It is
     reported, not tested.
   * This test is *not* evidence for a reasoning mechanism. The causal test is the separate mechanism
     experiment (`docs/mechanism_v1/`).

## 5. Integrity

* **Run id.** The content-addressed run id comes from the frozen evaluator. The expected id and all hashes go
  into `launch_manifest.json` before launch.
* **Raw data.** The raw run directory is made read-only after completion; SHA-256 manifest; tarball archive.
  Analysis is written elsewhere (`results/state_interface/phi4_replication_analysis/`).
* **No interim inspection.** During the run, only progress counts, errors and memory are checked. No outcome
  fields.

## 6. Known limitations (stated before data)

* The interface was calibrated on Qwen (NL only). Phi-4 is independent of that calibration, which is the point,
  but the NL-calibration confound for format *rankings* still applies.
* NF4 quantization; one temperature.
* Phi-4's own model card suggests its own chat format. We use the tokenizer's chat template with a single user
  turn, as for Qwen.
