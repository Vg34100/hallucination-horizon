# Experiment 3: Phi-4 independent-model replication of POC v2. RESULTS

**Verdict: NOT REPLICATED.** The pre-registered criterion (one-sided p < 0.05 **and** 95% CI lower bound > 0)
fails. Phi-4's matched-state excess disagreement is close to zero, and its CI excludes the Qwen effect size.

## 1. Provenance

| item | value |
|---|---|
| run | `results/state_interface/phi4_replication/si_poc_v2_phi4-hf-7361c55817` (read-only) |
| identity hash | `7361c558…`, equal to `launch_manifest.json` |
| launch | 2026-10-14 22:25 PDT from commit `b5d1cc4`, clean tree (`sessions.jsonl`: `dirty: false`) |
| finished | 2026-10-15 04:11 PDT (5 h 46 min); exit code 0 |
| model | `microsoft/phi-4` @ `2db69c1c…`, NF4/bf16, `per_row_seeded_batch/v2` batch 5, T 0.7, top-p 0.95, 1,024 tokens |
| design | the 200 frozen `poc_v2` states × 4 v2 serializers × 5 samples = 4,000 generations. Identical to Qwen POC v2 except for the model |
| verification | `reports/phi4_replication/verify_run.py` → `docs/phi4_replication/run_verification.json`: PASS. 4,000/4,000 cells, all `ok`, seeds follow the frozen formula, no duplicates, one load fingerprint, uniform settings |
| independent re-derivation | all 4,000 raw outputs re-parsed with the frozen `final_line/v1` parser, re-scored against `poc_v2` ground truth and prompt hashes re-checked: **0 mismatches** |
| checksums / archive | `docs/phi4_replication/raw_results.SHA256SUMS`; `~/phi4_archive/phi4_si_poc_v2_phi4-hf-7361c55817_raw.tar.gz` (+ console log) |
| analysis | frozen `poc_analysis/v4`, unchanged; B = 2000 state bootstrap, 1000 permutations. Workspace `results/state_interface/phi4_replication_analysis/…` (read-only symlinks); tracked copy `reports/phi4_replication/analysis_frozen/` |
| inference path (audit P1) | all four serializer conditions share the same batch-5 `per_row_seeded_batch/v2` path. Batch-1 and batch-5 decoding differ at the token level (`results/state_interface/phi4_compat/batch_numerics/batch_numerics.json`), so the measured policy is Phi-4 *on this batch-5 inference stack*; this affects all conditions equally and does not bias the excess |
| cross-model | pre-specified `reports/phi4_replication/cross_model.py` → `reports/phi4_replication/cross_model.json` |

## 2. Primary and secondary results, Phi-4 vs Qwen (same 200 states)

Brackets are 95% state-bootstrap CIs. Qwen values come from `reports/poc_v2/analysis_frozen/report.md`.

| quantity | Qwen2.5-14B | **Phi-4** |
|---|---|---|
| same-format exact disagreement | 0.356 [0.329, 0.383] | 0.266 [0.236, 0.296] |
| cross-format exact disagreement | 0.417 [0.388, 0.447] | 0.270 [0.239, 0.302] |
| **exact-action excess (PRIMARY)** | **+0.061 [0.046, 0.077], p = 0.001** | **+0.004 [−0.002, 0.011], p = 0.101** |
| decision-quality same / cross | 0.284 / 0.341 | 0.186 / 0.189 |
| decision-quality excess | +0.058 [0.043, 0.075], p = 0.001 | +0.003 [−0.003, 0.009], p = 0.171 |
| well-formed-only excess (supplementary) | +0.064 [0.048, 0.080] | +0.006 [−0.001, 0.013] |
| mean pairwise JS vs permutation null | 0.206 vs null 0.149, p = 0.001 | 0.098 vs null 0.095, p = 0.174 |
| optimal retention, same → cross | 0.831 → 0.791 | 0.905 → 0.902 |

**Cross-model (pre-specified, paired by state).**
* Excess difference, Phi-4 − Qwen: **−0.057 [−0.073, −0.040]** exact; **−0.055 [−0.073, −0.039]** decision
  quality. Phi-4's matched-state sensitivity is clearly smaller than Qwen's.
* Per-state Spearman correlation of optimal rates between models, by format: NL 0.60 [0.49, 0.71], KV 0.50
  [0.37, 0.61], predicates 0.41 [0.29, 0.53], JSON 0.38 [0.24, 0.49]. The two models find the same states hard to
  a moderate degree.

### Action quality by serializer

| serializer | Qwen optimal | **Phi-4 optimal** | Qwen invalid | Phi-4 invalid | Qwen parse fail | Phi-4 parse fail |
|---|---|---|---|---|---|---|
| natural language | 0.834 | **0.865** [0.831, 0.897] | 0.021 | 0.011 | 0.010 | 0.030 |
| JSON | 0.696 | **0.845** [0.806, 0.877] | 0.021 | 0.010 | 0.021 | 0.024 |
| key-value | 0.699 | **0.858** [0.820, 0.893] | 0.046 | 0.013 | 0.041 | 0.024 |
| predicates | 0.602 | **0.801** [0.762, 0.837] | 0.150 | 0.028 | 0.037 | 0.048 |
| all | 0.708 [0.669, 0.746] | **0.842** [0.807, 0.873] | 0.060 | 0.015 | 0.027 | 0.032 |

* Format spread in optimal rate: Qwen 0.232 (NL − predicates); **Phi-4 0.064**.
* Truncations at 1,024 tokens: Phi-4 106 (2.7%; predicates 39); Qwen 86.
* Mean output tokens: Phi-4 429–486 by format; Qwen 307–409.

### Competence by subgroup

| subgroup | Qwen optimal | Phi-4 optimal | Qwen excess | Phi-4 excess (p) |
|---|---|---|---|---|
| direct (130) | 0.804 | 0.929 | +0.064 | +0.008 [0.000, 0.016] (p = 0.034) |
| **detour (70)** | 0.529 | **0.681** | +0.055 | −0.002 [−0.014, 0.010] (p = 0.63) |
| unique optimal (149) | 0.653 | 0.812 | +0.069 | +0.003 (p = 0.20) |
| tied optimal (51) | 0.867 | 0.929 | +0.037 | +0.009 (p = 0.17) |

Subgroup tests are descriptive.

* The direct-subgroup p = 0.034 is one of several subgroup tests with no multiplicity correction. Its estimate is
  very small (+0.008), so it is **not** evidence of replication.
* The gate showed weak Phi-4 detour competence (about 0.43 on 12 calibration states). On the 70 evaluation detour
  states Phi-4 reaches 0.681, above Qwen's 0.529.

### Pre-specified wrong-axis test (H-axis; SECONDARY-CROSS-MODEL)

The quantity is the share of parsed actions on the wrong axis: mean over the structured formats minus NL.

| | vertical-optimal (74 states; tested) | horizontal-optimal control (75 states) |
|---|---|---|
| Qwen (reference) | +0.280 | +0.080 |
| **Phi-4** | **+0.026 [0.005, 0.048]** (one-sided lower bound 0.009 > 0, so formally "supported") | +0.030 [0.000, 0.060] |

No states were dropped for having zero parsed actions.
* **Interpretation.** The pre-specified criterion is met, but the effect is about **10× smaller than Qwen's**,
  and it is of the **same size as the horizontal control**.
* For Phi-4, then, there is a small general structured-format penalty, not the vertical-specific axis confusion
  seen in Qwen.
* This is not evidence for any reasoning mechanism.

## 3. Interpretation (fixed rules applied; no post-hoc rescue)

1. **The primary effect does not generalise to Phi-4.**
   * The excess estimate is +0.004. Its 95% CI upper bound (0.011) is about 5.5× below Qwen's point estimate, and
     the paired difference CI excludes 0.
   * Under the spec this is "not replicated at this sample size". Because the CI is narrow, it is also positive
     evidence that Phi-4's matched-state sensitivity is **much smaller** than Qwen's, not merely undetected.
2. **The effect is model-dependent.**
   * Qwen's sensitivity was large: format spread 0.23 in optimal rate; predicates invalid 15%.
   * Phi-4 is more competent overall (0.842 vs 0.708) and nearly format-invariant at matched states.
   * The data cannot say whether this is because of Phi-4's training, its higher competence, or its independence
     from the NL-tuned interface calibration.
3. **A small structured-format penalty remains, as description only.** Predicates is Phi-4's weakest format
   (0.801 vs 0.845–0.865), with the most parse failures and invalid moves.
   * The excess estimand is a squared distance between action distributions, so marginal shifts of about 0.05
     contribute almost nothing.
   * The excess measures distributional sensitivity beyond resampling, not mean differences in quality. A
     pre-specified paired test of format differences in optimal rate does not exist for Phi-4, and none was added.
4. **Exploratory (offline mitigation, unchanged script).** Cross-format agreement correlates with optimality at
   Spearman 0.70 in Phi-4 too, although Phi-4 has about zero excess.
   * This supports the audit's caution (E3): that correlation is largely mechanical and is **not** a finding.
   * Cross-format majority voting gains nothing for Phi-4: +0.005 [−0.001, 0.011] over the mean single-format
     vote.

## 4. Consequences for the paper

* The matched-state excess is **real and large for Qwen2.5-14B** (POC v2), replicated on fresh states for Qwen
  (rollout v1 S9: +0.068), and linked to closed-loop success for Qwen.
* It is **not a general property of 14B instruction models**: Phi-4 shows almost none.
* The honest claim is therefore:
  * the protocol detects interface sensitivity when it exists;
  * it bounds it tightly when it does not;
  * the degree of sensitivity differs across models.

  Evaluations that use a single serializer can rank or score models differently for reasons that are
  model-specific.
* This weakens any general "LLM agents are interface-sensitive" message. It strengthens the case for
  per-model measurement, which is what the protocol provides.
* It is consistent with Wong et al. reporting format effects on Phi-4 at the *episode* level, though not
  directly comparable: their formats are not information-equivalent.
* **A third model family** would be needed to say whether Qwen or Phi-4 is the typical case.
