# Phase 3 progress report (2026-10-15)

**Scope.** This report covers three experiments: the Phi-4 replication (Experiment 3), the workflow feasibility
pilot (Experiment 4) and the mechanism pilot (Experiment 5).

**How the work was done.**
* All three ran on Qwen2.5-14B or Phi-4 on one RTX 5080, strictly one GPU job at a time.
* Every pre-registered rule was applied unchanged.
* There was no interim look at any run.
* Frozen POC v2, rollout v1 and Phi-4 raw data were not modified.
* All work is committed locally on `phase3-replication`; nothing is pushed.
* **Neither larger follow-up experiment was launched.**

| experiment | verdict (pre-registered rule) | detail |
|---|---|---|
| 3. Phi-4 replication of POC v2 (4,000 gens) | **NOT REPLICATED** | `docs/phi4_replication/RESULTS_REPORT.md` |
| 4. Workflow `wf2` feasibility pilot (480 gens) | **FAIL**: P1 (all formats), P4; P2 and P3 pass | `docs/workflow_v1/PILOT_RESULTS.md` |
| 5. Mechanism v1 pilot (320 gens) | **NO-GO**: G1 fails in 1 of 8 cells; G2 passes | `docs/mechanism_v1/PILOT_RESULTS.md` |

---

## Experiment 3: Phi-4 independent-model replication

**Design.** The same 200 frozen `poc_v2` states, 4 serializers, 5 samples, prompt, parser and decoding as the Qwen
POC v2. Only the model changed.

**Provenance.**
* 4,000/4,000 `ok`; launched from commit `b5d1cc4` with a clean tree.
* Verified, read-only, checksummed and archived.
* An independent re-parse of all 4,000 outputs gave 0 mismatches.
* Frozen `poc_analysis/v4` was used unchanged.

### Statistics (95% state-bootstrap CIs)

| quantity | Qwen2.5-14B | Phi-4 |
|---|---|---|
| same-format / cross-format exact disagreement | 0.356 / 0.417 | 0.266 / 0.270 |
| **exact excess (primary)** | **+0.061 [0.046, 0.077], p = 0.001** | **+0.004 [−0.002, 0.011], p = 0.101** |
| decision-quality excess | +0.058 [0.043, 0.075] | +0.003 [−0.003, 0.009], p = 0.171 |
| JS divergence vs permutation null | 0.206 vs 0.149, p = 0.001 | 0.098 vs 0.095, p = 0.174 |
| optimal rate, all / direct / detour | 0.708 / 0.804 / 0.529 | 0.842 / 0.929 / 0.681 |
| optimal rate NL / JSON / KV / predicates | 0.834 / 0.696 / 0.699 / 0.602 | 0.865 / 0.845 / 0.858 / 0.801 |
| invalid-action rate NL / JSON / KV / predicates | 0.021 / 0.021 / 0.046 / 0.150 | 0.011 / 0.010 / 0.013 / 0.028 |
| parse-failure rate NL / JSON / KV / predicates | 0.010 / 0.021 / 0.041 / 0.037 | 0.030 / 0.024 / 0.024 / 0.048 |
| truncations (1,024 tokens) | 86 | 106 |

### Cross-model comparison (pre-specified, paired by state)

* **Excess difference, Phi-4 − Qwen:** −0.057 [−0.073, −0.040] exact; −0.055 [−0.073, −0.039] decision quality.
* **Per-state optimal-rate Spearman between the models:** NL 0.60, KV 0.50, predicates 0.41, JSON 0.38. The two
  models agree only moderately on which states are hard.
* **H-axis (wrong-axis) test:**
  * Phi-4 +0.026 [0.005, 0.048], formally "supported".
  * It is about 10× smaller than Qwen's +0.28 and equal to Phi-4's own horizontal control (+0.030).
  * So it is not vertical-specific. No states were dropped.

### Verdict

**NOT REPLICATED.**
* The narrow CI bounds Phi-4's matched-state sensitivity far below Qwen's. This is a positive finding of model
  dependence, not merely an absence of detection.

**Negative and limiting findings.**
* The direct-subgroup p = 0.034 is one uncorrected subgroup test with excess +0.008. It is not replication
  evidence.
* Exploratory: the agreement–optimality correlation (Spearman 0.70) appears in Phi-4 too, with zero excess. It is
  mechanical (audit E3) and is not to be reported as a finding.
* Format-ensemble voting gives nothing for Phi-4.

---

## Experiment 4: workflow (`wf2`) feasibility pilot

**Design.**
* `workflow_calib_v2`: 24 calibration states × 4 formats × 5 samples, single step.
* Qwen2.5-14B with the frozen POC v2 model spec and load fingerprint.
* Runtime 58 min (budget 90).

**Integrity.** PASS: 0 state, prompt-hash, seed, re-parse or re-score mismatches. Every legal-action label
appears verbatim in every format.

### Results against the pre-specified criteria

| criterion | result | pass |
|---|---|---|
| P1 parse failures ≤ 0.10 per format | NL 0.175, JSON 0.133, KV 0.108, predicates 0.192 | **✘** |
| P2 optimal above the random-legal baseline | 0.556 vs 0.286; +0.271 [0.182, 0.351] | ✔ |
| P3 optimal ≤ 0.95 | 0.556 | ✔ |
| P4 truncation ≤ 5% | 6.5% | **✘** |

**Descriptive** (24 states; not a test):
* exact excess +0.012 [−0.014, 0.043]; decision-quality excess +0.005;
* optimal NL 0.525, JSON 0.608, KV 0.608, predicates 0.483;
* optimal rate falls from 0.75 at d0 = 3 to 0.33–0.48 at d0 ≥ 5.

### Verdict

**FAIL. The domain is not ready for a frozen evaluation.**

**Problems** (exploratory diagnosis, written after the result):
* 31 of 73 parse failures are truncations: outputs average about 500 tokens.
* 42 put text after a well-formed `FINAL:` line:
  * 23 append the rest of the plan;
  * 8 use markdown bold;
  * 6 add code fences;
  * 5 are other variants.
* Excluding truncation, predicates would still fail P1 (0.142).
* No failure involved an unknown label, so the W1 label fix held.
* Illegal moves are mostly `RUN` with an unmet prerequisite (59/67; NL 25).

**Readiness.**
* The competence side is good: clearly above random, far from ceiling.
* The output interface is not good enough.
* Recommended calibration-only changes, **not applied**:
  1. a versioned prompt v3 saying the FINAL line holds only the next action, with nothing after it and no
     formatting;
  2. a workflow token budget of 2,048, fixed before data;
  3. the strict parser kept unchanged;
  4. a re-pilot on a *fresh* calibration bank with the same P1–P4.

---

## Experiment 5: mechanism v1 pilot

**Design.**
* 8 fresh unique-optimal gridworld states × 8 serializers × 5 samples. The serializers cross {NL, predicates} ×
  {y-up, y-down} × {bare, axis-labelled}.
* The frozen POC v2 interface, Qwen2.5-14B.
* Runtime 34 min (budget 60).

**Integrity.** PASS, and the re-parse gave 0 mismatches.

### Results

* **G1, parse failures ≤ 0.10 in every cell: FAIL.**
  * `predicates_yup_bare` 0.125 (5/40; 4 truncations).
  * `predicates_ydown_bare` 0.100.
  * Every other cell ≤ 0.075; NL ≤ 0.025.
* **G2, at least one predicates vertical wrong-axis choice: PASS (28).**

| counts | wrong-axis (WA) | wrong-sign (WS) |
|---|---|---|
| predicates, vertical-optimal | 28 | 9 |
| NL, vertical-optimal | 18 | 18 |
| predicates, horizontal-optimal | 21 | 12 |
| NL, horizontal-optimal | 28 | 5 |

* The frozen analysis was run only descriptively on 8 states (H1 0.00, H2 +0.01, H3 +0.05). This is **not a
  test**.
* Exploratory: NL y-down shows much more WA and a lower optimal rate (0.35–0.50) than NL y-up (0.68–0.70).

### Verdict

**NO-GO under the frozen rule. The main experiment is not justified as frozen.**
* The failure is narrow: one cell, by one sample.
* But it is format-dependent: predicates truncation.
* It would bias H1 towards the null, because parse failures are counted as neither WA nor WS.
* WA is plentiful, so the "measuring zeros" risk is gone.

**Options (user decision):**
1. stop the line;
2. a dated pre-data amendment (e.g. 1,536 tokens for all cells), then a re-pilot on a fresh bank, then the main
   run (about 3.4 h measured rate);
3. run as frozen, which is not recommended.

---

## How the contribution has changed

**Before this phase.**
* The headline was "LLM agents' actions at a fixed, information-equivalent state change with the observation
  format beyond resampling noise".
* Generality across models and domains was hoped for.

**Now.**
* The protocol detected a large matched-state effect in Qwen2.5-14B (POC v2, replicated on fresh rollout states).
* It bounded Phi-4's matched-state effect tightly near zero, with a significant model difference.
* The defensible contribution is therefore:
  * a **measurement protocol** (certified equivalence plus a resampling null), shown to discriminate between
    models;
  * a demonstration that interface sensitivity is **model-specific**, so single-serializer evaluations can
    mis-rank models for interface reasons.
* It is **not** "LLM agents are generally interface-sensitive".
* The cross-domain claim and the mechanism claim remain unestablished: both pilots failed their feasibility rules
  for interface/output reasons, not for competence.

### Evidence categories

| category | items |
|---|---|
| **Completed paper evidence** (frozen, pre-registered, full runs) | POC v2 Qwen exact excess +0.061 and decision-quality excess +0.058. Rollout v1 Qwen success format effect p = 0.007, SPL p = 0.001; success-excess S1 **not significant** (p = 0.16). Phi-4 POC v2: excess +0.004 [−0.002, 0.011], **not replicated**. Cross-model difference −0.057 [−0.073, −0.040]. Phi-4 per-format competence |
| **Independently replicated findings** | The Qwen matched-state excess on fresh states (rollout v1 single-step S9: +0.068 [0.035, 0.106]; same model, new states). **No finding has replicated across model families**: Phi-4 did not reproduce the excess or the vertical-specific axis effect |
| **Calibration-only findings** (not paper evidence) | Phi-4 gate pass. Workflow `wf2` design criteria F1–F5 pass. Workflow pilot: Qwen competent (0.556 vs 0.286) but P1/P4 fail. Mechanism pilot: decoding works, WA is frequent, G1 fails in one cell |
| **Exploratory analyses** (post hoc; not findings) | Agreement–optimality correlation (mechanical; E3). Format-ensemble voting. Workflow failure-mechanism diagnosis. Mechanism-pilot descriptive H1–H3 numbers and the NL y-down observation. Phi-4 direct-subgroup p = 0.034 |
| **Awaiting evaluation** (designed, not run) | Workflow: re-pilot (prompt v3 / token budget) → frozen gate → fresh evaluation bank → main run. Mechanism: decision on the go-rule failure (amendment and re-pilot, or stop) → 1,920-generation main run. A third model family, needed to say whether Qwen or Phi-4 is typical |

**Positioning consequence.** The novelty assessment (`NOVELTY_ASSESSMENT.md` §4) required (c) to replicate on
Phi-4 for a workshop-level claim of generality. It did not.
* The workshop-level contribution must be reframed as **"protocol + model-dependent sensitivity"**.
* A main-track claim would now need either:
  * the workflow domain showing the effect in Qwen with certified equivalence; or
  * a third model family showing Qwen-like sensitivity.

## Paste-ready update for the Drive registers

See `docs/research_phase3/DRIVE_UPDATE_2026-10-15.md`. Google Drive is not connected in this session, so the
text there is ready to paste.
