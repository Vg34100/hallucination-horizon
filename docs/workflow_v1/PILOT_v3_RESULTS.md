# Experiment 4b: workflow wf3 corrected feasibility pilot. RESULTS (calibration only; not paper evidence)

**Verdict: PASS. All pre-specified criteria P0–P4 pass** on fresh calibration states (`DESIGN_v3.md` §5, frozen
before the run). The pilot was run once; no criterion or protocol element was changed after launch.

## 1. Provenance

| item | value |
|---|---|
| main pilot | `results/workflow_v3/pilot/wf3_pilot_qwen14b-3eb6757262`: `workflow_calib_v3` (24 fresh states) × 4 formats × 5 = 480 generations; 2026-10-16 11:37–11:56 PDT (**19 min**) |
| attribution arm | `results/workflow_v3/attribution/wf3_prompt_attribution_qwen14b-0ec7d76938`: the first 12 `workflow_calib_v2` states × 4 × 5 = 240; 11:56–12:06 |
| launch | commit `b6ce12f`, clean tree; one tmux sequence (prefix check → pilot → arm); log `~/pilot_logs/wf3_pilot_20261016_113616.log` |
| model | Qwen2.5-14B @ `cf98f3b3…`, NF4, `per_row_seeded_batch/v2` batch 5, T 0.7, top-p 0.95, **2,048 tokens**. The load fingerprint `d497f945…` differs from wf2's `cb0f3a0f…` **only** through `max_new_tokens` (checked by diffing the provider metadata) |
| integrity (P0) | `verify_pilot.py`: **PASS** for both runs. Complete cells; 0 state, prompt-hash, seed, re-parse or re-score mismatches; every legal label verbatim in every format |
| raw data | read-only; `reports/workflow_v3_pilot/raw_results.SHA256SUMS`; archive `~/pilot_archive/wf3_pilot_and_attribution_raw.tar.gz` |
| prefix check | 5/5 rows token-identical at 1,024 vs 2,048 (`prefix_check.json`). No row exceeded 1,024 tokens, so the truncation branch itself was not exercised |

## 2. Pre-specified criteria (main pilot, `workflow_calib_v3`)

| id | result | pass |
|---|---|---|
| P0 integrity | all checks pass | ✔ |
| P1 parse failure ≤ 0.10 per format | NL **0.000**, JSON **0.000**, KV **0.000**, predicates **0.000** | ✔ |
| P2 optimal above the uniform-legal baseline | 0.671 vs 0.291; +0.380 [0.274, 0.479] | ✔ |
| P3 optimal ≤ 0.95 | 0.671 | ✔ |
| P4 truncation ≤ 5% | **0.000** (480/480 end with EOS; max 513 tokens) | ✔ |

## 3. Descriptive results (24 states; not tests; not used to choose anything)

| format | optimal | suboptimal | dead end | illegal | parse failure | mean / max output tokens |
|---|---|---|---|---|---|---|
| natural language | 0.767 | 0.067 | 0.158 | 0.008 | 0 | 151 / 360 |
| JSON | 0.658 | 0.125 | 0.200 | 0.017 | 0 | 153 / 398 |
| key-value | 0.650 | 0.150 | 0.192 | 0.008 | 0 | 152 / 405 |
| predicates | 0.608 | 0.100 | 0.283 | 0.008 | 0 | 203 / 513 |

* Optimal rate by d0: 3 → 0.865; 4 → 0.508; 5 → 0.375; 6 → 0.560; 7 → 0.850 (the cell sizes for d0 5 and 7 are 40
  and 20 samples).
* **Matched-state excess** (24 states; descriptive only):
  * exact +0.035 [−0.004, 0.079], permutation p = 0.011;
  * quality +0.021 [−0.015, 0.058].
  * By the pre-registered rule this pilot cannot test the hypothesis. The evaluation design (`EVAL_v1_SPEC.md`)
    was **not** sized or altered from this number.
* Illegal moves: 5 in total (3 unmet prerequisite, 1 missing permission, 1 unaffordable grant).

## 4. Does the new prompt improve output compliance? Attribution (pre-specified, descriptive)

**Budget.**
* No wf3 output in either run exceeded 513 tokens.
* The 1,024-token counterfactual therefore equals the observed result: truncation is 0 at both budgets.
* **The 2,048 budget had no effect on these outputs.** Every improvement comes from the prompt.

**Prompt.** Paired by (state, format) on the 12 `workflow_calib_v2` states, both arms at 1,024 tokens; wf3 − wf2,
with a state-bootstrap 95% CI:

| quantity | wf2 | wf3 | difference |
|---|---|---|---|
| parse failure | 0.133 | 0.000 | **−0.133 [−0.175, −0.088]** |
| answer-format failure among completed outputs | 0.104 | 0.000 | −0.100 [−0.146, −0.054] |
| truncation at 1,024 | 0.033 | 0.000 | −0.033 [−0.062, −0.008] |
| optimal | 0.633 | 0.800 | **+0.167 [+0.079, +0.250]** |
| illegal | 0.117 | 0.008 | (descriptive) |
| dead end | 0.046 | 0.108 | (descriptive) |
| mean output tokens | 444 | 166 | (descriptive) |

Per-format parse failure fell from wf2 NL 0.150 / JSON 0.067 / KV 0.100 / predicates 0.217 to 0 in every format.

## 5. Interpretation, including the unintended effect

1. **Compliance problem solved.** The one-action instruction removed both failure mechanisms of wf2: trailing
   plans and markdown or fence decoration, and long-trace truncation. It did so identically in every format.
2. **The prompt also changed the policy being measured, not only its formatting.**
   * Responses became about 2.7× shorter. The model now reasons about the *next step* rather than writing out
     a full plan.
   * Illegal moves almost disappeared (0.117 → 0.008), while dead-end choices doubled (0.046 → 0.108). These are
     legal actions that make the goal unreachable, typically spending scarce credits or triggering a revocation.
   * Overall optimality **rose** (+0.17 on matched states).
   * This is a legitimate, documented property of the wf3 interface: the instruction asks for "the single next
     action", which is the construct we measure.
   * The paper must say that wf2 and wf3 elicit different reasoning lengths, and that **results are specific to
     the wf3 prompt.** No cross-version comparison of workflow rates is valid.
3. **The format ranking shifts**, but this is descriptive and from only 24 states. NL is best (0.767), and
   predicates is worst, with the most dead ends (0.283) and the longest outputs.
4. **The budget change was unnecessary in hindsight.** It is kept for the evaluation because the frozen design
   specified it before the data, and it costs nothing when outputs are short.

## 6. Decision

Under `DESIGN_v3.md` §5, all of P0–P4 pass, so the domain proceeds to the frozen evaluation:
* `EVAL_v1_SPEC.md`: a fresh 200-state bank and a placebo negative control. It is frozen at `2200cdb` and queued
  (`reports/workflow_eval_v1/launch.sh`).

The bank's F2 failure on `calib_v3` (0.418) was handled by the pre-data amendment:
* the evaluation generator was re-selected on design-only banks (setting L; pooled F2 0.318, upper bound 0.366);
* the evaluation bank itself has F2 = 0.343.
