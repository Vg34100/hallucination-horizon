# Experiment 4: workflow (`wf2`) feasibility pilot. RESULTS

**Verdict: FAIL (not feasible as configured).**
* P1 fails in all four formats; parse failures are 0.108–0.192.
* P4 fails: 6.5% of samples truncated.
* P2 and P3 pass. Qwen is clearly competent on the task (0.556 optimal against a 0.286 random-legal baseline) and
  not at ceiling.

So the domain carries a usable decision signal, but the *output interface* is not reliable enough for a frozen
evaluation. **No frozen gate, evaluation bank or main workflow run should be built from this configuration.**

The pilot is calibration-only and is not paper evidence. Criteria P1–P4 were fixed on 2026-10-14, before any
output (`DESIGN_v2_AMENDMENT.md` §3), and were applied unchanged.

## 1. Provenance

| item | value |
|---|---|
| run | `results/workflow_v2/pilot/wf2_pilot_qwen14b-2b78db5048` (read-only; checksums `reports/workflow_v2_pilot/raw_results.SHA256SUMS`; archive `~/pilot_archive/wf2_pilot_qwen14b-2b78db5048_raw.tar.gz`, with console log) |
| launch / finish | 2026-10-15 10:17 → 11:16 PDT (3,488 s = **58 min**; budget 90 min); exit code 0; launched from commit `20a91cf`, clean tree |
| model | Qwen2.5-14B-Instruct @ `cf98f3b3…`, NF4/bf16, `per_row_seeded_batch/v2` batch 5, T 0.7, top-p 0.95, 1,024 tokens. Load fingerprint `cb0f3a0f482636fb`, identical to frozen POC v2 |
| design | `workflow_calib_v2` (24 calibration states, sha `d94a8ee3…`) × 4 `wf2` formats × 5 samples = 480 single-step generations; prompt `wf_brief_reasoning_final/v2`; parser `wf_final_line/v1` (strict, no fallback) |
| integrity | `reports/workflow_v2_pilot/verify_pilot.py` → `verification.json`: **PASS**. 480/480 cells, no provider errors, seeds follow the frozen formula, one fingerprint. 0 state mismatches against the bank; 0 prompt-hash mismatches against prompts rebuilt now; 0 re-parse and 0 re-score mismatches. Every legal-action label appears verbatim in every format's state text; 4 distinct prompts per state |
| criteria | `workflow.cli pilot-check` → `reports/workflow_v2_pilot/pilot_check.json` |
| descriptive | `workflow.cli analyze` → `reports/workflow_v2_pilot/analysis.json` |
| diagnosis | `reports/workflow_v2_pilot/diagnose_failures.py` → `failure_diagnosis.json` (**exploratory, written after seeing results**) |

## 2. Pre-specified criteria

| id | criterion | result | pass |
|---|---|---|---|
| P1 | parse failure ≤ 0.10 in each format | NL **0.175**, JSON **0.133**, KV **0.108**, predicates **0.192** | **✘** (all four) |
| P2 | pooled optimal > uniform-legal baseline, CI lower bound > 0 | 0.556 vs 0.286; difference +0.271 [0.182, 0.351] | ✔ |
| P3 | pooled optimal ≤ 0.95 | 0.556 | ✔ |
| P4 | truncation ≤ 5% | **6.5%** (31/480) | **✘** |

## 3. Descriptive results (not criteria; too small to test; not to be used to choose formats)

| format | optimal | suboptimal | dead end | illegal | parse failure | truncated | mean output tokens |
|---|---|---|---|---|---|---|---|
| natural language | 0.525 | 0.050 | 0.033 | 0.217 | 0.175 | 9 | 485 |
| JSON | 0.608 | 0.083 | 0.092 | 0.083 | 0.133 | 10 | 516 |
| key-value | 0.608 | 0.092 | 0.092 | 0.100 | 0.108 | 6 | 497 |
| predicates | 0.483 | 0.100 | 0.067 | 0.158 | 0.192 | 6 | 546 |

* **Matched-state excess** (24 states; descriptive):
  * exact: same 0.578, cross 0.590, excess **+0.012** [−0.014, 0.043], p = 0.21;
  * decision quality: +0.005 [−0.022, 0.037].

  This is not evidence for or against an effect: n = 24, and parse failures are a large share of the actions.
* Optimal rate falls with shortest distance d0:
  * d0 = 3 or 4: 0.75 / 0.77;
  * d0 = 5, 6 or 7: 0.45 / 0.33 / 0.48.
* Prompts are 505–689 input tokens; outputs average 485–546 tokens, against 307–409 for Qwen on the gridworld.

## 4. Why it failed (exploratory diagnosis; the frozen verdicts stand)

All 73 parse failures are `no_exact_final_line`. There are two mechanisms, and each alone would breach a
criterion.

1. **Truncation at 1,024 tokens: 31 samples (6.5%), all of them parse failures.**
   * The task makes the model plan a whole multi-step sequence before answering.
   * Outputs are about 30% longer than on the gridworld, and the 1,024-token budget inherited from the gridworld
     is too tight.
   * This alone fails P4.
2. **The answer line is followed by more text: 42 samples.**
   * 23 are the most common case: a correct-form `FINAL: <action>` line followed by **the rest of the plan**, as
     bare action lines. The model treats FINAL as "the first step" and keeps listing steps.
   * 8 put the FINAL line in markdown bold, e.g. `**FINAL: GRANT P3**`.
   * 6 add a closing code fence after it.
   * 5 are other variants: `Final:` with the action on the next line, `**Final action**: …`, or prose after
     FINAL.

   Excluding truncation, parse failures are 0.050 for JSON, 0.058 for KV, 0.100 for NL and 0.142 for predicates.
   That alone would still fail predicates.

**Not the cause:**
* State equivalence and labels are verified (§1).
* No failure involves an unknown action label, which suggests the W1 fix (verbatim labels and the action
  catalogue) worked.
* Competence is adequate (P2).

**Also noted, descriptive only.**
* Illegal actions are almost all `RUN` of a task with an unmet prerequisite (59 of 67).
* NL has the most (25), which is a possible legibility issue in how NL states prerequisites.
* This is an observation, not a reason to change NL.

## 5. Recommended calibration-only changes (not applied; need approval)

Nothing was changed after seeing the results. The pilot run, its criteria and the `wf2` interface are unchanged.

A re-pilot would need a **new versioned prompt** (`wf_brief_reasoning_final/v3`) and a fixed workflow token budget.
Both would be written down before any new output, and the P1–P4 criteria would stay identical.

1. **Clarify the answer line, byte-identically across formats.** For example: "The FINAL line must contain only
   the single next action to take now. Do not write anything after it, and do not use markdown or code
   formatting on it."
   * This targets 37 of the 42 non-truncation failures.
   * Wording should be fixed by reasoning, not by trial on pilot states.
2. **Raise the workflow `max_tokens` to 2,048.** It is a domain-specific budget, fixed before any data.
   * This should remove most truncation.
   * Runtime upper bound rises, so re-estimate to about 70–110 min for 480 generations.
   * Alternatively, keep 1,024 and ask for "at most a few sentences of reasoning", but that changes the task
     more.
3. **Keep the strict parser.** Do not add a lenient "first FINAL line" rule post hoc.
   * A lenient parser would score the 23 plan-tail cases as their first FINAL action.
   * But parser behaviour is a cross-domain constant of the protocol, and loosening it after seeing failures is
     exactly the tuning-on-outcomes the design forbids.
4. **Re-pilot on a fresh calibration bank** (setting J, new seed), not on `workflow_calib_v2`. The prompt change
   should then not be judged on the same 24 states that motivated it.
   * The cost is one CPU bank generation plus one ~60–110 min GPU pilot.
   * The evaluation bank must be fresh in either case.

## 6. Readiness for a frozen workflow evaluation

**Not ready.**
* The P2/P3 results are the encouraging part: the domain has competence headroom at a 14B scale (optimal 0.56;
  baseline 0.29).
* But with 11–19% parse failures, the matched-state estimand would be dominated by output-format failures,
  which differ by format.
* One calibration re-pilot with the changes above is needed before a gate or evaluation bank is frozen.
* **The larger workflow evaluation was not launched.**
