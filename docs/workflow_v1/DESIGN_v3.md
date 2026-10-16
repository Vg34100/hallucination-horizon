# workflow_env interface `wf3` and the corrected feasibility re-pilot (design, frozen 2026-10-16 before any wf3 output)

**Status: FROZEN before any wf3 model output exists.**
* The pilot was approved by the user on 2026-10-16: one corrected pilot, Qwen2.5-14B, fresh calibration-only
  states.
* `wf2`, its pilot run and its results are unchanged: `docs/workflow_v1/PILOT_RESULTS.md`.

## 1. What failed in wf2, and what was wrong with the protocol rather than the model

* The wf2 pilot passed competence and ceiling: optimal 0.556 against a uniform-legal baseline of 0.286.
* It failed P1 (parse failures 0.108–0.192) and P4 (truncation 6.5%).

The diagnosis, made from the frozen run (`reports/workflow_v2_pilot/failure_diagnosis.json`), found two protocol
problems. Neither is a property of the model's decision policy, which is what we want to measure.

1. **The answer instruction was ambiguous for a planning task.**
   * The wf2 wording, `The last line of your reply must have exactly this form: FINAL: <action>`, was carried
     over from the gridworld, where every action is one move and "action" cannot be misread.
   * In the workflow domain the model plans a whole sequence. In 23 of the 42 non-truncation failures it wrote a
     well-formed `FINAL: <first action>` and then **continued listing the remaining plan**. In 14 more it
     decorated the line with markdown or a code fence.
   * The construct we measure is the agent's **next action at the current state**: the episode rules apply one
     action per step. An instruction that does not say "one immediate action" under-specifies the construct.
   * Making it explicit is a task-specification correction, not a scoring relaxation. The parser stays exactly as
     strict.
2. **The output budget was inherited, not designed.**
   * The 1,024-token limit was chosen for gridworld traces of about 300–400 tokens.
   * Workflow traces average about 500 tokens. The 95th percentile was at the limit, and 25 of 96 batches had a
     truncated row.
   * Truncation is **informative censoring**: it removes the answer on long, i.e. harder, reasoning paths, and
     its rate differed by format (JSON 8.3%, KV 5.0%).
   * A matched-state comparison should not depend on where an arbitrary cutoff falls. The budget is therefore set
     relative to the task's trace length: about twice the gridworld budget, for traces about 1.5× longer with a
     long tail.

## 2. The wf3 interface (what changes and what does not)

| element | wf2 | wf3 |
|---|---|---|
| serializers (NL, JSON, KV, predicates) | `*@wf2` | **identical renderings** (the same classes); certification identical |
| action catalogue line | `Available actions: …` | unchanged |
| answer instruction | "last line must have exactly this form: FINAL: <action> where <action> is one of the available actions, written exactly as listed above." | "Choose the single next action to take in the current state. Do not answer with a plan or a sequence of actions. You may reason briefly before answering. Your reply must end with exactly this line, with nothing after it: FINAL: <action> where <action> is exactly one of the available actions, written exactly as listed above, as plain text (no bold, quotes or code formatting)." |
| parser | `wf_final_line/v1` (strict; last non-empty line must be `FINAL: <label>`; no fallback) | **unchanged** |
| output budget | 1,024 | **2,048** (workflow domain only; the gridworld stays 1,024) |
| model, sampler, T, top-p | frozen POC v2 | unchanged |
| run identity | — | now includes the generation settings, so a budget change cannot reuse a run directory |

**Guarantees.**
* The prompt suffix is **byte-identical across the four formats**: it depends only on the action catalogue,
  which every format encodes.
* Every legal-action label appears verbatim in every format's state text (tested).
* Information equivalence is certified exactly as in wf2: decode(render(s)) == observation_facts(s) for every
  state and format.

**Invalid responses are never repaired.** A non-compliant reply is a parse failure; an illegal action stays
illegal. Nothing is substituted.

## 3. Testing the two changes together, and still attributing them

A 2 × 2 factorial (prompt × budget) would cost 4 × 480 generations. That is not needed, because the two effects
can be identified more cheaply.

* **Budget, within the main pilot (no extra GPU).**
  * The `per_row_seeded_batch/v2` sampler decodes each row with its own seeded generator. It has no
    length-dependent logits processor (temperature, top-p, min-p only).
  * Next-token distributions were measured to be independent of other rows' contents.
  * So the first 1,024 tokens of a 2,048-budget sample **are** the 1,024-budget sample.
  * The 1,024-token counterfactual is: a sample with more than 1,024 new tokens would have been truncated (a
    parse failure); every other sample is unchanged.
  * This assumption is checked directly before launch by `reports/workflow_v3_pilot/prefix_check.py`: one batch
    decoded at both budgets with the same seeds, with token prefixes compared.
* **Prompt, with one small paired arm (240 generations).**
  * The wf3 prompt at 2,048 tokens on the **first 12 states of `workflow_calib_v2`**, with the same run seed as
    the wf2 pilot.
  * It is paired by (state, format) with the wf2 pilot's samples.
  * At the 1,024-token counterfactual, both arms then share states, formats and budget, and differ only in the
    prompt.
  * These states motivated the change, which is acceptable here: the arm attributes an effect and is **not a
    gate**. The feasibility verdict comes only from fresh states.

## 4. Fresh calibration bank `workflow_calib_v3`

* Setting J was used unchanged (`reports/workflow_v2_design/tuning_log.json`), with a new seed (20261021). The
  bank excludes `workflow_calib_v1` and `workflow_calib_v2`.
* It was **generated once**: 24 states, SHA-256 `0b24d889f55810d11ffeb98337b57ebb98d91c121d20ae6c540aeab14ae2a1b1`,
  read-only.
* Report: `reports/workflow_v3_pilot/wf3_bank_feasibility.json`.

| id | value | pass |
|---|---|---|
| F1 uniform-legal optimal | 0.291 | ✔ |
| F2 random-legal episode success | **0.418** (threshold 0.40) | **✘** |
| F3 structure | min legal 3; 5 distinct d0; dead-end share 0.75 | ✔ |
| F4 equivalence, labels, independent solver | all 100% | ✔ |
| F5 max prompt length | 2,893 chars | ✔ |

* d0 counts: 3 → 10, 4 → 6, 5 → 2, 6 → 5, 7 → 1.
* Tied-optimal share: 0.17.

**F2 failure: recorded, not fixed by reseeding.**
* F2's per-state standard error over 24 states is about **0.06**.
* Setting J has now produced 0.396 (design bank), 0.374 (`calib_v2`) and 0.418 (`calib_v3`): a mean of about
  0.40. **Setting J sits on the F2 boundary.** A 24-state bank cannot reliably certify F2 ≤ 0.40.

**Pre-data amendment (written before any wf3 output).**
* F2 is an *episode* headroom criterion: how often a random legal policy succeeds within the step cap.
* The re-pilot is single-step only, and none of P0–P4 uses F2. The pilot therefore proceeds on `calib_v3` as
  generated.
* F2 remains a **blocking criterion for any evaluation bank** and its episode component.
* Before an evaluation bank is generated, the generator must be adjusted with the allowed levers only (§2 of the
  v2 amendment) and tuned on design-only seeds.
* F2 is then judged on the **mean over at least three design-only banks**, with the upper 95% bound ≤ 0.40, not
  on a single 24-state draw.

## 5. Frozen pilot criteria (unchanged thresholds; P0 made explicit)

The pilot is `configs/workflow_v3/workflow_pilot_v3_qwen14b.json`.
* Bank: `workflow_calib_v3`.
* 24 states × 4 formats × 5 single-step samples = **480 generations**, single step.
* Seed 20261021.

| id | criterion | threshold |
|---|---|---|
| P0 | integrity: complete cells; the stored state equals the bank state; the prompt hash equals the rebuilt wf3 prompt; seeds follow the formula; one load fingerprint; re-parse and re-score with 0 mismatches; every legal label verbatim in every format | all |
| P1 | parse-failure rate in **each** format | ≤ 0.10 |
| P2 | pooled optimal rate above the bank's uniform-legal baseline; state-bootstrap 95% CI lower bound of the difference > 0 | pass |
| P3 | pooled optimal rate | ≤ 0.95 |
| P4 | truncation at the (new) 2,048-token budget | ≤ 5% of samples |

**Decision.**
* All of P0–P4 pass → the workflow domain may proceed to the evaluation design (§7). The evaluation bank and its
  generator must still satisfy F1–F5, with F2 as amended.
* Any criterion fails → stop, diagnose and report. **There is no second revision in this session.**

**Descriptive outputs (pre-specified; not criteria; never used to choose formats, wording or states).**
* Rates by format: optimal / suboptimal / dead end / illegal / parse failure, plus truncation.
* Error-category mechanisms (`diagnose_failures.py`, unchanged).
* The matched-state excess: descriptive only, 24 states.
* Budget attribution: P1 and P4 recomputed at the 1,024-token counterfactual.
* Prompt attribution (§3; `attribution.py`), paired by (state, format) on the 12 states, at 1,024 tokens:
  * parse-failure rate;
  * non-truncation format-failure rate;
  * truncation;
  * optimal rate.

  Each is reported as a wf3 − wf2 difference with a state-bootstrap CI over the 12 states.

## 6. Runtime estimate

* The wf2 pilot took 36 s per batch on average. Latency is ≈ 0.049 s × (longest row in the batch).
* At 2,048 tokens, only batches containing a row longer than 1,024 run longer. In wf2, 25 of 96 batches had
  one.
* **Main pilot:** expected 65–85 min; hard upper bound 96 × 100 s ≈ 2.7 h, if every batch ran to 2,048.
* **Attribution arm:** 48 batches, 30–45 min.
* **Prefix check:** under 5 min.
* **Total expected: about 1.7–2.2 h.**
* A watchdog in the launch script aborts the remaining work if the main pilot passes 2.5 h. A run can resume
  with the identical command.
* The arms run sequentially in one tmux session, never concurrently.

## 7. Next stage, if the pilot passes (outline; frozen separately before any evaluation data)

The evaluation design will be frozen in its own document before its bank is generated. It requires:
* a fresh evaluation bank, excluding `calib_v1`, `calib_v2` and `calib_v3`;
* a pre-specified d0 distribution;
* exact optimal-policy and uniform-legal baselines;
* the primary statistic: matched-state exact-action excess, as POC v2;
* secondaries: decision-quality excess, optimal / illegal / parse / truncation by format;
* an episode component with success and efficiency, if F2 as amended passes;
* a design-only power and runtime assessment;
* a frozen commit.
