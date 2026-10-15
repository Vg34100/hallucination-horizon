# workflow_env interface `wf2` and feasibility criteria (amendment, 2026-10-14)

**Status: criteria written BEFORE any `wf2` bank was generated and before any real-model workflow output exists.**
No real model has ever been run on any workflow bank. The `wf1` interface, bank (`workflow_calib_v1`) and
fake-smoke run are kept unchanged for history.

**Trigger.** Independent audit `docs/reviews/2026-10-14_cross_session_audit.md`, findings W1 and W2 (both MAJOR).

## 1. W1: exact action labels (`*@wf2`, prompt `wf_brief_reasoning_final/v2`)

**Problem in `wf1`.**
* `predicates@wf1` lists legal actions as `legal_action(run, T1).`, but the answer must be `RUN T1`.
* The shared suffix says the action must be "written exactly as in the state description".
* Only predicates therefore needs a format-specific label translation.

**Fix.**
1. **Verbatim labels in predicates.** `predicates@wf2` writes `legal_action("RUN T1").`, so the exact answer
   string appears verbatim in every format.
2. **One shared action catalogue in the prompt.** The `wf2` prompt suffix carries a line listing the full action
   catalogue, in canonical order (RUN actions by task, then GRANT actions by permission). This mirrors the
   gridworld's `Available actions: N, S, E, W`.
   * The line depends only on the state's task and permission names, which every serializer already encodes.
   * It is byte-identical across the four formats and adds no information to any one of them.
   * Wording: `Available actions: RUN T1, …, GRANT P3`, then `where <action> is one of the available actions,
     written exactly as listed above.`

**Unchanged.**
* `natural_language`, `json` and `key_value` render exactly as in `wf1`; only the version tag changes.
* The parser stays `wf_final_line/v1`: strict; the action must be in the catalogue; no fallback.
* The episode rules, runner and metrics are unchanged.

**New test.** For every state, every format's state text contains every legal action's answer string verbatim.

## 2. W2: headroom; pre-specified feasibility criteria

**Problem in `wf1`.** On `workflow_calib_v1`, a uniformly random *legal* action is optimal **0.506** of the time.

**Design-level criteria (CPU; evaluated on a calibration bank; all must pass before any real-model pilot).**

| id | criterion | threshold |
|---|---|---|
| F1 | mean over start states of P(uniform-random legal action is optimal) | **≤ 0.35** |
| F2 | mean over start states of the exact success probability of a uniform-random-legal policy within the cap 2·d0+4 | **≤ 0.40**; an optimal policy succeeds with probability 1 |
| F3 | every start state has ≥ 3 legal actions; d0 ∈ [3, 7] with ≥ 3 distinct values; ≥ 40% of start states have a legal dead-end action | all |
| F4 | ground truth matches an independent solver on 100% of states; all renderings certify; wrapper byte-identical across formats; every legal-action answer string appears verbatim in every format | all |
| F5 | prompt size: max prompt length over the bank and formats | ≤ 4,000 characters (the gridworld prompts are about 1,000) |

* F1 and F2 are **exact**: computed analytically by enumeration and dynamic programming, not by simulation.
* Also reported, not gated: the uniform-catalogue single-step optimal rate (illegal choices allowed).

**Generator changes.** Only generator *settings* and rejection rules change; the environment rules
(`workflow_env/v1`) do not. Allowed levers:
* instance size (number of tasks and permissions);
* goal count;
* credit range;
* a per-state cap on the optimal fraction of legal actions;
* the minimum legal-action count.

Tuning uses calibration states only, by these CPU criteria, never by model output. Every setting tried is logged
in §4.

## 3. Pilot-level feasibility criteria (evaluated on the real-model pilot; fixed now)

The pilot is `configs/workflow_v2/workflow_pilot_v2_qwen14b.json`.
* It uses calibration states only.
* It is not paper evidence.
* It may not be launched until F1–F5 pass and the user approves.

The workflow domain moves on to a frozen gate and an evaluation bank only if all of these hold:

| id | criterion |
|---|---|
| P1 | parse-failure rate ≤ 0.10 in **each** format (single-step samples) |
| P2 | pooled single-step optimal rate exceeds the bank's uniform-legal baseline (F1 value), with the state-bootstrap 95% CI lower bound of the difference > 0 |
| P3 | pooled single-step optimal rate ≤ 0.95, i.e. not at ceiling, so the estimand has room |
| P4 | truncation at the 1,024-token limit ≤ 5% of samples |

**Not criteria (descriptive only):** the excess-disagreement estimate and format differences. The pilot is too
small to test them. They may not be used to choose formats, wording or states.

## 4. Generator tuning log (calibration only)

* **Script:** `reports/workflow_v2_design/tune_generator.py`; full log `reports/workflow_v2_design/tuning_log.json`.
* **Bank:** a design-only bank (seed 7001, 24 states, never used again), checked against F1–F5.

**Round 1** (fixed list A–F, written before running). F2 was binding in every setting:

| setting | F1 | F2 |
|---|---|---|
| A: wf1 + min 3 legal | 0.529 | 0.681 |
| B: 6–8 tasks, optimal fraction ≤ 0.5 | 0.419 | 0.631 |
| C: 7–9 tasks, optimal fraction ≤ 0.34 | 0.309 | 0.590 |
| D: C + more goals | 0.303 | 0.609 |
| E: C + scarcer credits, revoke 0.35 | 0.297 | 0.495 |
| F: 7–9 tasks, min 4 legal, optimal fraction ≤ 0.5 | 0.401 | 0.631 |

**Round 2** (added after round 1; same thresholds):

| setting | F1 | F2 |
|---|---|---|
| G: 8–10 tasks, single goal | 0.275 | 0.557 |
| H: G + credits 1–4, revoke 0.4 | 0.276 | 0.556 |
| I: H + 75% dead-end states | 0.290 | 0.430 |
| **J: 7–9 tasks, credits 1–4, revoke 0.4, 75% dead-end states, optimal fraction ≤ 0.34, min 3 legal** | 0.292 | **0.396** (first pass) |

**Rule applied.** The calibration bank was generated **once**, with setting J and a fresh seed (20261019). It
excludes `workflow_calib_v1`. There was no seed shopping.

## 5. Outcome (2026-10-14): design criteria PASS on `workflow_calib_v2`

Bank `data/workflow_banks/workflow_calib_v2.jsonl`: 24 states, SHA-256 `d94a8ee3…`, read-only. Report:
`docs/workflow_v1/wf2_feasibility.json`.

| id | value | pass |
|---|---|---|
| F1 uniform-legal optimal | 0.286 (wf1 bank: 0.506) | ✔ |
| F2 random-legal success within the cap | 0.374 (wf1 bank: 0.610) | ✔ (narrow margin) |
| F3 min legal / distinct d0 / dead-end share | 3 / 5 / 0.75 | ✔ |
| F4 independent solver, certification, wrapper, verbatim labels | all 100% | ✔ |
| F5 max prompt length | 2,678 characters (Qwen tokens: 505–689 by format) | ✔ |

**Descriptive.**
* Uniform-catalogue single-step optimal rate: 0.102.
* Uniform-catalogue random-policy success: 0.022.
* d0 counts: 3 → 6, 4 → 3, 5 → 7, 6 → 3, 7 → 5.

**Known trade-off.** The optimal-fraction cap removes most ties: only 8% of states have tied optima, against 58%
in wf1. The tied-vs-unique distinction will be weakly represented in this domain. Decision quality still has
five categories: optimal, suboptimal, dead end, illegal, parse failure.

**Pilot scope change (made before any pilot output).** The pilot is now **single-step only**: all 24 states × 4
formats × 5 samples = 480 generations, 96 batches.
* Reason: P1–P4 use only single-step samples.
* Correction found while estimating cost: in closed-loop episodes every newly reached state needs its own batch
  of 5. The wf1 pilot's "35–50 min" estimate understated the episode cost by about 2–3×.
* Estimated runtime: about 55–80 min. Hard upper bound about 90 min, if every batch's longest output hits 1,024
  tokens.

**Status: the design passes; the pilot is NOT run and awaits user approval.**
