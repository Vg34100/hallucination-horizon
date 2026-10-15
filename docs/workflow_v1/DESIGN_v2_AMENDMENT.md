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

Filled in by `docs/workflow_v1/wf2_feasibility.json`; see §5.

## 5. Outcome

See `docs/workflow_v1/wf2_feasibility.json` and the summary appended below once computed.
