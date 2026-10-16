# Workflow evaluation v1 (wf3, Qwen2.5-14B): matched-state experiment (FROZEN 2026-10-16 before any evaluation output)

**Preconditions, met before freezing.**
* The wf3 feasibility pilot passed all of P0–P4 on fresh calibration states (`docs/workflow_v1/PILOT_v3_RESULTS.md`).
* The user authorised one complete workflow evaluation with Qwen, provided:
  * the pilot passes;
  * the protocol is frozen;
  * no substantive review problem remains;
  * the run takes ≤ 8 GPU-hours.

**What was not used.**
* No evaluation-bank state has been seen by any model.
* Neither the evaluation size nor any rule below was chosen from pilot *effects*.
* The pilot's between-state variance was used for power only (§6).

## 1. Question

Does the matched-state observation-interface effect found in the gridworld for Qwen2.5-14B (POC v2: exact excess
+0.061) also occur in a **non-spatial** agent task with certified information-equivalent observations?

**How this task differs from maze reasoning.**
* `workflow_env/v1` is a permission-aware task-dependency simulation: tasks with prerequisite tasks, permission
  requirements, permission revocations, permission costs paid from a credit budget, and goal tasks.
* Decisions require dependency and resource reasoning; there is no geometry or coordinate frame.
* Ground truth is exact: BFS over the full dynamic state, checked against an independent solver.

## 2. Frozen components

| component | value |
|---|---|
| simulator | `workflow_env/v1` rules; `wf_runner/v1`; single-step matched samples only (`episodes_per_cell = 0`) |
| canonical state | `WorkflowState` (tasks, deps, permission, revokes, costs, goal, done, held, credits) |
| interface | **wf3**: serializers `natural_language`, `json`, `key_value`, `predicates` (byte-identical to wf2), plus the placebo `json_keyorder`; prompt `wf_brief_reasoning_final/v3`; strict parser `wf_final_line/v1`; 2,048 tokens |
| certification | every rendering decodes to exactly the canonical observation facts plus legal actions; every legal-action label appears verbatim; the prompt wrapper is byte-identical across the 5 serializers (F4 on the evaluation bank: PASS) |
| bank | `data/workflow_banks/workflow_eval_v1.jsonl`, 200 states, SHA-256 `db592c76a70915e7ce5b680f6ecd2c05e9ea610a8ceb8248493b175e38b8d7ae`, read-only. Generated **once** with seed 20261025 and generator setting **L** (J with dead-end share 0.9), the first passing candidate of the pre-registered round-3 list (`reports/workflow_v3_design/tuning_round3.json`). It excludes `workflow_calib_v1`, `workflow_calib_v2`, `workflow_calib_v3` and all 328 design-only states |
| difficulty distribution | fixed by the generator before any output: d0 ∈ [3, 7]; counts 3: 65, 4: 63, 5: 34, 6: 27, 7: 11; 180/200 states have a legal dead-end action; 12 have tied optima; mean legal actions 3.62 |
| design criteria on the evaluation bank | F1 0.300 ≤ 0.35 ✔; F2 0.343 ≤ 0.40 ✔ (setting L design-bank pooled mean 0.318, upper bound 0.366); F3 ✔; F4 ✔; F5 2,888 chars ✔ (`reports/workflow_eval_v1/bank_feasibility.json`) |
| model and decoding | Qwen2.5-14B-Instruct @ `cf98f3b3…`, NF4/bf16, `per_row_seeded_batch/v2` batch 5, T 0.7, top-p 0.95, 2,048 tokens (as the wf3 pilot) |
| size | 200 states × 5 serializers × 5 samples = **5,000 generations** (1,000 batches); run seed 20261025 |
| config | `configs/workflow_eval_v1/workflow_eval_v1_qwen14b.json`; expected run id **`wf3_eval_v1_qwen14b-b1f8cf3169`** |
| analysis | `reports/workflow_eval_v1/analysis.py` (uses `wf_analysis/v1` `excess_analysis`, unchanged) |

## 3. Hypotheses

* **H-W1 (PRIMARY).** The exact-action matched-state excess over the 4 primary formats is > 0.
  * Excess = cross-format − same-format disagreement per state, with parse failure as its own action category,
    averaged over states. This is the POC v2 estimand.
  * Test: one-sided state-stratified permutation test (1,000), plus a percentile state-bootstrap 95% CI (2,000).
  * **Supported iff p < 0.05 and the CI lower bound is > 0.** This is the same rule as the Phi-4 replication.
* **H-W2 (SECONDARY).** The decision-quality excess (categories optimal / suboptimal / dead end / illegal / parse
  failure) is > 0, under the same test.
* **Negative controls (pre-specified).**
  * **NC1:** the excess within the placebo pair {`json`, `json_keyorder`}. `json_keyorder` is the same JSON with
    the object keys in another fixed order, which is semantically null. Expected ≈ 0; reported with its CI and p.
  * **NC2:** per state, the mean over the 6 primary-format pairs of the pair excess, minus the placebo-pair excess.
    Bootstrap CI and one-sided sign-flip p.
  * A positive NC2 means real format changes move the policy more than a null surface change.
  * **If NC1 is clearly positive** (CI lower bound > 0), the estimator is reported as sensitive to semantically
    null surface changes. The H-W1 effect is then interpreted relative to that floor, never as pure "format"
    sensitivity.

## 4. Secondary and descriptive metrics

All with state-bootstrap CIs:
* by serializer: optimal, suboptimal, dead-end, illegal and parse-failure rates, plus truncation and output tokens;
* the well-formed-only exact excess;
* strata: d0 {3, 4} vs {5, 6, 7}, and dead-end-present vs absent (excess and optimal rate);
* exact baselines: uniform-legal (0.300), uniform-catalogue, and first-legal-in-catalogue-order. The optimal
  policy has optimal rate 1. Every format-independent policy has excess 0 by construction.

**Integrity checks** (`verify_pilot.py`, generalised), required to pass before any analysis:
* complete cells; state equality with the bank;
* prompt hashes rebuilt from the frozen wf3 prompt;
* seeds; one load fingerprint;
* 0 re-parse and 0 re-score mismatches.

**What is never done.** No invalid response is repaired, and no fallback action is ever produced:
* a non-compliant reply is a parse failure;
* an illegal action is scored illegal;
* the environment never substitutes an action.

## 5. Distinguishing the agent's action from parser and environment handling

Every sample stores the raw output, the parser verdict (and its reason), the parsed action, and its category
against exact ground truth. There is no lenient parser in any primary or secondary statistic.

## 6. Design-only power and runtime

**Power.** Per-state excess SD is 0.106 (wf3 pilot; variance only, not its effect) and 0.115 (POC v2). With 200
states, SE ≈ 0.008:

| true excess | 0.01 | 0.015 | 0.02 | 0.03 | 0.04 |
|---|---|---|---|---|---|
| power, one-sided α = 0.05 | 0.34–0.38 | 0.58–0.64 | 0.79–0.85 | 0.98–0.99 | ≈ 1 |

The 80% minimum detectable excess is ≈ 0.019–0.020; POC v2's Qwen effect was 0.061. A null result is reported
as "no evidence of an excess ≥ about 0.02". The size (200, as POC v2) is fixed, and there is no interim look and
no early stopping.

**Runtime.**
* The wf3 pilot ran at 12.0 s per batch, with a longest output of 513 tokens.
* 1,000 batches: **expected 3.3–4.5 h**, on a slightly harder d0 mix.
* Realistic upper bound ≈ 7 h, if batches average 25 s.
* The cost cap is 8 h. A watchdog stops the run at 8 h, and the run is resumable with the identical command.

## 7. Launch rules

* Launch only after:
  * the GPU queue is empty;
  * the tree is committed;
  * the preflight (HF check, bank sha, config sha, expected run id) passes.
* Detached tmux session, persistent log, no interim look at outcomes. Progress counts only.
* After completion:
  * verification;
  * read-only raw directory, SHA-256 manifest and archive;
  * analysis written outside the raw directory;
  * results report, including null results.

## 8. Complete-episode testing (designed separately; NOT launched with this run)

A closed-loop component would test whether interface sensitivity changes **task success** in this domain, the
analogue of gridworld rollout v1. Draft design:
* 40 evaluation start states × 4 primary formats × 2 episodes = 320 episodes.
* Episode rules: a new version, `wf_episode_rules/v2`, ends an episode on entering a certified dead end, since the
  goal is then unreachable; otherwise as v1.
* Exact random-policy success baselines (F2) per state.

**Status.**
* Its estimated cost is 4–6 GPU-h: every newly reached state needs its own batch.
* Together with this run, that would exceed the 8-h authorisation.
* **It is not launched and requires the user's approval**, after the matched-state results.
