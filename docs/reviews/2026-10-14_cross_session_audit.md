# Cross-session audit of "Phase 3" work (2026-10-14)

**Auditor.** An independent Claude Code session, separate from the one that did the work.

**Scope.** Commits `608bd4b..6816fd7` on branch `phase3-replication`. They were made by a session whose
transcript lives under the ECS 282 project (`~/.claude/projects/-home-pablo-dev-ecs282-project/a26265e8-….jsonl`).
That session was given the "next research phase" instructions (Phi-4, non-gridworld environment, mechanism,
novelty).

**Method.**
* Read the code, configs, banks, docs and saved raw outputs.
* Re-ran the frozen analysis and gate code on copies of the saved runs.
* Ran independent recomputations.
* Ran CPU tests only.
* No GPU work, no downloads, nothing modified, moved or deleted apart from this file.
* The live Phi-4 run was not touched, and none of its outcome fields were read.

Severity legend:
* **BLOCKER**: invalidates evidence.
* **MAJOR**: fix before publication or before the affected experiment.
* **MINOR**: document or improve.
* **VERIFIED**: checked and supported.

---

## 1. Executive summary

The other session did careful, mostly correct work in the right repository. It made no change to any frozen
experiment.

| component | state at audit time (22:31–22:45 PDT) | audit verdict |
|---|---|---|
| Phi-4 compatibility + competence gate | done; both paths PASS | **VERIFIED**: the gate reproduces exactly from raw outputs |
| Phi-4 replication (4,000 generations on `poc_v2`) | **running** (tmux `phi4_poc`, PID 148978, 145/4000 at 22:37) | protocol **ACCEPT**; results pending |
| `workflow_env/v1` (non-gridworld) | CPU prototype + calibration bank; fake smoke only | **ACCEPT WITH FIXES**: one MAJOR prompt/label asymmetry, one MAJOR difficulty concern; no real-model data affected |
| Mechanism v1 (axis labelling × convention × format) | frozen spec/code/banks; fake run only | **ACCEPT** (minor documentation fixes) |
| Offline format-ensembling analysis (Qwen POC v2) | computed; labelled exploratory | **ACCEPT as exploratory only** |
| Novelty assessment | new citations | **ACCEPT WITH FIXES**: all citations exist; two characterizations overstated |

**No BLOCKER was found.**

The other session's own claims mostly held up under independent checks:
* tests pass (383 passed, 1 skipped);
* the gate passes;
* the identities match;
* the plan was written before the computation;
* the cross-model estimand equals the frozen one.

---

## 2. Files and artifacts changed by the other session

**Git.** 8 commits on the new local branch `phase3-replication`, created from `rollout-v1-frozen` (`b1ad353`).
Nothing was pushed: `origin/main` is still `e325a08`. The working tree was clean at audit start.

| commit (PDT, 2026-10-14) | content |
|---|---|
| `608bd4b` 20:38 | starts tracking `reports/poc_v2/**` and both `raw_results.SHA256SUMS` files (previously untracked); adds `poc_v2_run.log` to `.gitignore` |
| `0d175a7` 20:40 | Phi-4 spec, `configs/phi4/*` (4), fresh gate bank `final_competence_v3` (+ manifest), `input_audit.py` chat-format table |
| `94d7a85` 20:59 | mechanism v1 (spec, `renderers/mechanism_v1.py`, `analysis/mechanism.py`, configs, two banks, tests); `workflow/*` package, design, calibration bank, tests; `fake.py` + `renderers/__init__.py` registrations |
| `6fa54ba` 21:14 | `docs/research_phase3/{EXPERIMENT_PRIORITIES,NOVELTY_ASSESSMENT,OFFLINE_MITIGATION_PLAN}.md`, `reports/phase3_offline/mitigation.py` |
| `1c3a5a1` 21:16 | `reports/phi4_replication/cross_model.py`; `mitigation_qwen14b_poc_v2.json` |
| `0b712ad` 22:24 | `docs/phi4_replication/COMPATIBILITY_AND_GATE.md`, `reports/phi4_replication/expected_run_id.py`, README Phase 3 section |
| `b5d1cc4` 22:25 | `docs/phi4_replication/launch_manifest.json` |
| `6816fd7` 22:29 (after launch) | `OFFLINE_MITIGATION_RESULTS.md`, `research_phase3/SESSION_SUMMARY.md` (docs only; no code) |

**Pre-existing tracked files modified (all additive).**

| file | change | effect |
|---|---|---|
| `.gitignore` | ignore root `poc_v2_run.log` | none |
| `README.md` | status line + Phase 3 section | none |
| `src/state_interface/benchmarks/input_audit.py` | `CHAT_FORMATS` table and a `--chat-format` flag; Qwen table is the default and unchanged | tooling only |
| `src/state_interface/models/fake.py` | decodes the `@mech1` serializers | fake provider only |
| `src/state_interface/renderers/__init__.py` | registers `MECHANISM_V1` in `_VERSIONED` | no id collision with frozen `@v2` (checked) |

Recomputing with current code gives the frozen identities: POC v2 `db1b8c434b`, rollout v1 `056a3a03d9` and
Phi-4 `7361c55817`.

**Files that already existed and were only newly tracked.**
* `reports/poc_v2/**`: modification times are still 2026-10-08, and `analysis_frozen/summary.json` values are
  verified in §5.
* `docs/poc_v2/raw_results.SHA256SUMS` and `docs/rollout_v1/raw_results.SHA256SUMS`: unchanged in content. The
  rollout file is the one written at archive time on 2026-10-14 09:19.

**Untracked artifacts created (ignored `results/` and outside the repo).**
* `results/state_interface/final_competence/si_final_competence_phi4{,_batched}-hf-*`
* `results/state_interface/phi4_compat/` (preflight, input audit, batching benchmark, batch numerics, gate logs)
* `results/state_interface/phi4_replication/si_poc_v2_phi4-hf-7361c55817/` (**live run**)
* `results/state_interface/mechanism_v1/si_mech_v1_qwen14b-fake-*` (fake provider only)
* `results/workflow_v1/fake_smoke/` (fake provider only)
* `~/phi4_logs/`, which holds the download log and the run log
* about 29 GB of Phi-4 weights in `~/.cache/huggingface/hub/models--microsoft--phi-4`. The download was
  authorised: the user's instructions to that session said "You have my approval to download Phi-4".

## 3. Was the correct repository used?

**Yes**, for all research files. Every write went to `~/dev/spatial_failure`.

## 4. ECS 282 side effects

* **Repo files.** No file under `~/dev/ecs282` was modified after 2026-10-14 19:00 (checked with `find -newermt`,
  `.venv` and `ckpt` pruned). `ecs282/project` is not a git repository, so this check relies on mtimes.
* **Claude memory, MINOR.**
  * `~/.claude/projects/-home-pablo-dev-ecs282-project/memory/spatial-failure-project.md` puts spatial_failure
    context into the ECS 282 session's memory.
  * `research-gpu-conventions.md` and `MEMORY.md` in that directory were rewritten at 22:29 to reference it.
  * This is not repository data. Correction: move `spatial-failure-project.md` into this project's memory
    directory, or delete it, and remove its index line. Do this only with the user's consent.
* **Not ECS work, and left alone:** `~/.codex/*` and `~/dev/agentic`, which are unrelated user tools and projects.

## 5. Frozen earlier experiments: VERIFIED

| check | result |
|---|---|
| POC v2 raw files (5) vs `docs/poc_v2/raw_results.SHA256SUMS` | all OK; read-only |
| POC v2 archive `~/poc_v2_archive/…_raw.tar.gz` | OK |
| rollout v1 raw files (7) vs `docs/rollout_v1/raw_results.SHA256SUMS` | all OK; read-only |
| rollout v1 archive `~/rollout_v1_archive/…_raw.tar.gz` | OK |
| tracked frozen configs/banks/code since `b1ad353` | no M/D entries apart from the 5 additive files above |
| POC v2 exact excess | 0.06107 [0.04554, 0.07727] (`reports/poc_v2/analysis_frozen/summary.json`) ✔ |
| POC v2 decision-quality excess | 0.05800 [0.04291, 0.07478] ✔ |
| rollout v1 success by format, recomputed from raw `episodes.jsonl` | NL 0.775, KV 0.6625, JSON 0.600, predicates 0.600; 320 episodes, 40 states ✔ |
| rollout v1 primary p, S1, S9 | 0.0070; S1 +0.035, p = 0.1558 (n.s.); S9 +0.068 [0.035, 0.106] (`results/state_interface/rollout_v1_analysis/final/report.md`) ✔ |

## 6. Phi-4 compatibility and replication

| # | question | finding |
|---|---|---|
| 1 | revision / tokenizer | `microsoft/phi-4` @ `2db69c1c3e91a05d2c64a3185acfbaf36f744e25`; tokenizer from the same repo and revision; chat template SHA `fe412041…`. Recorded in every generation's `request_settings`. **VERIFIED** |
| 2 | quantization / device / settings | NF4, bf16 compute, double quant, `device_map=cuda`. T 0.7, top-p 0.95, top_k 0, min_p 0, repetition penalty 1.0, 1024 tokens. Uniform across the 145 records inspected. **VERIFIED** |
| 3 | per-sample seeds | recomputed `sha256('20261007\|phi-4\|state\|ser\|i')[:8] & 0x7FFFFFFF` for every record so far: 0 mismatches; no duplicate seeds or cells. **VERIFIED** |
| 4 | batch numerics | see §6.1. **MINOR** (document) |
| 5 | gate passed its frozen criteria | re-ran `analyze` + `final-gate` on copies of both gate runs. The reports are byte-identical to the saved ones; both PASS all six criteria. **VERIFIED**; see §6.2 for the margin |
| 6 | gate on calibration-only states | `final_competence_v3` (40 states, seed 20261015): 0 canonical-hash overlap with every other bank, including `poc_v2`, `rollout_v1` and the mechanism banks. Committed 20:40, before the first gate run at 21:19. **VERIFIED** |
| 7 | replication uses the frozen `poc_v2` bank | the config differs from `configs/poc_v2/poc_v2_qwen14b.json` only in `name`, `output_dir`, `model`, `model_id`, `revision` and `_comment`; the bank hash is unchanged. **VERIFIED** |
| 8 | serializers equivalent | the frozen `@v2` serializers are unchanged. The input audit, which renders prompts without generating, passed 40/40 on consumed calibration states. **VERIFIED** |
| 9 | parser / failure categories | unchanged `final_line/v1` and frozen analysis code (hashes match `launch_manifest.json`). **VERIFIED** |
| 10 | estimand | `cross_model.py` reimplements the excess. On Qwen POC v2 it reproduces the frozen values exactly (0.06107 / 0.05800). **VERIFIED** |
| 11 | model-specific changes necessary and disclosed | only repo, revision and the input-audit marker table. With a `chat_template` prompt, `add_special_tokens=False`, so no BOS is added, which matches the doc. **VERIFIED** |
| 12 | results inspected before decisions? | No Phi-4 output on `poc_v2` existed before launch. The smoke and batching runs used consumed `final_competence_v1`. During the run only counts and errors were checked. I also inspected engineering fields only. **VERIFIED** |
| 13 | reproducible / analysable | content-addressed id matches the manifest; all 16 manifest hashes match the current files; resumable by re-running the same command. **VERIFIED** (the run is still in progress) |

**Approval and cost.** The user's instruction authorised one launch unless the run was "materially more
expensive" than Qwen. The session operationalised that as a 1.5× threshold (9.6 h) and estimated 5.8–7 h. The
current rate (0.21 generations/s) implies about 5.3 h. Acceptable.

### 6.1 Batch numerics (MINOR)

Per-token total-variation (TV) distance between the batch-1 and batch-5 next-token distributions, teacher-forced
over 6,075 steps on 4 consumed calibration states:

| statistic | Phi-4 | Qwen reference |
|---|---|---|
| median TV | 0 | 0 |
| mean TV | 0.0037 | 0.0085 |
| p99 TV | 0.062 | 0.083 |
| max TV | 0.135 | 0.164 |
| steps with TV > 1e-3 | 11.1% | 24.6% |
| steps with TV > 5e-2 | 1.8% | 4.4% |

With the same seeds, sequential and batched outputs were token-identical in only 8/40 cases, though 37/40 gave
the same final action.

**Interpretation.**
* A low mean TV does **not** establish numerical equivalence. Per-step perturbations compound over about 400
  tokens, so whole trajectories diverge.
* What is measured is therefore the policy of **Phi-4 on this exact batch-5 inference stack**, not an
  inference-stack-free Phi-4 policy.
* This does not threaten the estimand:
  * every serializer and every same-format comparison uses the same deterministic path;
  * the batch-5 rows are deterministic, independent of companion rows and invariant to group size (C/D/E checks);
  * gate outcomes on the two paths agree closely (0.795 vs 0.805 optimal).
* It does bound generalisation, as for Qwen.
* Fix: one sentence in the paper's methods stating that all conditions share the batch-5 path and that batch-1 ≠
  batch-5 at the token level. No re-run needed.

### 6.2 Gate margin (MINOR)

* The optimal-action rates of 0.795 and 0.805 pass the pre-specified point-estimate rule (≥ 0.75), but their 95%
  CI lower bounds (0.695 and 0.710) are below 0.75.
* Detour-state competence is weak: optimal about 0.42–0.43 on 12 states.
* This is a legitimate pass under the frozen rule, which treated Qwen identically. But Phi-4 is a weaker agent on
  this task, and that can raise both same- and cross-format disagreement.
* Report Phi-4's per-format optimal rates alongside the excess, and do not compare excess magnitudes across
  models without noting the competence difference.

## 7. Non-gridworld environment (`workflow_env/v1`)

**VERIFIED.**

| aspect | finding |
|---|---|
| different task family | dependency resolution, tool preconditions, a consumable budget and revocations, with no coordinates. Genuinely different reasoning; not a renamed gridworld |
| canonical state | `WorkflowState` (typed; canonical ordering enforced; acyclicity checked; SHA-256 id) |
| actions / transitions | `is_legal` / `apply` match the prompt's tool semantics. The state space is finite and acyclic: `done` only grows, credits only fall |
| ground truth | an independent memoised-DFS shortest-distance solver agreed on distance, optimal set and dead-end set for **24/24** calibration states |
| equivalence | all 96 renderings certify. Decoders are strict, and 11 tests include line-drop and mutation catching |
| matched-state + episode support | pool runner (the rollout v1 design), resume identity tested, fake smoke runs |
| status | calibration bank only; fake smoke only; no real-model data. The design doc says so correctly |

**MAJOR W1: action-label asymmetry in `predicates`.**
* Where: `src/state_interface/workflow/render.py`, `PredicatesWF.render` vs `PROMPT_SUFFIX`.
* Predicates renders legal actions as `legal_action(run, T1).`, while NL, JSON and KV show `RUN T1` verbatim.
* The shared suffix requires "<action> … written exactly as in the state description, such as RUN <task>". For
  predicates that instruction cannot be followed literally, so only that format needs a label translation.
* The gridworld avoided this: `legal_action(N).` uses the answer label, and the wrapper has a byte-identical
  `Available actions: N, S, E, W` line.
* This is a format-specific output-mapping burden, which AGENTS.md rules out ("keep action labels and their
  presentation fixed"). It would bias predicates' parse-failure and unknown-action rates.
* **Fix before any pilot.** Create a new version `@wf2`:
  1. render `legal_action("RUN T1").` (or equivalent) so the label appears verbatim; and/or
  2. add a byte-identical wrapper line listing the full action catalogue, e.g. `Available actions: RUN T1, …,
     GRANT P3`, in fixed order.

  Re-certify and re-run the tests. No data needs to be discarded.

**MAJOR W2: little single-step headroom.**
* On `workflow_calib_v1`, a uniformly random *legal* action is optimal **50.6%** of the time (mean 3.5 legal
  actions; minimum 2). The legal set is exposed, as in POC v2.
* Single-step decisions are therefore near chance-easy, which risks ceiling effects and a weak cross-domain test.
* **Fix before freezing a gate or evaluation bank.** Pre-specify a headroom criterion, e.g. mean
  uniform-legal optimal rate ≤ 0.35 or a minimum of 4 legal actions, and/or larger instances (more tasks,
  distractor permissions). Then report the uniform-legal baseline next to model rates.
* Tuning generator settings on this calibration bank is fine. Tuning on model outputs from an evaluation bank is
  not.

**MINOR.**
* An output naming a non-existent task is classed `unknown_action` and counted as a parse failure. This is
  reasonable, but differs from the gridworld, where every label exists. Document it.
* Abstract names (T1/P1) and short horizons (3–7) are acknowledged in the design doc.

**Distinctness from prior work.** "Notation Matters" (arXiv:2605.29676) already shows format effects in tool
agents. The workflow extension is distinct only through certified matched-state measurement against a resampling
null. Its value is generality of the *protocol*, not discovery of a tool-format effect. The design doc's framing
is consistent with this.

## 8. Mechanism experiment (mechanism v1)

**VERIFIED.**
* **Pre-registration.** Spec, hypotheses (H1 primary, H2/H3 secondary), banks and analysis were committed in
  `94d7a85` before any real mechanism output. Only a fake-provider run exists.
* **Fresh states.** `mechanism_v1` has 48 states (12 per optimal direction, all unique-optimal; 32 direct and 16
  detour). It excludes every earlier bank and the pilot bank.
* **Consistent transformation.**
  * The y-up bare cells are byte-identical to the frozen `natural_language@v2` / `predicates@v2` (checked).
  * y-up vs y-down changes only the origin and direction lines, the N/S `dy` lines and the y coordinates of the
    agent, goal and walls, as checked by diffing renderings.
  * Correct actions and the legal set are identical.
* **One factor at a time.** Labelling only inserts `x=` / `y=`, which adds about 25–26 characters per prompt.
  This is reported, not hidden.
* **Same decoding path.** The config differs from POC v2 only in name, output, seed, serializers and bank.
* **Statistics.** Per-state paired differences, a state bootstrap and a one-sided sign-flip permutation test. This
  is appropriate. Parse failures count as neither error type, with a parsed-only sensitivity check.
* **Interpretation limits.** The spec states correctly that a positive H1 shows the intervention *changes
  behaviour*, not that tuple-position binding is the internal cause.

**MINOR M1.** The spec says the convention changes "only the frame lines and the N/S delta lines". Because walls
are listed in canonical sorted order *in each frame*, **wall order also changes** between conventions. Since the
y coordinates change too, this is unavoidable. Add a dated amendment noting it as a known secondary difference.
It changes no data or analysis.

**MINOR M2.** There is no power analysis. My rough simulation (24 vertical states, 10 samples per arm,
heterogeneous base rate about 0.4, 400 replicates) gives one-sided power of about 0.35 / 0.75 / 0.98 for
H1 = 0.05 / 0.10 / 0.15. A null therefore rules out large effects only. State this before the main run.

**MINOR M3.** The pilot "go" rule (at least one predicates WA choice) is very weak, though harmless. The pilot
correctly may not alter H1–H3.

## 9. Statistical and reproducibility findings

| check | result |
|---|---|
| CPU test suite | **383 passed, 1 skipped** (16.5 s). The 22 new tests also pass in isolation |
| Phi-4 gate recomputation | identical reports; PASS × 2 |
| Phi-4 live run, engineering fields only (145 records) | all `ok`; batch 5 × 5 real rows; one load fingerprint; sampler `per_row_seeded_batch/v2`; seeds match the formula; no duplicates |
| cross-model excess implementation | matches the frozen values on Qwen |
| offline mitigation | the script re-run gives JSON identical to the committed output. Plan written at 04:13:40Z, script at 04:13:59Z, plan+script commit at 04:14:09Z, results commit at 04:16:29Z (from the transcript): **plan before computation VERIFIED**. Still post hoc on known POC v2 data, and correctly labelled exploratory |
| E3 "agreement predicts correctness" (Spearman 0.70) | **MINOR**: partly mechanical. A state that is optimal under every format has high agreement by construction, and no within-format comparison was computed (the doc admits this). Do not report it as a finding without a null that accounts for this |
| `cross_model.py` H-axis | **MINOR**: states where a format has zero parsed actions are dropped, a mild conditioning. Report the number dropped |
| workflow resume / replay | tested by the other session's tests (pass); not re-run on real data (none exists) |

## 10. Literature and novelty

All five new arXiv IDs resolve to the claimed papers.

| ID | paper | check |
|---|---|---|
| 2605.29676 | *Notation Matters*, Kutschka & Geiger, May 2026 | **VERIFIED**: five open-weight configurations (Qwen3-32B with and without thinking counted twice), no error bars, equivalence asserted not verified |
| 2605.27898 | *UniACE*, Zhu et al., May 2026 | **VERIFIED**: configuration dependence and ranking reversals |
| 2603.17333 | *Grid Spatial Understanding*, Sidhu & Hockenmaier | exists; the abstract reports frame-of-reference difficulty |
| 2510.20198 | *Stuck in the Matrix*, Bai et al. | exists. **Overstated:** the text reports orientation and direction difficulty (e.g. vertical/diagonal word search, centre lines), **not** axis or heading confusion |
| 2603.26323 | *From Human Cognition to Neural Activations*, An et al. | exists. **Overstated:** no axis or direction-error claim in the abstract |

**MINOR N1.** `docs/research_phase3/NOVELTY_ASSESSMENT.md` §2 row (h) says these grid probes "report axis and
heading confusions". Correct this to "report spatial-orientation and frame-of-reference difficulties".

**Novelty judgement.** I agree with the other session's overall assessment.
* "Format changes success" is not novel: Wong et al. 2026, TMLR, arXiv:2602.15858.
* Tool-format effects are not novel: *Notation Matters*.
* The distinctive element remains certified information equivalence plus a matched-state resampling-null
  estimand, with exact vs decision-quality separation.
* The new experiments strengthen the paper by testing the *protocol's* generality:
  * a second model, which also bridges to Wong et al. since they used Phi-4;
  * a second domain;
  * a pre-registered intervention.

  They do not establish new phenomena.
* The mitigation analysis adds little and should stay an appendix item.

## 11. Confirmed issues, ranked

| # | severity | component | issue | evidence |
|---|---|---|---|---|
| W1 | **MAJOR** | workflow | predicates shows `legal_action(run, T1)` but must answer `RUN T1`; the suffix says "exactly as in the state description" | `workflow/render.py` `PredicatesWF.render`, `PROMPT_SUFFIX` |
| W2 | **MAJOR** | workflow | uniform-legal optimal rate 0.506; weak single-step headroom | recomputed on `data/workflow_banks/workflow_calib_v1.jsonl` |
| P1 | MINOR | Phi-4 | batch-5 ≠ batch-1 at the token level; document path-specificity | `results/state_interface/phi4_compat/batch_numerics/batch_numerics.json` |
| P2 | MINOR | Phi-4 | gate pass margin is narrow (CI lower bounds below 0.75); detour ≈ 0.43 | `…/si_final_competence_phi4*/analysis/final_gate.md` |
| M1 | MINOR | mechanism | wall order also changes between conventions | `renderers/mechanism_v1.py`; rendering diff |
| M2 | MINOR | mechanism | no power analysis; about 0.75 power at an effect of 0.10 | this audit's simulation |
| N1 | MINOR | novelty | two grid papers' findings overstated | §10 |
| E3 | MINOR | mitigation | agreement–correctness correlation partly mechanical | `OFFLINE_MITIGATION_RESULTS.md` |
| H1 | MINOR | cross-model | H-axis drops states with zero parsed actions | `reports/phi4_replication/cross_model.py` `diff()` |
| X1 | MINOR | housekeeping | spatial_failure memory written into the ECS 282 Claude memory dir | §4 |

Everything else in §§5–9 is **VERIFIED**.

## 12. Recommended fixes (none changes existing results)

1. **W1 and W2.** Create `workflow_env` serializers `@wf2`:
   * verbatim action labels in predicates;
   * a byte-identical action-catalogue line in the wrapper;
   * a pre-specified headroom criterion for bank generation.

   Re-certify, add a test that every format's legal-action text contains the exact answer strings, regenerate
   *calibration* banks, then run the pilot. Leave `@wf1` in place for history.
2. **M1 and M2.** Add a dated pre-data amendment to `docs/mechanism_v1/EXPERIMENT_SPEC.md` covering wall
   reordering and power. The design does not change.
3. **N1.** Correct the two characterizations in `NOVELTY_ASSESSMENT.md`.
4. **P1, P2, E3, H1.** Add the methods/limitations sentences when writing results. The pre-specified Phi-4
   analysis does not change.
5. **X1.** With your consent, move `spatial-failure-project.md` out of the ECS 282 memory directory.

## 13. Safe to report

* POC v2 (Qwen): exact excess +0.061 [0.046, 0.077]; decision-quality excess +0.058.
* Rollout v1 (Qwen):
  * success format effect p = 0.007 (NL 0.775, KV 0.6625, JSON 0.600, predicates 0.600);
  * SPL p = 0.001;
  * S9 fresh-state single-step excess +0.068;
  * **S1 success-excess not significant (+0.035, p = 0.16)**.
* Phi-4 compatibility, and passing the frozen competence gate on calibration states (as a methods fact, not
  evidence).

## 14. Must remain preliminary or excluded

* Anything from the Phi-4 replication until the run completes and is checksummed, archived and analysed with the
  frozen pipeline.
* All workflow results, since none exist yet (fake smoke only).
* All mechanism results, since none exist yet.
* Offline mitigation (exploratory; post hoc on known data), especially the agreement–correctness correlation.
* Any format "ranking", because of the NL calibration confound.

## 15. Recommended next scientific step

1. **Let the Phi-4 replication finish undisturbed.** Then:
   * make the run read-only, checksum and archive it;
   * run the frozen `analyze` into a separate directory, then `cross_model.py`;
   * apply the pre-registered criterion (one-sided p < 0.05 **and** CI lower bound > 0).

   This is the next paper milestone: a two-model matched-state result.
2. **Next GPU job: the mechanism pilot (about 0.5 h), then the frozen main run (about 3–3.5 h).** The design is
   already frozen and ready, and it is the most direct test of an explanation.
3. **In parallel on CPU:** apply the W1/W2 fixes to the workflow environment, then run its feasibility pilot
   (about 0.6–0.8 h). Freeze a domain gate and evaluation bank before any evaluation run.

## 16. Recommendation

| component | recommendation |
|---|---|
| POC v2, rollout v1 | intact; no action |
| Phi-4 compatibility, gate and replication protocol | **ACCEPT** (MINOR documentation P1/P2) |
| Phi-4 replication results | pending: run in progress |
| `workflow_env/v1` | **ACCEPT WITH FIXES** (W1, W2) before any real-model pilot |
| Mechanism v1 | **ACCEPT** (MINOR amendments M1/M2; may proceed to pilot) |
| Offline mitigation | **ACCEPT as exploratory only** |
| Novelty assessment | **ACCEPT WITH FIXES** (N1) |
