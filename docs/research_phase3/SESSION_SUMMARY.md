# Phase 3 session summary and handoff (2026-10-14 local / 2026-10-15 UTC)

Branch `phase3-replication`, created from `rollout-v1-frozen` (`b1ad353`). All work is committed locally; nothing
is pushed.

## 0. Prior results re-verified (unchanged)

* The POC v2 raw run (5 files) and the rollout v1 raw run (7 files) match their SHA-256 manifests. Both archive
  tarballs match.
* `poc_v2` / `rollout_v1` banks and configs are byte-identical to the frozen commits. The only "diff" is files
  newly *tracked* (`reports/poc_v2/…`, checksums): additions, not modifications.
* Numbers confirmed from the saved analyses. These are different findings and must stay distinct:

| run | finding | value |
|---|---|---|
| POC v2 | exact-action excess | +0.061 [0.046, 0.077], p ≤ 0.001 |
| POC v2 | decision-quality excess | +0.058 |
| rollout v1 | success format effect (primary) | p = 0.007; NL 0.775, KV 0.6625, JSON 0.600, predicates 0.600 |
| rollout v1 | SPL format effect | p = 0.001 |
| rollout v1 | single-step replication on the 40 start states | excess +0.068 [0.035, 0.106] |
| rollout v1 | success-excess (S1) | **not significant**: +0.035 [−0.015, 0.092], p = 0.16 |

## 1. Phi-4 independent-model replication

**Records.** Spec `docs/phi4_replication/EXPERIMENT_SPEC.md` (pre-output); results
`docs/phi4_replication/COMPATIBILITY_AND_GATE.md`.

**Compatibility.**
* `microsoft/phi-4` @ `2db69c1c…`, MIT, not gated, about 29 GB downloaded.
* NF4/bf16 loads in about 12 s.
* Input audit 40/40 passed: one user turn, no system turn.
* Sampler checks: batch-1 exactness 8/8; deterministic; group-size invariant; row independent.
* Batch-1 vs batch-5 TV: mean 0.004 (Qwen: 0.009).

**Gate.** The unchanged `final_competence_gate/v1` on the fresh `final_competence_v3` bank **passed on both
paths**:

| path | optimal | invalid | parse failure |
|---|---|---|---|
| sequential | 0.795 | 0.030 | 0.015 |
| batched | 0.805 | 0.010 | 0.020 |

**Cost.** Estimated about 5.8–7 h, below the 9.6 h approval threshold.

**Launched** 2026-10-14 22:25:46 PDT, as the only GPU job.

| item | value |
|---|---|
| tmux session | `phi4_poc` |
| log | `~/phi4_logs/phi4_poc_20261014_222546.log` |
| run dir | `results/state_interface/phi4_replication/si_poc_v2_phi4-hf-7361c55817`; identity hash `7361c558…` = launch manifest |
| manifest | `docs/phi4_replication/launch_manifest.json` (commit `b5d1cc4`, clean tree) |
| resume | re-run the same command; completed cells are skipped |
| interim checks | only counts, errors and memory: 20 generations at 22:27, 0 errors, 12.4 GB on the card. **No outcome fields were inspected.** |

**After completion:**

```bash
cd ~/dev/spatial_failure
R=results/state_interface/phi4_replication/si_poc_v2_phi4-hf-7361c55817
chmod -R a-w $R && (cd $R && sha256sum *.jsonl config.json) > docs/phi4_replication/raw_results.SHA256SUMS
mkdir -p ~/phi4_archive && tar --sort=name --mtime='2026-10-15' -czf ~/phi4_archive/phi4_si_poc_v2_phi4-hf-7361c55817_raw.tar.gz -C $(dirname $R) $(basename $R)
mkdir -p results/state_interface/phi4_replication_analysis && cp -r ... # analyze via read-only symlinks, as for POC v2
python -m state_interface.cli analyze --run <analysis workspace>
python reports/phi4_replication/cross_model.py --qwen results/state_interface/poc_v2/si_poc_v2_qwen14b-hf-db1b8c434b --phi4 $R --out reports/phi4_replication/cross_model.json
python reports/phase3_offline/mitigation.py --run $R --out reports/phase3_offline/mitigation_phi4_poc_v2.json
```

## 2. Non-gridworld environment: `workflow_env/v1` (CPU prototype done)

* **Design:** `docs/workflow_v1/DESIGN.md`. A permission-aware task-dependency tool simulation:
  * `RUN <task>` with prerequisites and a required permission;
  * `GRANT <perm>` paid in credits;
  * revocations.
* **Ground truth:** exact BFS. Action categories are optimal, suboptimal, dead-end, illegal and parse failure.
* **Interface:** four certified serializers (`*@wf1`), a strict parser, a pool-based resumable runner, metrics.
* **Bank:** calibration-only `data/workflow_banks/workflow_calib_v1.jsonl`, 24 states.
* **Tests:** 11 tests, including mutation catching, resume identity, a zero-excess negative control and a
  detected positive control.
* **Fake smoke:** pipeline only.
* **Real pilot:** configured, **not run** (`configs/workflow_v1/workflow_pilot_qwen14b.json`, about 35–50 GPU
  minutes). It runs after Phi-4 finishes.

## 3. Mechanism v1 (frozen before data; not run)

* **Spec:** `docs/mechanism_v1/EXPERIMENT_SPEC.md`.
* **Design:** a 2 × 2 × 2 factorial of convention (y-up/y-down) × axis labelling (bare/labelled) × format
  (NL/predicates), with 8 certified serializers (`*@mech1`). The y-up bare cells are byte-identical to the frozen
  v2 serializers.
* **Hypotheses:**
  * H1 (primary): labelling reduces wrong-axis errors on vertical states in predicates;
  * H2: y-down raises wrong-sign errors;
  * H3: the labelling effect is larger in predicates than in NL.
* **Banks:** pilot 8 states; main 48 unique-optimal states, balanced by direction.
* **Analysis:** `analysis/mechanism.py`, tested with a planted effect, a null, and a fake end-to-end run (H1
  p = 0.66 under the fake agent).
* **Tooling bug found and fixed:** the fake provider could not decode the new serializers, which produced a
  spurious effect.
* **Cost:** pilot 320 generations (about 0.5 h); main 1,920 generations (about 3–3.5 h). Neither has been run.

## 4. Exploratory offline result (no GPU)

`docs/research_phase3/OFFLINE_MITIGATION_RESULTS.md` (plan committed before computing):
* At equal budget, a cross-format majority of 4 votes gives 0.780. That beats the average same-format majority by
  +0.019 [0.009, 0.031], but loses to NL by −0.090. NL is confounded by calibration.
* Cross-format agreement correlates with optimality: Spearman 0.70.
* One model, post hoc.

## 5. Planning documents

* `docs/research_phase3/EXPERIMENT_PRIORITIES.md`: ranked further experiments with costs.
* `docs/research_phase3/NOVELTY_ASSESSMENT.md`: Wong et al. (full text), Notation Matters (full text), UniACE.

## 6. Tests

`python -m pytest`: **383 passed, 1 skipped** (repo venv, no torch). There were 361 before this session; the new
tests cover Phi-4 config identity, mechanism serializers and analysis, and the workflow environment.

## 7. GPU queue (strictly sequential; nothing may overlap the running replication)

| order | job | estimated time |
|---|---|---|
| 1 | Phi-4 replication | done 2026-10-15 (5 h 46 min) |
| 2 | workflow pilot | done (58 min; FAIL) |
| 3 | mechanism pilot | done (34 min; NO-GO) |
| 4 | (decision) mechanism main | 3–3.5 h |
| 5 | workflow gate + main experiment, after a frozen gate | ≈ 2–4 h |

## 8. Update (2026-10-14, 22:45–23:10 PDT): audit and fixes

* **Independent audit:** `docs/reviews/2026-10-14_cross_session_audit.md`. No blockers.
* **Resolutions:** `docs/reviews/2026-10-14_audit_resolutions.md`.
* **Workflow:** interface **`wf2`** (exact action labels), with a calibration bank `workflow_calib_v2` that passes
  the pre-specified design criteria F1–F5 (`docs/workflow_v1/DESIGN_v2_AMENDMENT.md`). The pilot is single-step
  only and not run.
* **Mechanism:** pre-data amendment §7 covers wall ordering, power and runtime. Hypotheses, banks and analysis
  are unchanged; nothing was run.
* **Phi-4:** still running at 22:59 (390/4000). After it exits, run `bash reports/phi4_replication/finalize.sh`.
  The script refuses while the run is active. It verifies the run, makes it read-only, checksums and archives it,
  then runs the frozen analysis, `cross_model.py` and the exploratory mitigation.
* **Next GPU job (after Phi-4 is finalised; needs approval):** the workflow feasibility pilot, about 55–80 min.
  See the resolutions doc.

## 9. Update (2026-10-15): Phi-4 finalised; both feasibility pilots run

Full report: `docs/research_phase3/PROGRESS_REPORT_2026-10-15.md`. Reproducibility:
`docs/research_phase3/REPRODUCIBILITY.md`. Drive text: `docs/research_phase3/DRIVE_UPDATE_2026-10-15.md`.

| experiment | verdict | key numbers |
|---|---|---|
| Phi-4 replication (4,000 gens) | **NOT REPLICATED** | excess +0.004 [−0.002, 0.011], p = 0.10; Phi-4 − Qwen −0.057 [−0.073, −0.040]; optimal 0.842 |
| workflow `wf2` pilot (480 gens, 58 min) | **FAIL** (P1, P4) | parse failures 0.108–0.192; truncation 6.5%; optimal 0.556 vs baseline 0.286 (P2, P3 pass) |
| mechanism v1 pilot (320 gens, 34 min) | **NO-GO** (G1) | `predicates_yup_bare` parse failures 0.125; G2 28 wrong-axis |

**GPU queue now.** Nothing is running, and nothing is approved. The next decisions are the user's:
* the workflow re-pilot (prompt v3, 2,048 tokens, fresh calibration bank);
* the mechanism decision: stop, or amend and re-pilot;
* optionally, a third model family.

Neither main experiment was launched.
