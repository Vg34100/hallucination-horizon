# Resolution of the 2026-10-14 cross-session audit findings

Audit: `docs/reviews/2026-10-14_cross_session_audit.md` (commit `2008242`). It is kept unchanged as the record.
This file tracks what was done about each finding. All work is CPU only; no GPU job was started.

## Status by finding

| # | severity | resolution | commit / artifact |
|---|---|---|---|
| W1 | MAJOR | **Resolved.** New interface `wf2`: `predicates@wf2` writes `legal_action("RUN T1").`, and prompt `wf_brief_reasoning_final/v2` adds a byte-identical `Available actions: …` catalogue. NL, JSON and KV render byte-identically to `wf1`. Tests check that every legal-action answer string appears verbatim in every format. `wf1` is preserved | `a7e99e1`, `3d0e384`; `src/state_interface/workflow/render.py`; `tests/test_workflow_wf2.py` |
| W2 | MAJOR | **Resolved at the design level.** Criteria F1–F5 were pre-specified (`a63866f`) before any wf2 code or bank existed. The generator was tuned on a design-only seed, with every setting logged. The calibration bank `workflow_calib_v2` was generated once on a fresh seed. **F1 0.286** (wf1: 0.506), **F2 0.374** (wf1: 0.610), F3–F5 pass. Pilot criteria P1–P4 are also fixed | `a63866f`, `a7e99e1`, `3d0e384`; `docs/workflow_v1/DESIGN_v2_AMENDMENT.md`; `docs/workflow_v1/wf2_feasibility.json`; `reports/workflow_v2_design/tuning_log.json` |
| M1 | MINOR | **Resolved** by a dated pre-data amendment: wall-list order changes with the convention, so H2 is interpreted as a whole-rendering effect. H1 is unaffected | `2a5d1ac`; `docs/mechanism_v1/EXPERIMENT_SPEC.md` §7.1 |
| M2 | MINOR | **Resolved** by a power simulation and a pre-data amendment. H1 power is 0.30–0.35 / 0.74–0.80 / 0.95 for δ = 0.05 / 0.10 / 0.15. A null may be reported only as "no evidence of an effect ≥ about 0.15" | `2a5d1ac`; `reports/mechanism_v1_design/power_h1.{py,json}`; spec §7.2 |
| N1 | MINOR | **Resolved.** The three grid papers are now described as their texts support. Axis confusion is stated to be our own exploratory observation. The contribution scope is restated | `3a4c106`; `docs/research_phase3/NOVELTY_ASSESSMENT.md` |
| P1 | MINOR | **Resolved (2026-10-15).** Methods sentence on batch-5 path specificity added to the Phi-4 results report (§1, "inference path") | `docs/phi4_replication/RESULTS_REPORT.md` |
| P2 | MINOR | **Resolved (2026-10-15).** Per-format optimal / invalid / parse-failure rates and direct/detour competence are reported beside the excess. On the 70 evaluation detour states Phi-4 reaches 0.681 (Qwen 0.529), so the gate's weak detour estimate did not carry over | `docs/phi4_replication/RESULTS_REPORT.md` §2 |
| E3 | MINOR | **Addressed (2026-10-15).** Phi-4 shows the same agreement–optimality Spearman (0.70) with about zero excess, which supports the audit: the correlation is largely mechanical. It stays exploratory and is not a finding | `docs/phi4_replication/RESULTS_REPORT.md` §3.4; `reports/phase3_offline/mitigation_phi4_poc_v2.json` |
| H1 (cross-model) | MINOR | **Resolved (2026-10-15).** The H-axis test dropped no states (74 vertical-optimal, 75 horizontal-optimal control); reported | `docs/phi4_replication/RESULTS_REPORT.md` §2 |
| X1 | MINOR | **Open; needs user consent.** Move or delete `~/.claude/projects/-home-pablo-dev-ecs282-project/memory/spatial-failure-project.md` | n/a |

**Additional finding (new, MINOR, resolved).** The `wf1` pilot's cost estimate ("35–50 min") understated episode
cost: each newly reached state needs its own batch of 5. The `wf2` pilot is single-step only, since its criteria
need only single-step data, with a re-estimated runtime. See `DESIGN_v2_AMENDMENT.md` §5.

**Phi-4 post-completion tooling (new).**
* `reports/phi4_replication/verify_run.py` and `finalize.sh` (`f513a0b`).
* The procedure refuses to run while the replication is active.
* It was dry-run on a scratch copy of the frozen Qwen run: re-analysis reproduced the frozen POC v2 excess
  exactly, and the Qwen-vs-Qwen cross-model difference was exactly 0.

## Next GPU experiment: recommendation (needs user approval)

Both candidates are ready. Neither may run until the Phi-4 replication has finished and been finalised: one GPU
job at a time.

| | workflow feasibility pilot (`wf2`) | mechanism pilot (`mech1`) |
|---|---|---|
| config | `configs/workflow_v2/workflow_pilot_v2_qwen14b.json` | `configs/mechanism_v1/mechanism_pilot_qwen14b.json` |
| size | 24 calibration states × 4 formats × 5 = 480 generations (96 batches), single step | 8 pilot states × 8 serializers × 5 = 320 generations (64 batches) |
| runtime | about **55–80 min**; hard upper bound about 90 min (Qwen inputs are 505–689 tokens, against about 300 in the gridworld) | about **25–45 min** |
| success criteria (pre-specified) | P1 parse failures ≤ 0.10 in each format; P2 pooled optimal rate above the uniform-legal baseline (0.286), bootstrap CI lower bound > 0; P3 pooled optimal ≤ 0.95; P4 truncation ≤ 5% | go rule: parse failures ≤ 0.10 in every cell, and at least one predicates vertical-optimal wrong-axis choice |
| what it unlocks | a frozen domain gate, a fresh evaluation bank and a full cross-domain experiment (several GPU-hours; the paper's **generality** claim) | the frozen main experiment, 1,920 generations, about 2.5–4.4 h (a **mechanism** claim, Qwen-specific) |

**Possible outcomes and what each teaches.**

*Workflow pilot:*
* **All of P1–P4 pass.** Qwen is competent but not at ceiling on a non-spatial certified task. The domain can
  carry the matched-state estimand. Next: freeze a gate and an evaluation bank.
* **P2 fails** (no better than random legal). The task is too hard for a 14B model at this size, so any excess
  would be noise around incompetence. Reduce instance size *on calibration states*, re-check F1/F2, and re-pilot.
* **P3 fails** (ceiling). Too easy; little room for format effects. Increase difficulty within F1–F5.
* **P1 fails for one format.** A format-specific output problem. That is informative about interface brittleness,
  but it must be fixed and re-versioned before an evaluation, never tuned on evaluation states.

*Mechanism pilot:*
* **Go.** Run the frozen main experiment. Either H1 outcome is interpretable within the stated power limits.
* **No wrong-axis choices on fresh pilot states.** The POC v2 axis pattern may not recur at this rate. The main
  experiment would mostly measure zeros, so reconsider before spending 3–4 h.

**Recommendation: run the workflow feasibility pilot first,** after Phi-4 is finalised.
1. **It targets the paper's biggest remaining weakness.** A single spatial environment family is the main reviewer
   objection, and the generality of the *protocol* is where the contribution is distinct from Wong et al.
2. **It is the gate to the longest pipeline** (pilot → gate → evaluation bank → main run), so learning early
   whether the domain is viable has the most planning value. A failure means CPU redesign work, which can then
   overlap with the mechanism GPU runs.
3. **The mechanism study is fully frozen and has no dependency on anything,** so deferring it costs nothing. Its
   answer is Qwen- and gridworld-specific.

**How the Phi-4 result changes this.**
* **If Phi-4 replicates,** the order above stands: a cross-domain test comes next.
* **If Phi-4 does not replicate,** run the workflow pilot first anyway. Whether the effect generalises across
  domains for the model that shows it is then the most decision-relevant question. The mechanism study becomes
  "what is specific to Qwen".

**Outcome (2026-10-15).** Both pilots ran after Phi-4 was finalised, one at a time, with the criteria unchanged.
* The workflow pilot **failed** P1 and P4: output format and truncation. Competence was fine.
* The mechanism pilot returned **NO-GO** on G1: one cell at 0.125 parse failures. G2 passed with 28.
* Neither main experiment was launched.
* See `docs/workflow_v1/PILOT_RESULTS.md`, `docs/mechanism_v1/PILOT_RESULTS.md` and
  `docs/research_phase3/PROGRESS_REPORT_2026-10-15.md`.
