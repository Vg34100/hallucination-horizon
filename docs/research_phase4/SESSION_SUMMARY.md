# Phase 4 session summary (2026-10-16 → 2026-10-21)

Branch `phase3-replication`; local commits only, nothing pushed. Every pre-registered rule was applied unchanged,
and no frozen config, bank, hypothesis or raw result was modified. Reproducibility: `REPRODUCIBILITY.md`.
Job register: `reports/ops/JOBS.md`.

## 1. What ran

| study | status | report |
|---|---|---|
| wf3 workflow feasibility pilot (480) + prompt attribution (240) | PASS P0–P4 | `docs/workflow_v1/PILOT_v3_RESULTS.md` |
| mechanism v2 pilot (320) | GO | `docs/mechanism_v2/PILOT_RESULTS.md` |
| **workflow evaluation v1** (5,000) | complete; interrupted by the 10-16 WSL shutdown at 3,205, resumed 10-21 | `docs/workflow_v1/EVAL_v1_RESULTS.md` |
| **Gemma 4 12B gate** (2 × 200 + sampler checks) | **PASS** on both paths; check A 0/8 (RNG-stream cause) | `docs/gemma4_replication/GATE_RESULTS.md` |
| **mechanism v2 main** (1,920) | complete | `docs/mechanism_v2/MAIN_RESULTS.md` |
| Gemma POC v2 replication (4,000) | **not launched**: projected 9.8 h > 8 h, plus the check-A decision | — |

**Operations.**
* The 10-16 chained queue died with WSL. Its mechanism launcher also had a latent bug: `grep` on a nonexistent log
  read stdin.
* Under WSL, `nvidia-smi` lists no compute processes, so the old "GPU idle" checks were ineffective.
* Jobs now run as standalone tmux sessions with a process guard (`reports/ops/gpu_guard.sh`). Each job is launched
  only after the previous one is verified.

## 2. Main results

**Workflow evaluation v1** (Qwen2.5-14B, 200 fresh states, wf3 prompt):
* H-W1 exact excess **+0.028 [0.018, 0.039]**, p = 0.001: supported.
* H-W2 +0.030 [0.019, 0.040].
* **Placebo NC1** (JSON vs JSON with reordered keys): **+0.017 [0.004, 0.031]**, p = 0.007, i.e. positive.
* **NC2** (format pairs − placebo) +0.011 [−0.005, 0.026], p = 0.09: **not significant**.
* Parse failures 1/5,000.
* Exploratory: optimal rate NL 0.807 > JSON 0.748 ≈ KV 0.730 > predicates 0.690. NL − predicates **+0.117
  [0.079, 0.156]**, vs placebo +0.013 [−0.020, 0.048].

**Gemma gate:**
* PASS 6/6 on both paths: optimal 0.975 / 0.985, parse failure 0.025 / 0.010.
* Sampler checks C/D/E pass; A is 0/8 token-identical.
* Diagnostic: `generate()` and the frozen-loop logits are bit-identical at all 1,960 steps, so the divergence is in
  the RNG stream, not in the distribution.

**Mechanism v2 main** (Qwen, 48 states):
* **H1 +0.163 [0.054, 0.267], p = 0.006: supported.** S1 has the same sign; no parse-failure confound;
  budget-robust.
* **H3 +0.183 [0.100, 0.263]: supported.**
* **H2 +0.040 [−0.058, 0.140], p = 0.23: not supported (inconclusive).**
* Exploratory:
  * labels close about 59% of the predicates–NL wrong-axis gap; a residual of 0.125 [0.058, 0.192] remains;
  * a general vertical-shift account of H1 cannot be excluded: binding component +0.117 [−0.012, 0.246].

## 3. Evidence inventory

| finding | status |
|---|---|
| Qwen2.5-14B: information-equivalent formats change the gridworld next-action distribution beyond resampling (POC v2 +0.061 [0.046, 0.077]) | **confirmatory**, but **uncalibrated against a placebo surface change** |
| Qwen: format affects closed-loop gridworld success (rollout v1, p = 0.007; NL 0.775 vs JSON/predicates 0.600) | confirmatory |
| Phi-4: no matched-state excess (+0.004 [−0.002, 0.011]); Phi-4 − Qwen −0.057 [−0.073, −0.040] | confirmatory (not replicated; model difference) |
| Qwen workflow domain: exact excess > 0 (H-W1) | confirmatory |
| Workflow: the estimator responds to a semantically null key reordering (NC1 > 0) | confirmatory (pre-specified negative control) |
| Workflow: format pairs move the policy more than the placebo pair (NC2) | **not supported** (p = 0.09; upper bound 0.026) |
| Workflow: format changes decision quality (NL best, predicates worst), beyond the placebo | **exploratory** |
| Gridworld and workflow share the format ordering NL > structured > predicates (Qwen) | exploratory, descriptive |
| Axis labels reduce predicates vertical wrong-axis choices (H1) and do so more than in NL (H3) | **confirmatory** (input intervention, one model) |
| y-down increases wrong-sign errors (H2) | not supported / inconclusive |
| The labelling effect is axis binding rather than a vertical shift | exploratory, unresolved |
| Gemma 4 passes the competence gate | calibration only |
| Model strength vs sensitivity | **unsupported**: 2 evaluated families; Gemma not run |
| Any claim about internal mechanisms | unsupported (input interventions only) |

## 4. Effect on the paper's claims

**Strengthened.**
* There is a real, robust format → decision-quality effect for Qwen in two domains. The ranking is the same, and
  in the workflow domain parse failures play no role.
* A concrete, partly confirmed input-level account of one failure mode: unlabelled tuples cause wrong-axis moves.

**Weakened.**
* The headline estimator (matched-state disagreement excess) is **not format-specific**. In the workflow domain, a
  null key-order change produced about 60% of the effect, and real formats did not significantly exceed it.
* The gridworld +0.061 has no placebo floor.
* Generality across models is still unshown: Phi-4 null, Gemma not run.

## 5. Remaining work, by value

1. **A gridworld placebo arm on POC v2** (200 states × 1 surface-null serializer × 5 = 1,000 generations, about
   1.5–2 h). This calibrates the headline effect, which is the most important open question for the paper.
2. **The Gemma replication** (9.8 h; needs approval for the cost and the check-A diagnosis). Gemma's very high
   competence (0.98) makes ceiling effects likely.
3. **A confirmatory format-quality test with a placebo-floor primary**, on fresh workflow states. The workflow
   episode component (4–6 h) would add success consequences.
4. More models (the cached Qwen2.5-7B scale pair) and a realistic benchmark slice (τ²-bench matched decision
   points).
