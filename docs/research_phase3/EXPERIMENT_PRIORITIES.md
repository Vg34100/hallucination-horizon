# Which further experiments would strengthen a full paper? (2026-10-14)

**Scope.** These are rankings, not results. GPU costs are estimates from the POC v2 rate: 28.8 s per batch of 5,
about 6.4 h per 4,000 generations on one RTX 5080 with a 14B NF4 model.

**Rating scales.**
* Importance, novelty and isolation (how cleanly one causal factor is isolated): H / M / L.
* Overlap with prior work: L is good.

## Ranked list

| rank | experiment | hypothesis (falsifiable) | importance | novelty | overlap risk | GPU cost | isolates one factor? | publication value |
|---|---|---|---|---|---|---|---|---|
| 1 | **Phi-4 replication** (running / gated) | excess > 0 on `poc_v2` in an independent family | H | M | L (Wong et al. have no matched-state estimand) | 6–7 h | yes (model family only) | **essential** |
| 2 | **Workflow domain matched-state experiment** (after a pilot and a frozen gate) | excess > 0 for certified-equivalent workflow observations; quality excess > 0 | H | M–H | M ("Notation Matters": tool formats) | gate ~20 min; 40 states × 4 × 5 = 800 gens ≈ 1.3 h single-step; +episodes ≈ 2–3 h | yes (domain) | **high**: the cross-domain claim |
| 3 | **Mechanism v1** (frozen) | H1: axis labels reduce wrong-axis errors in predicates; H2: y-down raises wrong-sign errors | M–H | M | L–M (spatial-probe papers; Wong et al. note coordinate difficulty) | pilot 0.5 h; main ~3–3.5 h | **yes**: 2×2×2 factorial | medium–high: turns an exploratory pattern into a tested claim, positive or null |
| 4 | **Mitigation: canonicalization / format ensembling** | (a) majority vote over the 4 formats raises the optimal rate above the best single format; (b) per-state agreement across formats predicts correctness | M–H | M | M | **≈0 extra GPU for (a) and (b)**: computable offline from POC v2, rollout v1 and Phi-4 samples; a live ensembled closed loop costs ≈4× a rollout | (a) yes | medium: practical recommendation |
| 5 | **Temperature** (T = 0.2 vs 0.7 vs 1.0; same bank subset) | excess persists at low T, and the *same*-serializer term shrinks faster than cross | M | M | L | 3 temps × 60 states × 4 × 5 = 3,600 gens ≈ 5.8 h (the 0.7 arm can reuse POC v2 states) | yes | medium: answers "is this just sampling noise?" directly; Wong et al. used T 0.2 |
| 6 | **Different model sizes in one family** (Qwen2.5-7B vs 14B; 32B does not fit at batch 5) | excess decreases with scale | M | M | L | 7B failed the competence path, so it only works on an easier bank, which confounds difficulty | partly | low–medium (competence confound) |
| 7 | **Memoryless vs history-aware agent** (closed loop) | history reduces loop-driven failure differences between formats | M | L–M | **H** (Wong et al.: history vs summary) | ≈ one rollout (6–8 h) | yes | low–medium: overlaps the closest work |
| 8 | **Output token budget** (256 vs 1024) | short budgets amplify format effects through truncation | L–M | L | M | ~3 h | yes | low: truncation is already reported (2.15%) |
| 9 | **Longer horizons / harder states** (bigger grids) | the effect grows with path length or branching | M | L | M | 6+ h | partially; difficulty is confounded with format competence | low–medium |
| 10 | **Alternative prompt presentations** (paraphrased wrappers) | the excess is robust to wrapper paraphrase | M | L | **H** (Sclar et al.; Mizrahi et al.) | 6 h per paraphrase | yes | low; useful only as a robustness appendix |
| 11 | **Second non-spatial family** (e.g. scheduling) | the effect generalizes beyond two domains | M | M | M | as rank 2 | yes | low until rank 2 is done |

## Recommendations

1. **Do now (no GPU): offline mitigation analysis (rank 4a/b)** on the existing frozen raw data, with an analysis
   plan written first.
   * Majority vote over the 4 formats per state from the 20 samples: does it beat the NL-only optimal rate?
   * Calibration: does cross-format agreement predict optimality?

   This is cheap, practically relevant, and needs no new generation.
2. **Next GPU slots, in order, after Phi-4:**
   * workflow pilot (0.5–0.8 h) → workflow competence gate (frozen first) → workflow main experiment;
   * mechanism pilot (0.5 h) → mechanism main (3–3.5 h).
3. **Temperature (rank 5)** only if reviewers are likely to press the "it's sampling noise" objection. The
   same-serializer null already answers it in principle.
4. **Do not prioritize** history-aware agents or prompt paraphrases. They overlap most with Wong et al. and Sclar
   et al. and isolate less.
5. **Additional models:**
   * Gemma-3-12B-it as a third family only if Phi-4 passes and replicates, to push toward "two of two" or
     "three of three".
   * If Phi-4 fails the gate, Gemma is the pre-identified backup, but its weaker reported planning numbers make a
     gate pass uncertain.

## Expected information gain (short form)

* **Phi-4.** Either result is informative: a replication supports generality; a failed replication bounds the
  claim.
* **Workflow.** The largest increase in scope. A null result would be very informative too (the effect may be
  geometric).
* **Mechanism.** H1 positive → an actionable mitigation (label axes). H1 null → the axis errors are not a
  tuple-binding artefact. Either way the exploratory claim is settled honestly.
