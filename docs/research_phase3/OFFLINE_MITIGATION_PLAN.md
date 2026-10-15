# Offline mitigation analysis: format ensembling (EXPLORATORY; plan written before computing)

Written 2026-10-14, before any of these quantities were computed.

**Data.** Frozen raw POC v2 generations (read-only; checksums verified this session). The same script will be
applied unchanged to the Phi-4 replication once it is complete. No new generations.

**Status.** EXPLORATORY: it is not in the POC v2 pre-registration. It uses only samples that already exist and
selects nothing from final-bank outcomes. It reports every quantity computed.

## Question

Can an evaluator reduce representation sensitivity by **ensembling over certified-equivalent formats** instead of
fixing one format, at **equal sample budget**?

## Quantities (state-level, then mean over states; state-clustered bootstrap CIs, B = 2000, seed 20261014)

**E1. Majority-of-4 optimal rate.** Majority vote over 4 samples; ties are broken uniformly at random, and the
expectation is computed exactly. Parse failures count as a non-optimal vote category.
* (a) **Cross-format ensemble:** one sample from each of the 4 formats, averaged exactly over all 5⁴ = 625
  combinations.
* (b) **Single-format ensemble** for each format: 4 of its 5 samples, averaged over all 5 subsets.

  Reported:
  * (a) − (b) for each format (paired by state);
  * (a) − mean over formats of (b), which is the evaluator who does not know which format is best;
  * (a) − max over formats of (b), where the max is chosen *post hoc*. That makes it optimistic for (b); it is
    reported only as a bound.

**E2. Single-sample optimal rate per format** (reference): the POC v2 numbers, recomputed.

**E3. Agreement as a reliability signal.** Spearman correlation across states between cross-format agreement
(1 − cross-serializer exact disagreement) and the mean optimal rate, with a bootstrap CI.

**E4. Variance reduction.** Across states, the variance of the per-state optimal rate under (a) vs (b).

## Interpretation rules (fixed now)

* **(a) > mean (b) with CI > 0:** ensembling over formats is a cheap guard when the best format is unknown.
* **(a) < max (b):** a single well-chosen format can beat ensembling. Here that format is NL, which was itself
  tuned on NL, so this is confounded.
* **Not a claim about any reasoning mechanism.**
