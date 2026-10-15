# Offline format ensembling on frozen POC v2 (Qwen2.5-14B): EXPLORATORY results

Plan: `OFFLINE_MITIGATION_PLAN.md` (committed before computing, `6fa54ba`).
Script: `reports/phase3_offline/mitigation.py`.
Output: `reports/phase3_offline/mitigation_qwen14b_poc_v2.json`.

Data: the 200 POC v2 states × 4 formats × 5 samples, read-only. No new generations.
Every value below is a state mean; brackets are 95% state-bootstrap CIs (B = 2000).

## Equal-budget majority voting (4 samples per decision)

| policy | optimal rate |
|---|---|
| single sample: NL / JSON / KV / predicates | 0.834 / 0.696 / 0.699 / 0.602 (recomputed; matches the POC v2 report) |
| majority of 4, **one sample from each format** | **0.780 [0.736, 0.823]** |
| majority of 4, same format: NL | 0.870 [0.830, 0.907] |
| majority of 4, same format: JSON | 0.744 [0.686, 0.796] |
| majority of 4, same format: KV | 0.762 [0.711, 0.813] |
| majority of 4, same format: predicates | 0.665 [0.608, 0.721] |

Paired differences (cross-format ensemble − same-format ensemble):

| contrast | difference |
|---|---|
| − JSON | +0.036 [+0.003, +0.071] |
| − KV | +0.017 [−0.010, +0.045] |
| − predicates | +0.115 [+0.080, +0.151] |
| − NL | **−0.090** [−0.121, −0.060] |
| − mean of the four formats | **+0.019 [+0.009, +0.031]** |

## Agreement as a reliability signal

* The Spearman correlation across states between cross-format agreement and mean optimal rate is
  **0.70 [0.59, 0.78]**.
* Across-state variance of the optimal rate is 0.099 for the cross-format ensemble, against 0.083 (NL) to 0.170
  (predicates) for single-format ensembles.

## Reading (exploratory; one model, post hoc)

* **Ensembling helps only when the best format is unknown.** It beats the *average* fixed-format evaluator at
  equal budget, but only modestly. It loses clearly to NL voting with itself.
  * NL is also the format the interface was calibrated on, so "NL is best" stays confounded.
  * Reported as an honest negative for "ensembling is a free lunch".
* **Agreement predicts correctness.** States where formats agree are mostly answered correctly. Format
  disagreement is therefore a label-free warning sign for an evaluator.
  * Caveat: the link is partly mechanical. A state answered optimally everywhere necessarily has high agreement,
    unless there are ties. A within-format agreement comparison was *not* pre-specified and was not computed.
* **Next step:** the same script, unchanged, will be run on the Phi-4 replication once it completes. Only then
  can either pattern be called robust.
