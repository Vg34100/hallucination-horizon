# Key-order study v1: which part of the JSON key order moves the agent? (designed 2026-12-29; NOT run)

Pre-registration. Written, tested and committed before any order-study output exists. Nothing here may change after
the first stage-A row is written; any later change is a logged amendment.

## 1. Why

Placebo v1 (`reports/placebo_v1/RESULTS.md`) found that reordering the keys of `json@v2` changes Qwen2.5-14B's
actions as much as switching formats: placebo excess +0.071 against a 4-format excess of +0.061, and NC2-G −0.010
(p = 0.75). The optimal-action rate also fell from 0.696 to 0.551. The placebo changed two things at once:

* the **top-level** order (state content `walls`, `goal`, `agent` first; frame information last);
* the **inner** orders (`grid`, `origin`, `axes`, and every action delta reversed).

This study (a) replicates the placebo effect on a fresh machine, (b) separates the two factors, (c) measures how
much meaningless key orders vary in general (a "key-order floor"), and (d) tests whether the four primary formats
exceed that floor when everything runs on the same machine.

## 2. Design

* Model, bank, prompt, parser, sampler, seeds and generation settings: exactly POC v2 (`configs/poc_v2/poc_v2_qwen14b.json`),
  200 states × 5 samples. Configs differ from POC v2 only in `_comment`, `name`, `serializers`, `output_dir` (tested).
* Stage A, `configs/order_v1/order_v1_A_qwen14b.json`, 6 arms, 6,000 generations:
  * `json@v2`: reference.
  * `json_keyorder@v2`: the placebo v1 order (both factors).
  * `json_toporder@v2`: only the top-level order changed.
  * `json_innerorder@v2`: only the inner orders changed.
  * `json_perm1@v2`, `json_perm2@v2`: two top-level orders drawn once with `random.Random(20261229)`, then fixed as
    literals in `src/state_interface/renderers/order_v1.py`. They are not chosen to test any hypothesis.
* Stage B, `configs/order_v1/order_v1_B_qwen14b.json`, 3 arms, 3,000 generations: `key_value@v2`,
  `natural_language@v2`, `predicates@v2`.
* Every variant renders the same values, lists, list order and line count as `json@v2`, keeps `legal_actions`
  last and the actions in N, S, E, W order, and certifies on all 200 states (tested).
* Expected run ids: `si_order_v1_A_qwen14b-hf-a16bc9b9f7`, `si_order_v1_B_qwen14b-hf-ae1f9f0136`.

## 3. Machine rule

All stages of this study run on **one machine** (planned: luso, RTX 3090 Ti) in the project venv built from
`requirements-hf.lock.txt`. A different GPU gives different tokens even with identical packages and seeds, so:

* rows from this study are never combined with rows from POC v2, placebo v1 or any other machine;
* the comparisons in section 5 use only stage A and stage B rows;
* every run records host, GPU and driver in its log (`launch.sh`).

## 4. Procedure (each step needs approval to launch)

0. **Speed check** (`launch.sh smoke`): `configs/order_v1/order_v1_smoke.json`, all 9 arms on 3 states of the
   already-consumed calibration bank, 135 generations. Not paper data. Gives seconds per generation on the machine.
1. **Stage A** (`launch.sh A`). Runtime ≈ 6,000 × measured s/gen; at the 5080's 5.5–8 s that is 9–13 h. Resumable.
2. **Stage B** (`launch.sh B`), on the same machine. 3,000 generations, about half of stage A.
3. Analysis: `reports/order_v1/analysis.py --stage-a <A> [--stage-b <B>]`. Stage A alone gives P1–P3.

Launch through the machine's GPU queue, e.g. `gpu-queue run order-A --need-gb 13 -- bash reports/order_v1/launch.sh A <log>`.

## 5. Analysis (frozen in `reports/order_v1/analysis.py`)

Excess is the POC v2 estimand: per state, cross-serializer minus same-serializer exact-action disagreement, with
parse failure as its own outcome. Permutation p: 1,000 state-stratified; bootstrap CIs: 2,000 state resamples;
sign-flip p: 10,000. RNG seed 20261229.

* **P1, placebo replication:** excess within {json, json_keyorder}. Positive iff p < 0.05 and CI lower > 0.
* **P2, decomposition:** for each of the 5 variants V: excess within {json, V} (one-sided) and the optimal-rate
  difference V − json (two-sided sign-flip). Holm correction over the 5 variants, separately per family.
  A factor arm (`json_toporder`, `json_innerorder`) **carries** the placebo effect iff its excess is Holm-significant
  and at least half the `json_keyorder` excess.
* **P3, key-order floor:** per state, the mean over the 5 variants of the {json, V} excess. Mean, CI and range.
* **P4, formats vs floor (needs stage B):** per state, mean of the 6 primary-format pair excesses minus the floor.
  Formats **exceed the floor** iff one-sided p < 0.05 and CI lower > 0. Also reported: the 4-format excess on this
  machine (a POC v2 replication on new hardware) and NC2-G with `json_keyorder` alone (a placebo v1 replication).
* Descriptive: quality-outcome rates per arm with state-bootstrap CIs.

## 6. Interpretation, fixed now

| result | reading |
|---|---|
| P1 not positive | the placebo v1 effect did not replicate on new hardware; report both, claim nothing about order |
| only `toporder` carries | where the *blocks* sit matters (e.g. state before frame), not small inner swaps |
| only `innerorder` carries | small inner swaps (width/height, dx/dy) matter more than block placement |
| both carry | both kinds of reordering matter; the model is broadly order-sensitive |
| neither carries, P1 positive | the effect needs both changes together (interaction), or is spread thin |
| P4 formats exceed floor | format type matters beyond meaningless reordering, on this machine |
| P4 not | format sensitivity is not distinguishable from key-order sensitivity |

Perm arms are not interpreted one by one. They only feed the floor (P3) and the Holm families.

## 7. Never done

* No model output is repaired, and no fallback action is substituted.
* No frozen POC v2 or placebo v1 file is modified.
* No row from another machine enters this analysis.
* Order-study serializers are never added to the primary serializer set.
