# Gridworld placebo v1: specification (frozen before any placebo output, 2026-12-27)

## 1. Why

The headline result is POC v2: Qwen2.5-14B, 200 states, matched-state exact excess +0.061 [0.046, 0.077]. It has
no placebo floor.

In the workflow domain, a semantically null change (JSON keys reordered) produced a positive excess (NC1 +0.017).
The real formats did not significantly exceed that change (NC2 +0.011, p = 0.09). So the open question for the
gridworld is whether +0.061 is format-specific, or whether any surface change to the text would produce much of it.

This study adds the missing negative control to POC v2. It is a calibration of an existing confirmatory result. It
does not create a new primary format.

## 2. Design

| item | value |
|---|---|
| states | the 200 POC v2 states, `data/state_banks/poc_v2.jsonl` (unchanged; sha256 `2ad1bf01…`) |
| model, sampler, prompt, parser, generation | identical to `configs/poc_v2/poc_v2_qwen14b.json`: Qwen2.5-14B-Instruct NF4, `per_row_seeded_batch/v2` batch 5, `brief_reasoning_final/v1`, `final_line/v1`, T 0.7, top-p 0.95, 1,024 tokens, seed 20261007 |
| placebo serializer | `json_keyorder@v2` (`src/state_interface/renderers/placebo_v2.py`) |
| placebo pair | {`json@v2`, `json_keyorder@v2`} |
| samples | 5 per state × serializer |

**The placebo serializer.** `json_keyorder@v2` is `json@v2` with every JSON object's keys in reverse order. Two
exceptions: `legal_actions` stays last, and the `actions` map keeps the N, S, E, W order.

It has the following properties, all enforced by tests (`tests/test_placebo_v1.py`):
* every value, list and list order is byte-identical to `json@v2`;
* the line count is identical;
* the character multiset is identical, so the change is a pure reordering;
* certified on all 200 POC v2 states by the strict decoder (`validate`: 200/200);
* the prompt wrapper is identical across serializers.

**Generation seeds.** The generation seed is a pure function of (run seed, model, state, serializer id, sample).
* `json_keyorder` rows get new seeds.
* `json` rows in any placebo config get exactly the frozen POC v2 seeds.

## 3. Environment constraint, found 2026-12-27

POC v2 ran in the shared environment `~/dev/vidi/multi-modality/.venv`: torch 2.11.0+cu128, transformers 5.17.0,
accelerate 1.15.0, bitsandbytes 0.50.2 (`docs/poc_v2/environment_hf.txt`).

On 2026-12-10 that environment was changed outside this project: torch 2.7.1, transformers 5.0.0, accelerate
1.12.0. The frozen `json@v2` rows can therefore be reused as the placebo partner only if the current environment
reproduces them. Step 1 checks this before any placebo data exist.

Update, same day: the project now has its own venv (`.venv`, Python 3.14.4) built from
`requirements-hf.lock.txt`, which pins the POC v2 package versions (torch 2.11.0+cu128, transformers 5.17.0,
accelerate 1.15.0, bitsandbytes 0.50.2). `launch.sh` uses it by default. Step 1 still runs unchanged: the machine
and driver differ from October, so identical packages do not guarantee identical tokens.

## 4. Procedure (each step needs approval to launch)

1. **Step 1: reproduction check.**
   * Config: `configs/placebo_v1/placebo_v1_repro_qwen14b.json`, which runs `json@v2` on the first 20 POC v2
     states (100 generations, about 10 min). Expected run id `si_placebo_v1_repro_qwen14b-hf-764a0fcaf7`.
   * Run `reports/placebo_v1/repro_check.py`.
   * **PASS** iff all of these hold:
     * every prompt hash and seed equals the frozen row;
     * at least 95% of rows are token-identical;
     * at least 95% have the same exact-action outcome.
2. Then exactly one of:
   * **Step 2a (on PASS):** `configs/placebo_v1/placebo_v1_qwen14b.json`, `json_keyorder@v2` on 200 states (1,000
     generations, about 1.6 h). Paired with the frozen `json@v2` rows (`--json-source frozen`). Expected run id
     `si_placebo_v1_qwen14b-hf-f0ddc92283`.
   * **Step 2b (on FAIL):** `configs/placebo_v1/placebo_v1_fresh_qwen14b.json`, both `json@v2` and
     `json_keyorder@v2` on 200 states (2,000 generations, about 3.2 h). Both pair members come from one environment
     (`--json-source fresh`). Expected run id `si_placebo_v1_fresh_qwen14b-hf-803659c19e`.
3. Run the analysis: `reports/placebo_v1/analysis.py`.

Runtime estimates use the POC v2 rate: 4,000 generations in 6 h 24 min, about 5.8 s per generation.

The study ends after one of the two step-2 branches. The other branch is never run, and step 1 is not repeated to
obtain a PASS.

## 5. Analysis (frozen: `reports/placebo_v1/analysis.py`)

**Estimand.** The excess is cross-serializer minus same-serializer disagreement per state, with parse failure as its
own outcome. This is the POC v2 estimand. The analysis code reproduces POC v2 exactly on the frozen run:
same 0.356, cross 0.417, excess +0.0611 (tested).

* **Primary, NC2-G.**
  * Per state: [mean of the 6 primary-format pair excesses, from frozen POC v2] minus [the placebo-pair excess].
  * Reported as the mean over 200 states, with a state-bootstrap 95% CI (2,000) and a one-sided sign-flip p
    (10,000).
  * **Format-specific** iff p < 0.05 and the CI lower bound is > 0.
* **Co-primary, NC1-G.**
  * The exact-action excess within the placebo pair: state-stratified permutation p (1,000), bootstrap CI (2,000).
  * **Positive** iff p < 0.05 and the CI lower bound is > 0.
* **Secondary.**
  * NC1-G and NC2-G on decision quality (optimal / valid_suboptimal / invalid / parse_failure).
  * NC2-J, the JSON-anchored version: the mean over the 3 pairs `json` vs {NL, KV, predicates}, minus the placebo
    pair.
* **Descriptive.**
  * The placebo excess as a fraction of the 4-format excess.
  * Quality rates by serializer, with CIs.

**Interpretation, fixed now.**

| NC2-G format-specific | NC1-G positive | reading |
|---|---|---|
| yes | no | the gridworld effect is format-specific; the estimator does not respond to the null change |
| yes | yes | formats exceed a positive surface-change floor; report +0.061 relative to that floor |
| no | yes | as in the workflow domain, the headline is not shown to be format-specific |
| no | no | inconclusive; report CIs only |

**What is never done.**
* No model output is repaired, and no fallback action is ever substituted.
* No frozen POC v2 file is modified.
* The placebo serializer is never added to the primary analysis.
