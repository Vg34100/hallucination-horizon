# POC v2 results: matched-state observation-interface sensitivity

**Run:** `si_poc_v2_qwen14b-hf-db1b8c434b` (frozen code `a92b937`/`5177080`, launched 2026-10-08)
**Model:** Qwen2.5-14B-Instruct @ `cf98f3b3` (bnb 4-bit NF4, bf16 compute), per-row-seeded batched sampling (batch 5),
temperature 0.7, top-p 0.95, ≤1024 new tokens
**Design:** 200 frozen grid states × 4 certified information-equivalent serializers (natural language, JSON,
key-value, predicates; y-up coordinates and the legal-action set exposed identically) × 5 samples = 4,000 generations
**Analysis:** frozen `poc_analysis/v4`; primary estimand and all thresholds fixed before the run.

Labels used throughout: **[PRIMARY]** = pre-specified primary; **[SECONDARY]** = pre-specified secondary;
**[SUPPLEMENTARY]** = specified before results but not the primary estimand; **[EXPLORATORY]** = post hoc.

---

## 1. Data integrity and preservation

| check | result |
|---|---|
| records | 4,000/4,000 `ok`, 0 transport errors, 0 duplicates, complete 200 × 4 × 5 grid |
| seeds | every record equals the frozen formula `sha256(seed\|model\|state\|serializer\|sample)` |
| prompts | every prompt re-rendered from the frozen bank and serializers; hashes and stored text identical |
| ground truth | state hashes, legal/optimal flags and strict parses all recomputed and identical |
| settings | model, revision, template, parser, sampler, batch size and sampling settings identical on all records; one model load (fingerprint `cb0f3a0f…`) |
| identity | run id and identity hash equal the launch manifest; frozen config, bank, gate and environment hashes unchanged |
| runtime | single session, 04:11:57–10:36:11 UTC (**6 h 24 min**), no interruptions, peak GPU allocation 10.62 GB |
| anomalies | (i) session recorded `git dirty: true`, caused only by an untracked `poc_v2_run.log` in the repo root (tracked files identical to `5177080`); (ii) 86/4,000 generations (2.15%) reached the 1,024-token cap (they are data and are reported below) |
| preservation | raw files made read-only; `docs/poc_v2/raw_results.SHA256SUMS`; deterministic tarball `~/poc_v2_archive/…_raw.tar.gz` (sha256 `bac96320…`) verified by re-extraction. **A second off-machine copy is still required** (archive plan step 4). |

The analysis ran in a separate workspace (`results/state_interface/poc_v2_analysis/…`) via read-only symlinks;
the raw run directory was not modified.

---

## 2. Pre-specified results

### 2.1 Primary [PRIMARY]: exact-action disagreement

| | same serializer | cross serializer | **excess** | permutation p |
|---|---|---|---|---|
| exact action | 0.356 [0.329, 0.383] | 0.417 [0.388, 0.447] | **+0.061 [+0.046, +0.077]** | < 0.001 (1/1001) |

95% CIs: state-clustered percentile bootstrap (B = 2000). p: one-sided state-stratified permutation test (1,000
permutations, so the minimum attainable p is ≈ 0.001).

### 2.2 Secondary [SECONDARY]

| metric | estimate |
|---|---|
| decision-quality disagreement: same / cross / **excess** | 0.284 / 0.341 / **+0.058 [+0.043, +0.075]**, p < 0.001 |
| optimal-action retention: same vs cross serializer | 0.831 [0.808, 0.851] vs 0.791 [0.762, 0.816] |
| per-state optimality spread (max − min across serializers) | 0.393 [0.353, 0.432] |
| mean pairwise Jensen–Shannon | 0.206 [0.186, 0.226]; permutation null 0.149; p < 0.001 |
| overall optimal / illegal / parse-failure rate | 0.708 / 0.060 / 0.027 |

Rates by serializer (95% CI):

| serializer | optimal | illegal | parse failure |
|---|---|---|---|
| natural language | **0.834** [0.797, 0.871] | 0.021 [0.010, 0.034] | 0.010 |
| JSON | 0.696 [0.647, 0.743] | 0.021 [0.012, 0.031] | 0.021 |
| key-value | 0.699 [0.653, 0.745] | 0.046 [0.030, 0.064] | 0.041 |
| predicates | **0.602** [0.554, 0.648] | **0.150** [0.120, 0.179] | 0.037 |

Pairwise exact-action disagreement (diagonal = same serializer): natural language is the most self-consistent
(0.234); predicates are the least self-consistent (0.470) and the most distant from every other format (0.449–0.465).
See Table 5 and Figure 3.

### 2.3 Pre-specified subsets

| subset | states | exact excess | quality excess | optimal rate (NL / JSON / KV / Pred) |
|---|---|---|---|---|
| unique-optimal | 149 | +0.069 [+0.050, +0.090] | +0.071 [+0.052, +0.092] | 0.80 / 0.63 / 0.64 / 0.54 |
| tied-optimal | 51 | +0.037 [+0.016, +0.057] | +0.019 [+0.005, +0.036] | 0.92 / 0.89 / 0.87 / 0.78 |
| direct | 130 | +0.064 [+0.044, +0.086] | +0.061 [+0.041, +0.083] | 0.95 / 0.76 / 0.81 / 0.70 |
| detour | 70 | +0.055 [+0.034, +0.080] | +0.053 [+0.031, +0.077] | 0.63 / 0.58 / 0.49 / 0.43 |

Competence check: the model beats every state-blind baseline (optimal rate 0.708 against at most 0.33 for constant
or marginal-matched policies, and 0.530 for uniform-legal), with tracking index T = 0.522 [0.489, 0.556].

---

## 3. Supplementary diagnostics [SUPPLEMENTARY]

* **Well-formed outputs only** (parse failures dropped; 97.3% of outputs): excess **+0.064 [+0.048, +0.080]**,
  essentially the primary value (+0.061). Parse failures do not drive the effect.
* **Parse failures and truncations by serializer:**

  | serializer | parse failures | of which lenient-recoverable | token-limit truncations |
  |---|---|---|---|
  | natural language | 10 | 5 | 5 |
  | JSON | 21 | 6 | 15 |
  | key-value | 41 | 3 | 38 |
  | predicates | 37 | 9 | 28 |

  Most parse failures are truncated reasoning; the lenient-recoverable ones are markdown `**FINAL: X**`.
* **Token counts:** mean input 287–340 tokens; mean output 307 (natural language) vs 368–409 (structured formats).
  The structured formats elicit longer reasoning.
* **State-level distribution:** the per-state excess has median 0.015 (IQR −0.000 to 0.095, range −0.113 to 0.500).
  It is positive in 60.5% of states, zero in 8.5% and negative in 31.0%; the aggregate mean is 0.061 (Figure 4). The
  effect is driven by a sizeable minority of states with large shifts, not a uniform small shift.

---

## 4. Exploratory analyses [EXPLORATORY: post hoc, not pre-specified]

* **Paired serializer differences in optimal rate** (state-clustered paired bootstrap):

  | contrast | difference [95% CI] |
  |---|---|
  | NL − JSON | +0.138 [+0.098, +0.183] |
  | NL − key-value | +0.135 [+0.097, +0.173] |
  | NL − predicates | +0.232 [+0.191, +0.274] |
  | JSON − key-value | −0.003 [−0.042, +0.036] |
  | JSON − predicates | +0.094 |
  | key-value − predicates | +0.097 |

  Predicates' illegal-move rate is about 0.10–0.13 above every other format, even though the legal-action set is
  listed explicitly.
* **The effect survives without natural language.** Among the three structured formats only, the excess is
  **+0.041 [+0.027, +0.056]** (quality +0.043). Leaving out predicates gives +0.059, so no single format carries the
  result. JSON and key-value have equal optimal rates but a two-format excess of 0.032: they make *different* choices
  at the same accuracy.
* **Majority-action flips:** in 77/200 states (38.5%) the majority action differs between at least two formats; in
  61 of those (30.5% of states) the majority actions also differ in optimality. Only 1 state shows a fully
  deterministic flip (5/5 versus 5/5).
* **Mechanism candidate: format-dependent axis confusion.** When the optimal move is vertical (N/S), the share of
  parsed choices on the *horizontal* axis is 0.101 (NL), 0.315 (JSON), 0.339 (KV) and **0.507** (predicates). For
  horizontal optimal moves it is 0.094–0.185 (Figure 5). Unique-optimal S-states are hardest under the structured
  formats (optimal rate 0.73 / 0.42 / 0.50 / 0.34). The raw reasoning shows the pattern directly (example A below).
* **Difficulty:** the excess is *not* concentrated in detours (detour +0.055 vs direct +0.064). The largest
  exploratory contrasts are branching factor 3 vs 2 (+0.091 vs +0.038) and short paths (distance 2–3: +0.089 vs
  4–6: +0.043). Natural language is near ceiling on direct states (0.946); the structured formats are not.

---

## 5. Representative matched-state examples (illustrative only)

Selected by mechanical rules, not by eye; full raw outputs are in `reports/poc_v2/examples_raw.md`.
**Examples illustrate the measured effects; they do not establish significance.**

| rule | state | outcome |
|---|---|---|
| A. largest per-state excess | `gs_ccb108f9c897`, direct, d = 2, legal {S, W}, optimal S | NL `S S S S S`; JSON, KV and predicates all `W W W W W`. Every format reads the coordinates correctly (agent (1, 3), goal (1, 1)), but the structured formats reason "move west twice to get from (1, 3) to (1, 1)", treating the y-change as a westward move. NL reasons "move south (S) to (1, 2)". |
| B. full agreement | `gs_5a7a3fce273d`, direct, d = 2 | all 20 samples choose the optimal W |
| C. tied, different but optimal | `gs_0483685b2844`, detour, optimal {N, E, W} | NL mostly N, predicates mostly E; all 20 choices optimal (exact disagreement without any quality cost) |
| D. predicates illegal choices | `gs_c169e85517fe`, detour, legal {N, S} | predicates choose E (illegal) 5/5 and KV 4/5, despite the explicit legal list; NL and JSON choose legal moves in 4/5 |

---

## 6. Critical interpretation

1. **Is the excess above zero?** Yes, with high confidence: +0.061 [+0.046, +0.077], p < 0.001. It is also positive
   in every pre-specified subset and among the three structured formats alone.
2. **How large is it in practice?**
   * *On the estimand's own scale it is modest:* cross-serializer disagreement is 17% higher than resampling
     disagreement (0.417 vs 0.356). The expected excess equals (1/12)·Σ_{pairs}‖p_a − p_b‖², i.e. a mean squared L2
     distance of ≈ 0.12 between serializer action distributions per state.
   * *In evaluation terms it is large:* identical information, identical model and sampling settings give optimal-move
     rates from **0.60 to 0.83** depending only on the format, and an illegal-move rate 7× higher under predicates
     than under NL or JSON. The majority action changes with format in ~39% of states.
3. **Action identity or decision quality?** Mostly quality. The quality excess (+0.058) almost equals the exact
   excess (+0.061). Only among tied-optimal states does the format mainly reshuffle equally good actions (exact
   +0.037 vs quality +0.019).
4. **Are some formats consistently better?** Natural language is best in every pre-specified subset; predicates
   are worst in every subset. **However, this ranking is confounded:** every calibration step (coordinate convention,
   legal-action exposure, reasoning elicitation, competence gate) was developed and validated *only* on the
   natural-language serializer. NL's lead may partly reflect interface tuning on NL. The existence of the effect does
   not depend on NL (the structured-only excess is +0.041), but the *ranking* claim is not yet defensible.
5. **Concentration:** heavy-tailed across states (median 0.015, mean 0.061), not concentrated in detours or ties.
   Exploratory signals point to vertical moves, higher branching and short paths.
6. **Parsing and output failures:** not responsible. The well-formed-only excess is +0.064; parse failures are 2.7%
   overall. Truncation (2.15%) is format-related (5 NL vs 15–38 structured) and is part of the measured behaviour,
   not an artefact.
7. **Does it support the hypothesis?** For *this model and environment*, yes: information-equivalent serializations
   change the policy beyond sampling noise, and change decision quality, robustly across the pre-specified subsets.
   It does **not** yet show that this is a general property of LLM agents (one model, one quantization, one
   environment, one prompt), nor that NL is intrinsically better. The exploratory mechanism (axis confusion in
   coordinate-list formats) is a reasonable hypothesis, but it suggests part of the effect is *competence-limited
   misreading* of structured coordinates by a 14B model, which a stronger model might not show.

---

## 7. Paper implications

**Defensible now** (scoped to Qwen2.5-14B-Instruct, NF4, small fully observable gridworlds, this prompt):
* With latent state, objective, action semantics and the exposed information (including legal actions) held
  fixed and mechanically certified, changing only the serialization changes the action distribution beyond
  within-serializer resampling variation (excess +0.061 [+0.046, +0.077], p < 0.001).
* The change affects decision quality, not just tie-breaking (quality excess +0.058; optimal rate 0.60–0.83; illegal
  rate 0.02–0.15).
* The effect is not explained by parse failures or by a single format, and it is present in unique-optimal, tied,
  direct and detour states.
* The matched-state protocol (certified equivalence, a resampling null, an estimand with known population form,
  state-clustered inference) works and is practical on one consumer GPU.

**Not yet defensible:**
* Generality across model families or sizes, unquantized models, other environments, or other prompt templates and
  temperatures.
* That natural language (or any format) is intrinsically better (interface tuned on NL).
* That per-step sensitivity changes *episode-level* outcomes or agent rankings (no closed-loop data).
* The axis-confusion mechanism (exploratory).

**Is it enough for a full paper?** Not yet. With one model, this is a strong workshop or short-paper result. A
full paper needs at least one more independent model family (ideally two), and preferably closed-loop evidence that
the effect changes measured agent performance.

**Relation to prior work** (bibliographic details to be verified): prompt-format sensitivity in classification and QA
(e.g. Sclar et al., ICLR 2024; He et al., 2024), table-serialization effects (Sui et al., WSDM 2024), output-format
restrictions (Tam et al., 2024) and multi-prompt evaluation (Mizrahi et al., TACL 2024) establish that *formatting
matters*. This study differs in that it:
1. holds a **latent decision state** fixed and **mechanically certifies** information equivalence, including the
   action-legality set, instead of comparing prompts that may differ in content;
2. measures **action policies of an interactive agent**, not single-answer accuracy;
3. separates **representation-induced** variation from **ordinary sampling variation** with a within- vs
   cross-serializer estimand whose population value is a known distance between action distributions;
4. distinguishes **exact-action** from **decision-quality** changes, so ties are not counted as errors.

---

## 8. Recommended next experiments (not launched)

1. **Second, independent model family on the identical frozen protocol (highest priority).** For example
   `microsoft/phi-4` (14B) or `google/gemma-3-12b-it`, NF4 on the same GPU (download approval needed):
   * first the unchanged `final_competence_gate/v1` on a *fresh* calibration bank (~15 min batched);
   * then the 4,000-generation POC on the same `poc_v2` bank (~6–7 h).

   This tests generality directly, and whether the NL advantage and the axis-confusion pattern replicate in a model
   that played no part in interface tuning.
2. **Closed-loop rollouts on a subset (consequence for evaluation).** For example 50 start states × 4 formats × 2
   episodes, step cap ≈ 2 × optimal distance + 4, measuring success rate and path-length ratio by format (~2–4 h
   sequential). This tests whether per-step sensitivity becomes different benchmark outcomes, which is the claim the
   paper's title implies.

---

## 9. Proposed Results-section outline

1. *Competence and data integrity:* the model beats state-blind baselines; the run is complete, verified and
   archived.
2. *Primary result:* same vs cross disagreement and excess with CI and permutation test (Table 1, Figure 1A).
3. *Decision quality:* quality excess, optimal-action retention, optimal and illegal rates by serializer
   (Tables 2–3, Figure 2).
4. *Where the effect lives:* unique vs tied, direct vs detour (Table 4, Figure 1B); state-level heterogeneity
   (Figure 4).
5. *Robustness:* well-formed-only analysis, parse and truncation diagnostics, leave-one-format-out and
   structured-only excess (Tables 6–7).
6. *Qualitative analysis and a mechanism hypothesis:* matched examples; axis-confusion pattern (exploratory,
   Figure 5).

## 10. Limitations

* One model (Qwen2.5-14B-Instruct), 4-bit NF4 quantization, one sampling configuration (T = 0.7), one prompt
  template, and batch-5 GPU numerics (validated, but distinct from sequential decoding).
* One environment: small (4×4–5×5), fully observable gridworlds with short optimal paths. Single-step decisions
  only; no closed-loop evidence.
* The interface (y-up coordinates, explicit legal actions, reasoning elicitation) was calibrated on the
  natural-language serializer only, which may favour NL.
* Exposing legal actions changes the task relative to raw-observation agents. Equivalence is certified for
  *decoded information*, not for comprehension (by design).
* The bank deliberately oversamples detour (35%) and tied (25%) states. Aggregate estimates are unweighted means
  over this designed bank, not over a natural state distribution.
* Five samples per cell: per-state estimates are noisy; inference is state-clustered.
* The mechanism analysis and paired format contrasts are post hoc.

## 11. Files

* tables: `reports/poc_v2/tables/` (Markdown + CSV; exploratory JSON)
* figures: `reports/poc_v2/figures/` (PNG + SVG)
* examples: `reports/poc_v2/examples_raw.md`
* frozen analysis copy: `reports/poc_v2/analysis_frozen/`
* scripts: `make_tables.py`, `make_figures.py`
* raw data: read-only in `results/state_interface/poc_v2/…`; checksums in `docs/poc_v2/raw_results.SHA256SUMS`;
  archive in `~/poc_v2_archive/`
