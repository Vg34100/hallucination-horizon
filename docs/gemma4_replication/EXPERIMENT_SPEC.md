# Third model family: Gemma 4 12B-it replication of POC v2 (pre-registration)

**Status: written 2026-10-16 before any Gemma 4 output**, whether calibration, smoke or evaluation.
* Model selection (§1) was made on documented methodological and resource criteria, before any model was run.
* The gate (§3), decision rules (§4) and analyses (§5, §6) are fixed now.
* The procedure mirrors the Phi-4 replication (`docs/phi4_replication/EXPERIMENT_SPEC.md`) exactly; only the
  model changes.

## 1. Model selection (recorded before evaluating any candidate)

### Criteria, in order

None of them concerns the expected size of the representation effect.

1. **Independent family.** Pretraining lineage, tokenizer and post-training must be distinct from Qwen
   (Alibaba) and Phi (Microsoft). Distillations or fine-tunes of either are excluded.
2. **Open weights, licence and access.** The licence must permit research use, and the weights must be
   downloadable now without a manual approval step.
3. **Scale comparable to 14B** (about 10–15B dense), so any difference is not trivially explained by size.
4. **Fits the frozen inference path** on one 16 GB RTX 5080: NF4 4-bit, bf16 compute, batch 5, 1,024 new tokens.
5. **Chat-template compatibility with the frozen protocol.** The vendor template must render a single user turn
   with:
   * no injected, date-dependent or tool-use system prompt;
   * no forced reasoning or thinking mode;
   * the model's own end-of-turn token handled.
6. **Supported natively by the installed transformers 5.17**, without `trust_remote_code`.
7. **Instruction-tuned, non-reasoning variant**, so outputs are comparable to the other two models'
   brief-reasoning traces.

### Candidates examined (HF API metadata and vendor templates read on 2026-10-16; no model run)

| candidate | family | size | licence / access | template | verdict |
|---|---|---|---|---|---|
| `google/gemma-4-12B-it` @ `707f0a3b…` (May 2026) | Google Gemma 4 | 12B dense (48 layers, d 3840) | Apache-2.0; not gated | single user turn; no system turn; thinking **off** by default (empty thought channel in the generation prompt); `gemma4_unified` supported natively | **PRIMARY** |
| `mistralai/Mistral-Nemo-Instruct-2407` @ `04d8a905…` | Mistral / NVIDIA | 12B | Apache-2.0; not gated | plain `[INST]` template, no default system prompt; `MistralForCausalLM` | **FALLBACK**, for compatibility failure only |
| `mistralai/Ministral-3-14B-Instruct-2512` | Mistral | 14B | Apache-2.0 | **injects a long default system prompt** ("Le Chat", tool-use and web instructions) containing `{today}`/`{yesterday}`, so the model input changes with the run date. No causal-LM auto class (`mistral3`) | excluded (criteria 5, 6) |
| `google/gemma-3-12b-it` | Google Gemma 3 | 12B | Gemma licence; **gated**, and the user's token has no access (HTTP 403) | — | excluded (criterion 2) |
| `allenai/OLMo-2-1124-13B-Instruct`, `ibm-granite/granite-3.3-8b-instruct`, `tiiuae/Falcon3-10B-Instruct`, `meta-llama/Llama-3.1-8B-Instruct` | various | 8–13B | open | — | not chosen: smaller or older, or weaker expected competence (criterion 3 and the competence gate); kept as later options |

**Notes.**
* Gemma 4 12B is the most recent model at a comparable scale with a clean single-turn template. Google's
  pretraining lineage is independent of Qwen and Phi.
* The vendor's generation defaults (T 1.0, top-k 64) are **not applied**. The frozen protocol uses T 0.7, top-p
  0.95, no top-k and min-p 0 for every model; the provider records the defaults it did not apply.

**Fallback rule.**
* The fallback is used **only** if the primary cannot run the frozen protocol: load failure, out-of-memory at
  batch 5, a broken template, or failed sampler checks C/D/E.
* A **competence-gate failure is a result, not a reason to switch models.** It is reported, and no other model
  is substituted silently.

## 2. Question

Does the POC v2 matched-state excess appear in a third, independent model family? And how do the three models
differ in matched-state sensitivity, same-format stochasticity and competence?

## 3. Compatibility checks and competence gate (CALIBRATION ONLY; same steps as Phi-4)

1. **Preflight** (`check-models`): **done.**
   * Template SHA-256 `ae53464b…`; EOS `<eos>`.
   * The generation config's EOS list includes `<turn|>` (106).
   * Output: `results/state_interface/gemma4_compat/check_models.txt`.
2. **Exact-input audit** (`input_audit --chat-format gemma4`): **done, PASS** on 40 prompts.
   * One user turn and no system turn; the assistant header is `<|turn>model\n<|channel>thought\n<channel|>`.
   * The user content is the exact prompt; tokenisation is lossless; no leaks; identical decoded facts.
   * Output: `results/state_interface/gemma4_compat/input_audit.json`.
3. **Sampler checks** (`benchmarks/batching.py`, consumed `final_competence_v1` bank):
   * (A) batch-1 loop token-identical to `generate()`, in at least 7 of 8 cases;
   * (C) deterministic;
   * (D) group-size invariant;
   * (E) row-independent.

   C, D and E are required. `batch_numerics.py` TV is reported only.
4. **Fresh gate bank** `final_competence_v4`: 40 states, seed 20261024, the same generator settings as v2/v3. It
   excludes every earlier bank and is never used for anything else.
5. **Gate** = the unchanged `final_competence_gate/v1`, on both the sequential and the batched paper path
   (`configs/gemma4/final_competence_gemma4{,_batched}.json`).
   * Thresholds: parse failure ≤ 0.10; optimal ≥ 0.75; invalid ≤ 0.10; CI lower bounds of model − best constant,
     model − marginal-matched and tracking index all > 0.
   * **Pass = both paths pass all six.**

**Also reported (not gated):** stop reasons (expect `eos` from `<turn|>`), truncation, mean output tokens and
peak memory.

## 4. Decision rules (fixed now)

* **Gate fails:**
  * Do not run the replication.
  * Report the failing criteria and diagnose the failure on calibration outputs only.
  * Do not change the interface, prompt, parser, temperature or budget.
  * Do not substitute another model in this session.
* **Gate passes:**
  * Run `configs/gemma4/poc_v2_gemma4.json`: the 200 `poc_v2` states × 4 v2 serializers × 5 samples = 4,000
    generations, in a detached tmux session.
  * The run is resumable, with a persistent log and no interim look at outcomes.
  * Expected run id: `si_poc_v2_gemma4-hf-978c2f2f68` (after the §8 amendment; it was `…-a2f0ade664` with the hub path).
* **Cost rule (user approval):** projected time = mean batched-gate batch latency × 800 + load. If it is above
  **8.0 h**, ask before launching.
* Nothing from `poc_v2` is used to choose any Gemma setting.

## 5. Single-model analysis (pre-specified; identical to Phi-4)

`poc_analysis/v4`, unchanged.

| label | quantity |
|---|---|
| PRIMARY | exact-action excess (cross − same); state-clustered bootstrap CI (B = 2000); one-sided state-stratified permutation test (1000) |
| SECONDARY | decision-quality excess; optimal retention; JS against its permutation null; optimal / illegal / parse-failure rates by serializer; unique / tied / direct / detour subsets |
| SUPPLEMENTARY | parse failures and truncations by serializer; tokens; well-formed-only excess |

**Replication criterion:** one-sided p < 0.05 **and** CI lower bound > 0. Otherwise "not replicated at this sample
size". The narrowness of the CI is reported.

## 6. Three-model analysis (pre-specified now; `reports/gemma4_replication/three_model.py`)

All comparisons are paired by state (the same 200 `poc_v2` states). CIs come from a state bootstrap with
B = 2000, resampling states jointly for all models.

| id | quantity | status |
|---|---|---|
| T1 | excess for each model, and the three pairwise excess differences (Gemma − Qwen, Gemma − Phi-4, Phi-4 − Qwen). Two-sided bootstrap p-values, **Holm-corrected over the 3 pairs**. **This is the model × format interaction on the action distribution** | confirmatory for the pairs involving Gemma; Phi-4 − Qwen was already confirmatory |
| T2 | same-format (resampling) disagreement for each model, and pairwise differences: baseline stochasticity | secondary |
| T3 | optimal, illegal and parse-failure rates per model × format; the **format-gap interaction**: Δ_m = mean over the structured formats of optimal − NL optimal, with pairwise Δ differences | secondary |
| T4 | decision-quality excess and well-formed-only excess per model: do the effects survive legality and parse quality? | secondary |
| T5 | difficulty: excess and optimal rate per model on direct vs detour and unique vs tied states; the excess difference detour − direct per model | descriptive |
| T6 | competence vs sensitivity: per model (state-level), the Spearman correlation between a state's mean optimal rate and its excess contribution. **Across models (3 points) nothing is inferred**: the three (competence, excess) pairs are shown only | exploratory |
| T8 | **evaluation consequence** (added 2026-10-16, before any Gemma evaluation output): for each model pair and format, the optimal-rate difference with a state-bootstrap CI. A *ranking reversal* is declared if two formats give differences of opposite sign whose 95% CIs both exclude 0, i.e. single-format evaluation would rank the models differently depending on the format | secondary |
| T7 | H-axis (structured − NL wrong-axis share on vertical-optimal unique states), with the horizontal control, for Gemma: the same test as for Phi-4 | secondary |

**Interpretation limits (fixed now).**
* Three model families cannot establish a relationship between model strength and sensitivity.
* Any competence-adjusted comparison is exploratory.
* Format rankings carry the NL-calibration confound: the interface was calibrated on Qwen NL.

## 7. Integrity

* Identity-addressed run id, recorded before launch.
* Read-only raw directory after completion; SHA-256 manifest; tarball archive.
* Analysis is written outside the raw directory.
* GPU jobs run strictly sequentially, and a duplicate launch is refused by the run-id lock and the resume logic.

## 8. Compatibility amendment (2026-10-16, after a load failure and before any Gemma output)

**What failed.** The first gate chain (12:06 PDT) failed while **loading**, before any generation:
> `unable to mmap 23919549408 bytes from file …/model.safetensors: Cannot allocate memory`

* The pinned revision ships a single 23.9 GB weights file.
* Under WSL (15 GB RAM, 4 GB swap, `vm.overcommit_memory = 0`) torch cannot map it.
* Phi-4's 5 GB shards had loaded fine.
* No Gemma output of any kind exists (`results/state_interface/gemma4_compat/*.log`).

**Fix: a storage-format change only.**
* `reports/gemma4_replication/reshard.py` copies every tensor's raw bytes, with streamed plain reads and no
  mmap, into shards of ≤ 4.5 GB with standard safetensors headers and an index file.
* Tensor names, dtypes, shapes and bytes are unchanged. Every tensor's SHA-256 is compared between source and
  destination, and a mismatch aborts.
* The non-weight files (config, tokenizer, chat template, generation config) are symlinked from the pinned
  snapshot.
* The configs now load from `/home/pablo/models/gemma-4-12B-it-707f0a3b-resharded`. They keep `revision`
  `707f0a3b…` and a `_provenance` note. Nothing else changes.

**Fallback not invoked.** The fallback rule (§1) covers a model that cannot run the frozen protocol. Gemma 4's
weights, template, decoding and protocol are all unchanged; only the host's ability to map one large file was at
issue.

**Re-checked after re-sharding, before the gate:** preflight and the input audit (template SHA-256 and tokenizer
must be identical to §3 steps 1–2).
