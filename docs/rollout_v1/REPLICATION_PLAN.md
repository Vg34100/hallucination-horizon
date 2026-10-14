# Independent-model replication of POC v2 (plan only; nothing downloaded or benchmarked)

Written 2026-10-13. Model facts below were checked against the Hugging Face model cards on
that date. No weights were downloaded, and no candidate was benchmarked.

## Requirements

* A family independent of Qwen (different pretraining corpus and post-training). Qwen3 and
  DeepSeek-R1-Distill-Qwen do not count.
* Fits an RTX 5080 (16 GB) under the same NF4/bf16 setting with batch size 5 and up to about
  1,500-token contexts. About 3 GB is used by other processes, and POC v2 peaked near 14.4 GB
  on the whole card.
* Loads with `AutoModelForCausalLM` and has a chat template. The prompt is sent as one user
  turn, with no system prompt.
* Competent enough to pass the **unchanged** `final_competence_gate/v1` on a **fresh**
  calibration bank. Otherwise the sensitivity estimand is uninterpretable.

## Candidates

| model | size / arch | licence / access | fit (NF4) | notes |
|---|---|---|---|---|
| **microsoft/phi-4** | 14B dense decoder-only, 16K context | MIT, not gated | ≈ 9 GB weights, similar to Qwen2.5-14B; KV per token about 0.2 MB (similar) | Reported MMLU 84.8, MATH 80.4, GPQA 56.1 (card). Trained with SFT + iterative DPO for instruction adherence. ChatML-style template with `<|im_sep|>`. Also used by Wong et al. (TMLR 2026) as "Phi4-14B", which gives a bridge to that paper. |
| google/gemma-3-12b-it | 12B, **multimodal** (`Gemma3ForConditionalGeneration`) | Gemma licence, **gated** (accept on HF) | ≈ 8 GB | Card lists 128K context and transformers ≥ 4.50. Pretrained-model MMLU 74.5 and MATH 43.3 suggest weaker multi-step planning. Loading as a text-only causal LM needs checking under transformers 5.17. |
| meta-llama/Llama-3.1-8B-Instruct | 8B dense | Llama licence; **already cached locally** | ≈ 5.5 GB | No download needed, but small. Qwen2.5-7B failed the competence path, so an 8B model is likely to fail the gate too. That would leave nothing to estimate. |
| mistralai/Mistral-Small-24B-Instruct | 24B | Apache-2.0 | ≈ 13–14 GB | Too tight on 16 GB with batch-5 KV caches and other processes. Not recommended. |

## Recommendation

**Primary: `microsoft/phi-4`.**

* An independent family (Microsoft, synthetic-data-heavy training).
* The same size class as Qwen2.5-14B, so the replication changes the family, not the scale.
* Comparable expected speed and memory.
* The strongest reported reasoning numbers among the candidates that fit, so it is the most
  likely to pass the gate.
* MIT licence, not gated.
* A plain causal LM, so no provider changes are needed.

**Backup: `google/gemma-3-12b-it`.**

* Another independent family.
* Higher integration risk: a multimodal class, a gated download, and the system-prompt
  handling in its template (we send no system prompt).
* Likely lower planning competence.

## Protocol (when approved)

1. **Download and pin.** Download `microsoft/phi-4` (about 29 GB bf16 safetensors; disk has
   about 850 GB free) and pin its revision hash in the config.
2. **Preflight (no weights loaded).** Run `check-models`. Record the chat-template SHA, the
   EOS token ids, and the tokenizer class.
3. **Exact-input audit.** Run the `input_audit` analogue. Check the role markers and
   lossless tokenisation, and that the user content equals the experiment prompt.
   `benchmarks/input_audit.py` currently hard-codes Qwen's `<|im_start|>` and `<|im_end|>`
   markers, so it needs a model-specific marker table. This is disclosed as a tooling
   change, not an interface change.
4. **Fresh calibration bank.** Generate `final_competence_v3`, excluding every existing bank
   including `poc_v2` and `rollout_v1`.
5. **Gate, sequential.** Run the unchanged `final_competence_gate/v1` with the frozen interface
   (same serializer, template and parser; T 0.7, top-p 0.95, 1024 tokens).
6. **Gate, batched.** Rerun the gate on the exact batched path with
   `per_row_seeded_batch/v2`, batch 5. First re-measure that a row's next-token distribution
   does not depend on the other rows' contents (`benchmarks/batch_numerics.py`). This was
   measured for Qwen, not assumed for other models.
7. **Gate passes.** Run the POC v2 replication: the same `poc_v2` bank, serializers, sampling,
   seed formula and analysis `poc_analysis/v4`.
   * Config: a copy of `poc_v2_qwen14b.json` with only the `models` entry changed.
   * Cost: 4,000 generations, about 6–7 h if output lengths are similar to Qwen's (unknown
     until the gate).
8. **Gate fails.** Report the failure and do not run the replication. Do not re-tune the
   interface on the new model: that would break the frozen-interface logic.

## Model-specific changes that would be disclosed

* **Chat template and special tokens.** Phi-4 uses its own template; no system prompt is added.
* **EOS and pad token ids.** These come from the model's generation config. The sampling
  fields stay overridden exactly as for Qwen.
* **Pinned revision.** A different revision hash.
* **Input-audit marker table.** Tooling only.
* **No other changes.** No change to wording, serializers, parser, temperature or token
  budget. If Phi-4 needs any of these to function, that is a finding about the interface,
  and it would be reported rather than tuned away.
