# Gemma 4 12B-it: compatibility checks and competence gate. RESULTS (calibration only; not paper evidence)

**Gate verdict (`final_competence_gate/v1`, unchanged): PASSED on both the sequential and the batched path (6/6
criteria each).**

**Replication status: NOT launched.**
* The projected cost is **9.8 GPU-h**, above the 8-h limit, so it needs the user's approval (spec §4).
* Sampler check A failed literally (0/8 token-identical). The diagnostic below locates the cause in the
  random-number stream, not in the model distribution. The user decides whether that is accepted.

## 1. Provenance

| item | value |
|---|---|
| model | `google/gemma-4-12B-it` @ `707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7`, loaded from the bit-exact re-shard `~/models/gemma-4-12B-it-707f0a3b-resharded` (§8 amendment) |
| weights | `reports/gemma4_replication/verify_reshard.py` (2026-10-21, before the gate) → `compat/reshard_verification_20261021.json`: **PASS**. All 677 tensors' SHA-256 equal the provenance record; dtype and shape equal the pinned source header; index complete; the non-weight symlinks resolve into the pinned snapshot |
| tokenizer and template | `GemmaTokenizer`, chat-template SHA-256 `ae53464b…` (identical to the §3 preflight); check-models `[ OK ]` for both gate configs |
| path | NF4 / bf16, T 0.7, top-p 0.95, top-k off, min-p 0, 1,024 tokens. Vendor defaults (T 1.0, top-k 64, `suppress_tokens`) **not applied**: the provider's explicit GenerationConfig replaces the model's |
| bank | `final_competence_v4` (40 fresh states, sha `f137a717…` = manifest) |
| launch | `reports/gemma4_replication/launch_gate.sh` (standalone tmux job; preflight ok), commit `49cbcbd`, 2026-10-21 13:06–16:21 PDT. Log: `compat/gemma4_gate_20261021_130551.log`; per-step logs `compat/attempt2_*` |
| runs | sequential `results/state_interface/final_competence/si_final_competence_gemma4-hf-9898537708`; batched `…/si_final_competence_gemma4_batched-hf-5851c7d52a` (200/200 `ok` each). The two empty attempt-1 directories (`…-f902f7d63c`, `…-0d6cf64f7e`; 0 generations, load failure) are kept as they were |

## 2. Sampler checks (`benchmarks/batching.py`, consumed `final_competence_v1` bank)

| check | result | required |
|---|---|---|
| A. batch-1 custom loop vs HF `generate()`, same seed | **0/8 token-identical**; first divergence at tokens 31, 187, 26, 250, 238, 20, 22, 236 | ≥ 7/8, as in Phi-4 (spec §3 says the procedure mirrors Phi-4) |
| C. batched path deterministic | ✔ (2/2) | yes |
| D. invariant to partial-group size | ✔ (3/3) | yes |
| E. row independent of companion rows | ✔ (3/3) | yes |
| sequential vs batched custom loop, same seeds | 40/40 token-identical, 40/40 same final action | reported |
| batch numerics, TV(batch-1, batch-5) over 8,155 steps | median 0, mean 0.0033, p99 0.054, max 0.19 (Phi-4: mean 0.0037; Qwen: 0.0085) | reported only |

### Check A diagnostic (`reports/gemma4_replication/diag_check_a.py`, written after A failed; output `compat/diag_check_a.json`)

**Method.**
* For 4 check-A cases, HF `generate()` was run with the provider's config and its per-step logits recorded.
* The frozen loop's exact forward pattern was then teacher-forced on `generate()`'s token sequence. This is the
  prefill with `logits_to_keep=1`, then one-token cached steps.
* A cache-free full forward was the reference.

**Result.**
* The **`generate()` and frozen-loop logits are bit-identical at every step**: 1,960 steps; TV 0; max |Δlogit| 0;
  argmax agreement 1.0.
* Both paths therefore define *exactly* the same next-token distribution, so the token divergence must come from
  the random draw:
  * `generate()` samples with the global CUDA RNG after `set_seed`;
  * the loop samples with a per-row `torch.Generator`.
* For Qwen and Phi-4 these two streams happened to coincide (8/8). For Gemma they do not. This is consistent with
  a different number or order of RNG calls inside `generate()` for this architecture; the exact internal cause was
  not traced.
* The cache-free reference differs from **both** cached paths equally (mean TV 0.004), as expected for bf16/NF4
  cached vs uncached numerics. That difference is common to every model and run.

**Reading.**
* The frozen loop samples from the model's distribution exactly as `generate()` does; only the pseudo-random
  stream differs.
* The literal A criterion (≥ 7/8 token-identical) is **not met**, and the spec gives no exception for an RNG-stream
  cause.
* Accepting the diagnostic as the documented cause is a protocol judgement **for the user**. It is not made here.

## 3. Competence gate (unchanged `final_competence_gate/v1`)

| criterion | sequential | batched | threshold |
|---|---|---|---|
| parse failure | 0.025 [0.000, 0.065] | 0.010 [0.000, 0.025] | ≤ 0.10 |
| optimal-action rate | 0.975 [0.935, 1.000] | 0.985 [0.970, 1.000] | ≥ 0.75 |
| invalid-action rate | 0.000 | 0.000 | ≤ 0.10 |
| model − best constant (CI lower bound) | 0.650 [0.505, 0.800] | 0.660 [0.520, 0.810] | > 0 |
| model − marginal-matched (CI lower bound) | 0.701 [0.657, 0.737] | 0.707 [0.679, 0.733] | > 0 |
| tracking index T (CI lower bound) | 0.883 [0.796, 0.962] | 0.896 [0.814, 0.969] | > 0 |
| **verdict** | **PASS** | **PASS** | all six |

* Gemma is the most competent of the three models on this interface.
  * Gate optimal rates (sequential / batched): Qwen2.5-14B 0.805 / 0.825; Phi-4 0.795 / 0.805; Gemma
    0.975 / 0.985.
  * Each gate used its own fresh bank, so this is descriptive.
* Ceiling effects on the NL condition are therefore likely in the replication. This is recorded now, before any
  replication data.

## 4. Cost (spec §4 rule)

* Batched gate: mean batch latency 43.8 s (40 batches; median 42.4 s). Gemma writes longer outputs than Qwen
  (mean 523 tokens in the benchmark).
* Projected replication = 43.8 s × 800 batches + 5 min = **9.8 h**.
* The structured POC v2 prompts may be longer than the gate's NL prompt, so this is if anything a lower bound.
* Above 8.0 h → **approval required before launch.** The run is resumable, so it could also be split over two
  approved sessions.

## 5. Decision

* Gate passed.
* Replication prepared but **not launched**: config `configs/gemma4/poc_v2_gemma4.json`, expected id
  `si_poc_v2_gemma4-hf-978c2f2f68`.
* It needs the user's approval on:
  * the 9.8-h cost;
  * the check-A diagnosis.
* Fallback not invoked: neither condition is a compatibility failure under §1.
