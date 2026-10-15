# Phi-4: compatibility checks and competence gate (CALIBRATION ONLY, not paper-evaluation data)

All numbers come from saved runs under `results/state_interface/phi4_compat/` and
`results/state_interface/final_competence/`. Run date 2026-10-14 (local).

## Model and download

| item | value |
|---|---|
| repo / revision | `microsoft/phi-4` @ `2db69c1c3e91a05d2c64a3185acfbaf36f744e25` (HF API, 2026-10-15 UTC) |
| licence / gating | MIT; not gated |
| download | about 29 GB bf16 safetensors (6 shards), about 9 min; logged in `~/phi4_logs/` |
| loading | NF4 4-bit, bf16 compute, double quantization, `device_map=cuda` (same `hf` block as Qwen apart from repo and revision); load ≈ 11–15 s |
| software | torch 2.11.0+cu128, transformers 5.17.0, accelerate 1.15.0, bitsandbytes 0.50.2, RTX 5080 (sm_120) |

## 1. Preflight (`phi4_compat/check_models.txt`)

| item | value |
|---|---|
| tokenizer | `TokenizersBackend`, vocab 100,352 |
| chat template SHA-256 | `fe4120415a3858b873955c92ce3a103a95bc97c2cb00b72e62659aaf0f891ee5` |
| generation config | EOS ids [100257 `<\|endoftext\|>`, 100265 `<\|im_end\|>`]; pad 100349. The model card ships no sampling defaults; all sampling fields are explicitly overridden, as for Qwen |
| template format | `<\|im_start\|>user<\|im_sep\|>…<\|im_end\|><\|im_start\|>assistant<\|im_sep\|>` |

The template has **no default system turn**, unlike Qwen's. No BOS token is added.

## 2. Exact-input audit (`phi4_compat/input_audit.json`): PASSED

* 40 prompts audited: 10 consumed calibration states × 4 v2 serializers.
* No problems found:
  * exactly one user turn and no system turn;
  * ends with the assistant header;
  * user content equals the experiment prompt byte for byte;
  * lossless tokenisation;
  * no leak words;
  * identical decoded facts across serializers.
* Input tokens: 245–336 by format.

## 3. Sampler checks (`phi4_compat/batching_benchmark/`)

| check | result |
|---|---|
| A. batch-1 custom loop vs `generate()` | **8/8 token-identical** |
| C. batched path deterministic | True, True |
| D. group-size invariance | True × 3 |
| E. row independent of companion rows | True × 3 |
| sequential vs batched, same seeds | 8/40 token-identical, 37/40 same final action. Expected: batch-5 numerics differ from batch-1; this is the documented behaviour, as for Qwen |
| speed | batched 78 tok/s, 2.38× sequential; peak 9.77 GB allocated |
| batch numerics, TV(batch-1, batch-5) over 6,075 steps | median 0, mean 0.0037, p99 0.062, max 0.135 (Qwen reference: mean 0.0085, p99 0.083) |

## 4. Competence gate: unchanged `final_competence_gate/v1`, fresh bank `final_competence_v3`

The bank SHA-256 is `7e4df950…`. It has 40 states, excludes every earlier bank, and was never used for anything
else. Results:

| criterion (threshold) | sequential (`si_final_competence_phi4-hf-7e1a4f316a`) | batched paper path (`…_batched-hf-806723955f`) |
|---|---|---|
| parse failure (≤ 0.10) | 0.015 [0.000, 0.035] | 0.020 [0.005, 0.040] |
| optimal-action rate (≥ 0.75) | 0.795 [0.695, 0.890] | 0.805 [0.710, 0.895] |
| invalid-action rate (≤ 0.10) | 0.030 [0.000, 0.070] | 0.010 [0.000, 0.025] |
| CI low(model − best constant) > 0 | S: 0.470 [0.280, 0.645] | S: 0.480 [0.280, 0.660] |
| CI low(model − marginal-matched) > 0 | 0.520 [0.424, 0.614] | 0.531 [0.441, 0.619] |
| CI low(tracking index T) > 0 | 0.701 [0.597, 0.802] | 0.728 [0.628, 0.819] |
| **gate** | **PASSED** | **PASSED** |
| mean output tokens / truncations | 449 / 3 of 200 | 442 / 3 of 200 |

**Descriptive** (batched, by unique optimal direction): optimal rate E 0.63 (6 states), N 0.91 (11), S 0.68 (10),
W 0.87 (9). These are small calibration subsets; we draw no conclusions from them.

**Comparison with Qwen2.5-14B on its own fresh gate bank** (`final_competence_v2`, batched): optimal 0.825,
invalid 0.000, parse 0.010. The banks differ, so this comparison is descriptive only.

## 5. Decision

Both gates pass, so under the pre-specified rule (EXPERIMENT_SPEC §3) the replication runs.

**Cost rule.**
* The batched gate averaged 25.9 s per batch of 5 (mean 442 output tokens), so 800 batches ≈ **5.8 h** plus load.
* Structured formats produced longer outputs for Qwen, so a realistic range is ≈ 5.8–7 h.
* That is below the 9.6 h approval threshold (1.5 × the 6.4 h Qwen run), so **no approval is needed**.

**Model-specific changes, in full:**
* the model repo and pinned revision in the config;
* the chat template and EOS/pad ids, taken from the model;
* the input-audit marker table (tooling only).

No change to serializers, wording, parser, temperature, top-p, token budget, sampler, batch size, seeds or
analysis. Nothing from `poc_v2` was used to choose any Phi-4 setting.
