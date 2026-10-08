"""Teacher-forced numerical comparison: batch-1 vs batch-N incremental decoding.

For fixed token sequences (sampled earlier), compute the processed next-token
distribution at every step, (a) decoding each sequence alone, and (b) decoding
N sequences together exactly as the batched sampler does (shared batch-1
prefill, repeated cache, one token per row per step). Report the total-
variation distance between the two distributions at each step. This measures
whether batching changes the sampled distribution, not just the RNG path.
Not experiment data.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import statistics
from pathlib import Path

from state_interface.config import load_config
from state_interface.evaluators.matched_state import generation_seed
from state_interface.models.huggingface import HuggingFaceProvider
from state_interface.prompts import render_observation
from state_interface.renderers import get_renderer
from state_interface.state_bank import load_state_bank


def processed_probs(p: HuggingFaceProvider, prompt: str, seqs: list[list[int]], steps: int):
    """Probability rows [row][step] -> tensor(V) after the generate() logits processors."""
    torch, _ = p._modules()
    text, fmt = p.format_prompt(prompt)
    enc = p.tokenizer(text, return_tensors="pt", add_special_tokens=(fmt == "raw"))
    ids = enc["input_ids"].to(p.model.device)
    mask = enc["attention_mask"].to(p.model.device)
    gen_cfg, _ = p.model._prepare_generation_config(p.generation_config)
    procs = p.model._get_logits_processor(generation_config=gen_cfg, input_ids_seq_length=ids.shape[-1],
                                          encoder_input_ids=ids, device=ids.device, model_kwargs={"attention_mask": mask})
    b = len(seqs)
    out_probs = [[] for _ in range(b)]
    with torch.inference_mode():
        out = p.model(input_ids=ids, attention_mask=mask, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        logits = out.logits[:, -1].to(copy=True, dtype=torch.float32)
        if b > 1:
            cache.batch_repeat_interleave(b)
            logits = logits.repeat(b, 1)
        full = ids.repeat(b, 1)
        m = mask.repeat(b, 1)
        for t in range(steps):
            probs = torch.nn.functional.softmax(procs(full, logits), dim=-1)
            for r in range(b):
                out_probs[r].append(probs[r].detach().cpu())
            step = torch.tensor([[s[t]] for s in seqs], device=ids.device)
            full = torch.cat([full, step], 1)
            m = torch.cat([m, m.new_ones((b, 1))], 1)
            out = p.model(input_ids=step, attention_mask=m, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
            logits = out.logits[:, -1].to(copy=True, dtype=torch.float32)
    return out_probs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--n-states", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    spec = cfg.models[0]
    spec_b = dataclasses.replace(spec, hf=dataclasses.replace(spec.hf, sampler="per_row_seeded_batch/v2",
                                                              batch_size=args.batch_size))
    p = HuggingFaceProvider(spec_b)
    p.preflight()
    p._ensure_loaded()
    renderer = get_renderer(cfg.serializers[0])
    recs, _ = load_state_bank(args.bank)
    tv_all, chosen_diff, per_state = [], [], []
    for rec in recs[: args.n_states]:
        prompt = render_observation(rec.state, renderer, cfg.prompt_template, rec.state_id).prompt_text
        seeds = [generation_seed(cfg.seed, spec.model_id, rec.state_id, renderer.serializer_id, k)
                 for k in range(args.batch_size)]
        seqs = [r.metadata["new_token_ids"] for r in p.generate_batch(prompt, seeds)]
        steps = min(len(s) for s in seqs) - 1
        batched = processed_probs(p, prompt, seqs, steps)
        single = [processed_probs(p, prompt, [s], steps)[0] for s in seqs]
        tvs = []
        for r in range(len(seqs)):
            for t in range(steps):
                a, b = single[r][t], batched[r][t]
                tv = float(0.5 * (a - b).abs().sum())
                tvs.append(tv)
                chosen_diff.append(abs(float(a[seqs[r][t]] - b[seqs[r][t]])))
        tv_all += tvs
        per_state.append({"state_id": rec.state_id, "steps_compared": steps, "rows": len(seqs),
                          "tv_median": statistics.median(tvs), "tv_max": max(tvs)})
    srt = sorted(tv_all)
    res = {
        "comparisons": len(tv_all),
        "total_variation": {"median": statistics.median(tv_all), "mean": statistics.mean(tv_all),
                            "p99": srt[int(0.99 * (len(srt) - 1))], "max": srt[-1],
                            "frac_gt_1e-3": sum(v > 1e-3 for v in tv_all) / len(tv_all),
                            "frac_gt_1e-2": sum(v > 1e-2 for v in tv_all) / len(tv_all),
                            "frac_gt_5e-2": sum(v > 5e-2 for v in tv_all) / len(tv_all)},
        "abs_prob_diff_of_sampled_token": {"median": statistics.median(chosen_diff), "max": max(chosen_diff)},
        "per_state": per_state,
    }
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "batch_numerics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
