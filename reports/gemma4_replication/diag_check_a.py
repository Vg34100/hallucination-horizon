"""Gemma 4 sampler check A diagnostic (CALIBRATION ONLY; written 2026-10-21 after check A gave 0/8 token-identical).

Question: is the divergence between the provider's custom per-row loop (the paper path) and HF generate() numerical
(tiny next-token distribution differences that flip occasional samples), or structural (a systematically different
distribution, for example from cache handling on Gemma's sliding-window layers or a logits processor)?

Method, on the consumed final_competence_v1 bank (the same prompts and seeds as check A):
  1. HF generate() with the provider's explicit GenerationConfig and output_logits=True gives its token sequence y
     and its raw per-step logits ("gen");
  2. the custom loop's exact forward pattern (prefill with logits_to_keep=1, then one-token steps with the returned
     cache), teacher-forced on y ("loop");
  3. a cache-free reference: one full forward over prompt + y ("full").
Per step, for each pair, it reports:
  * the TV distance between the processed sampling distributions (the provider's own logits processors);
  * max |logit difference|;
  * argmax agreement.
It also reports the logits-processor lists of both paths and the cache classes. Not experiment data.

    PYTHONPATH=src python reports/gemma4_replication/diag_check_a.py --config configs/gemma4/final_competence_gemma4.json \
        --bank data/state_banks/final_competence_v1.jsonl --out <json> [--states 4]
"""

import argparse
import dataclasses
import json
from pathlib import Path
from statistics import mean, median

from state_interface.config import load_config
from state_interface.evaluators.matched_state import generation_seed
from state_interface.models.huggingface import HuggingFaceProvider
from state_interface.prompts import render_observation
from state_interface.renderers import get_renderer
from state_interface.state_bank import load_state_bank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--states", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = load_config(a.config)
    spec = cfg.models[0]
    p = HuggingFaceProvider(dataclasses.replace(spec, hf=dataclasses.replace(spec.hf, sampler="per_row_seeded_batch/v2", batch_size=1)))
    p.preflight()
    p._ensure_loaded()
    torch, tf = p._modules()
    m = p.model
    renderer = get_renderer(cfg.serializers[0])
    recs, _ = load_state_bank(a.bank)
    res = {"model": spec.model, "revision": spec.hf.revision, "model_class": type(m).__name__, "cases": []}
    for rec in recs[: a.states]:
        prompt = render_observation(rec.state, renderer, cfg.prompt_template, rec.state_id).prompt_text
        text, fmt = p.format_prompt(prompt)
        enc = p.tokenizer(text, return_tensors="pt", add_special_tokens=(fmt == "raw"))
        ids = enc["input_ids"].to(m.device)
        am = enc["attention_mask"].to(m.device)
        n_in = ids.shape[-1]
        seed = generation_seed(cfg.seed, spec.model_id, rec.state_id, renderer.serializer_id, 0)
        tf.set_seed(seed)
        with torch.inference_mode():
            g = m.generate(input_ids=ids, attention_mask=am, generation_config=p.generation_config,
                           return_dict_in_generate=True, output_logits=True)
        y = g.sequences[0, n_in:]
        gen_logits = [l[0].float() for l in g.logits]
        gen_cfg, _ = m._prepare_generation_config(p.generation_config)
        procs = m._get_logits_processor(generation_config=gen_cfg, input_ids_seq_length=n_in, encoder_input_ids=ids,
                                        device=ids.device, model_kwargs={"attention_mask": am})
        # custom-loop forward pattern, teacher-forced on y
        loop_logits = []
        with torch.inference_mode():
            out = m(input_ids=ids, attention_mask=am, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
            cache_cls = type(cache).__name__
            loop_logits.append(out.logits[0, -1].float())
            mask = am
            for t in range(len(y) - 1):
                step = y[t : t + 1][None]
                mask = torch.cat([mask, mask.new_ones((1, 1))], dim=1)
                out = m(input_ids=step, attention_mask=mask, past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache = out.past_key_values
                loop_logits.append(out.logits[0, -1].float())
            full = m(input_ids=g.sequences[:, :-1], attention_mask=torch.ones_like(g.sequences[:, :-1]), use_cache=False)
            full_logits = [full.logits[0, n_in - 1 + t].float() for t in range(len(y))]
        seqs = g.sequences
        def dist(lg, t):
            sc = procs(seqs[:, : n_in + t], lg[None].clone())
            return torch.softmax(sc, dim=-1)[0]
        steps = []
        for t in range(len(y)):
            row = {"t": t, "pos": n_in + t}
            for name, A, B in (("gen_vs_loop", gen_logits, loop_logits), ("gen_vs_full", gen_logits, full_logits),
                               ("loop_vs_full", loop_logits, full_logits)):
                pa, pb_ = dist(A[t], t), dist(B[t], t)
                row[name] = {"tv": float(0.5 * (pa - pb_).abs().sum()), "max_abs_logit": float((A[t] - B[t]).abs().max()),
                             "argmax_eq": bool(A[t].argmax() == B[t].argmax())}
            steps.append(row)
        summ = {}
        for name in ("gen_vs_loop", "gen_vs_full", "loop_vs_full"):
            tv = [s[name]["tv"] for s in steps]
            mx = [s[name]["max_abs_logit"] for s in steps]
            summ[name] = {"tv_median": median(tv), "tv_mean": mean(tv), "tv_max": max(tv), "tv_gt_0.05": sum(v > 0.05 for v in tv),
                          "max_abs_logit_median": median(mx), "max_abs_logit_max": max(mx),
                          "argmax_agree": mean(s[name]["argmax_eq"] for s in steps),
                          "first_step_tv": tv[0], "first_step_max_abs_logit": mx[0]}
        res["cases"].append({"state_id": rec.state_id, "seed": seed, "n_in": int(n_in), "n_new": int(len(y)),
                             "loop_cache_class": cache_cls, "processors": [type(x).__name__ for x in procs], "summary": summ})
        print(rec.state_id, n_in, len(y), json.dumps(summ))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
