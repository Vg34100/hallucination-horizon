"""GPU benchmark: sequential generate() vs the per-row seeded batch sampler.

Loads the model ONCE and shares it between the two paths. Uses the real
per-cell seed function and the frozen candidate interface. Not experiment data.

    PYTHONPATH=src python -m state_interface.benchmarks.batching \\
        --config configs/final_competence/final_competence_q14.json \\
        --bank data/state_banks/final_competence_v1.jsonl --out results/state_interface/perf_smoke/batching_benchmark
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import statistics
import time
from pathlib import Path

from state_interface.config import load_config
from state_interface.evaluators.matched_state import generation_seed
from state_interface.models.huggingface import HuggingFaceProvider
from state_interface.parsing import parse_action_final_line
from state_interface.prompts import render_observation
from state_interface.renderers import get_renderer
from state_interface.state_bank import load_state_bank


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--n-states", type=int, default=8)
    ap.add_argument("--exact-states", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cfg = load_config(args.config)
    spec = cfg.models[0]
    k_samples = cfg.samples_per_cell
    spec_b = dataclasses.replace(spec, hf=dataclasses.replace(spec.hf, sampler="per_row_seeded_batch/v2",
                                                              batch_size=args.batch_size))
    pb = HuggingFaceProvider(spec_b)
    p1 = None  # batch-size-1 instance of the custom loop for the exactness check
    pb.preflight()
    t_load = time.perf_counter()
    pb._ensure_loaded()
    load_s = time.perf_counter() - t_load
    ps = HuggingFaceProvider(spec)
    ps.preflight()
    for attr in ("model", "tokenizer", "use_chat_template", "generation_config", "generation_kwargs", "load_fingerprint"):
        setattr(ps, attr, getattr(pb, attr))
    torch, _ = pb._modules()

    renderer = get_renderer(cfg.serializers[0])
    recs, _ = load_state_bank(args.bank)
    recs = recs[: args.n_states]
    prompts = {r.state_id: render_observation(r.state, renderer, cfg.prompt_template, r.state_id).prompt_text for r in recs}

    def seeds(rec):
        return [generation_seed(cfg.seed, spec.model_id, rec.state_id, renderer.serializer_id, k) for k in range(k_samples)]

    res: dict = {"model": spec.model, "revision": spec.hf.revision, "batch_size": args.batch_size, "samples_per_cell": k_samples,
                 "n_states": len(recs), "load_seconds": round(load_s, 1), "bank": args.bank, "serializer": renderer.qualified_id}

    # A. exactness of the custom loop at batch size 1 (same code path, batch_size=1)
    p1 = HuggingFaceProvider(dataclasses.replace(spec, hf=dataclasses.replace(spec.hf, sampler="per_row_seeded_batch/v2",
                                                                               batch_size=1)))
    p1.preflight()
    for attr in ("model", "tokenizer", "use_chat_template", "generation_config", "generation_kwargs", "load_fingerprint"):
        setattr(p1, attr, getattr(pb, attr))
    exact = []
    for rec in recs[: args.exact_states]:
        for s in seeds(rec)[:2]:
            a = ps.generate(prompts[rec.state_id], s).metadata["new_token_ids"]
            b = p1.generate_batch(prompts[rec.state_id], [s])[0].metadata["new_token_ids"]
            exact.append({"state_id": rec.state_id, "seed": s, "identical": a == b, "len_seq": len(a), "len_b1": len(b),
                          "first_divergence": next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)})
    res["A_batch1_vs_generate"] = {"n": len(exact), "identical": sum(e["identical"] for e in exact), "cases": exact}

    # B. sequential vs batched, same seeds
    def run(path: str):
        torch.cuda.reset_peak_memory_stats()
        rows, times = [], []
        for rec in recs:
            sd = seeds(rec)
            t0 = time.perf_counter()
            if path == "sequential":
                outs = [ps.generate(prompts[rec.state_id], s) for s in sd]
            else:
                outs = pb.generate_batch(prompts[rec.state_id], sd)
            times.append(time.perf_counter() - t0)
            for s, o in zip(sd, outs):
                p = parse_action_final_line(o.raw_output)
                rows.append({"state_id": rec.state_id, "seed": s, "ids": o.metadata["new_token_ids"],
                             "action": p.action, "optimal": p.ok and p.action in rec.ground_truth.optimal_actions})
        ntok = sum(len(r["ids"]) for r in rows)
        return rows, {"wall_s": round(sum(times), 1), "per_group_s_mean": round(statistics.mean(times), 2),
                      "generations": len(rows), "new_tokens_total": ntok,
                      "new_tokens_mean": round(ntok / len(rows), 1),
                      "throughput_tokens_per_s": round(ntok / sum(times), 1),
                      "generations_per_min": round(len(rows) / sum(times) * 60, 2),
                      "peak_cuda_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                      "optimal_rate_descriptive": round(sum(r["optimal"] for r in rows) / len(rows), 3)}

    seq_rows, seq_stats = run("sequential")
    bat_rows, bat_stats = run("batched")
    same_ids = sum(a["ids"] == b["ids"] for a, b in zip(seq_rows, bat_rows))
    same_act = sum(a["action"] == b["action"] for a, b in zip(seq_rows, bat_rows))
    div = [next((i for i, (x, y) in enumerate(zip(a["ids"], b["ids"])) if x != y), None)
           for a, b in zip(seq_rows, bat_rows) if a["ids"] != b["ids"]]
    res["B_sequential"] = seq_stats
    res["B_batched"] = bat_stats
    res["B_agreement"] = {"pairs": len(seq_rows), "identical_token_ids": same_ids, "identical_final_action": same_act,
                          "first_divergence_positions": div}
    res["speedup_wall"] = round(seq_stats["wall_s"] / bat_stats["wall_s"], 2)

    # C. determinism of the batched path
    det = []
    for rec in recs[:2]:
        again = pb.generate_batch(prompts[rec.state_id], seeds(rec))
        first = [r["ids"] for r in bat_rows if r["state_id"] == rec.state_id]
        det.append([o.metadata["new_token_ids"] for o in again] == first)
    res["C_batched_deterministic"] = det

    # D. group-size invariance: the first 3 seeds alone (padded to the fixed batch size) vs inside the full group
    inv = []
    for rec in recs[:3]:
        sd = seeds(rec)
        full = [o.metadata["new_token_ids"] for o in pb.generate_batch(prompts[rec.state_id], sd)]
        part = [o.metadata["new_token_ids"] for o in pb.generate_batch(prompts[rec.state_id], sd[:3])]
        inv.append(part == full[:3])
    res["D_partial_group_invariant"] = inv

    # E. row independence: seed[0] with different companion seeds
    ind = []
    for rec in recs[:3]:
        sd = seeds(rec)
        a = pb.generate_batch(prompts[rec.state_id], sd)[0].metadata["new_token_ids"]
        b = pb.generate_batch(prompts[rec.state_id], [sd[0]] + [s + 99991 for s in sd[1:]])[0].metadata["new_token_ids"]
        ind.append(a == b)
    res["E_row_independent_of_companions"] = ind

    per_gen_seq = seq_stats["wall_s"] / seq_stats["generations"]
    per_gen_bat = bat_stats["wall_s"] / bat_stats["generations"]
    res["extrapolation_hours"] = {
        n: {"sequential": round((n * per_gen_seq + load_s) / 3600, 2), "batched": round((n * per_gen_bat + load_s) / 3600, 2)}
        for n in (200, 4000)}
    (out / "batching_benchmark.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k not in ("A_batch1_vs_generate",)} |
                     {"A_summary": f"{res['A_batch1_vs_generate']['identical']}/{res['A_batch1_vs_generate']['n']} identical"},
                     indent=2))


if __name__ == "__main__":
    main()
