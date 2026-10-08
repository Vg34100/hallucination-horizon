"""Frozen POC v2 design: config, immutable bank, and seed audit."""

import hashlib
import json
from pathlib import Path

from state_interface.config import load_config
from state_interface.evaluators.matched_state import generation_seed, select_states
from state_interface.state_bank import load_state_bank

CFG = "configs/poc_v2/poc_v2_qwen14b.json"


def test_poc_v2_config_is_the_frozen_design():
    cfg = load_config(CFG)
    assert cfg.serializers == ("natural_language@v2", "json@v2", "key_value@v2", "predicates@v2")
    assert cfg.prompt_template == "brief_reasoning_final/v1" and cfg.parser == "final_line/v1"
    assert cfg.samples_per_cell == 5 and cfg.state_bank.n_states == 200
    (m,) = cfg.models
    assert m.model == "Qwen/Qwen2.5-14B-Instruct" and m.hf.revision == "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8"
    assert (m.hf.quantization, m.hf.bnb_4bit_quant_type, m.hf.dtype, m.hf.bnb_4bit_compute_dtype) == \
        ("bnb_4bit", "nf4", "bfloat16", "bfloat16")
    assert (m.hf.sampler, m.hf.batch_size) == ("per_row_seeded_batch/v2", 5)
    g = m.generation
    assert (g.temperature, g.top_p, g.max_tokens, g.top_k) == (0.7, 0.95, 1024, None)
    # identical to the gated batched path except for the model id fields that are the same anyway
    gated = json.load(open("configs/final_competence/final_competence_q14_batched.json"))["models"][0]
    assert m.to_dict() == {**gated, "options": {}, "think": None, "fake": {}, "generation": g.to_dict()} | {"hf": m.hf.to_dict()}
    assert gated["hf"] == {k: v for k, v in m.hf.to_dict().items() if k in gated["hf"]}


def test_poc_v2_bank_is_immutable_and_matches_provenance():
    path = Path("data/state_banks/poc_v2.jsonl")
    prov = json.load(open("data/state_banks/poc_v2.provenance.json"))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == prov["jsonl_sha256"]
    assert prov["poc_v2_outputs_existing_at_creation"] is False
    records, manifest = load_state_bank(path)  # re-verifies hashes, ground truth, metadata
    assert len(records) == 200 and manifest["config"]["base_seed"] == 20261007
    assert manifest["config"] == load_config(CFG).state_bank.to_dict()
    others = {json.loads(l)["canonical_state_hash"] for f in Path("data/state_banks").glob("*.jsonl")
              if f.name != "poc_v2.jsonl" for l in f.read_text().splitlines()}
    assert not others & {r.state_hash for r in records}


def test_seed_audit_all_4000_cells_distinct_and_deterministic():
    cfg = load_config(CFG)
    states = select_states(cfg, load_state_bank(cfg.state_bank.path, verify=False)[0])
    sers = ["natural_language", "json", "key_value", "predicates"]
    seeds = {(s.state_id, ser, k): generation_seed(cfg.seed, cfg.models[0].model_id, s.state_id, ser, k)
             for s in states for ser in sers for k in range(cfg.samples_per_cell)}
    assert len(seeds) == 4000 and len(set(seeds.values())) == 4000  # independent across serializers AND samples
    k0 = next(iter(seeds))
    assert generation_seed(cfg.seed, cfg.models[0].model_id, *k0) == seeds[k0]  # deterministic
