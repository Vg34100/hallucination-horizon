"""Gemma 4 12B-it replication: configs differ from the frozen Qwen/Phi-4 configs only in the model entry, the run
name, output dir and (gate only) the fresh gate bank (docs/gemma4_replication/EXPERIMENT_SPEC.md)."""

import hashlib
import json
from pathlib import Path

from state_interface.state_bank import load_state_bank

ALLOWED = {"_comment", "name", "models", "output_dir"}
REV = "707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7"


def _j(p):
    return json.loads(Path(p).read_text())


def _diff(a, b):
    return {k for k in set(a) | set(b) if a.get(k) != b.get(k)}


def _hf_wo_rev(c):
    return {k: v for k, v in c["models"][0]["hf"].items() if k != "revision"}


def test_replication_config_matches_frozen_qwen_except_model():
    q, g = _j("configs/poc_v2/poc_v2_qwen14b.json"), _j("configs/gemma4/poc_v2_gemma4.json")
    assert _diff(q, g) <= ALLOWED
    m = g["models"][0]
    assert m["model"] == "/home/pablo/models/gemma-4-12B-it-707f0a3b-resharded" and m["hf"]["revision"] == REV and m["provider"] == "huggingface"
    assert "707f0a3b" in m["_provenance"]
    assert _hf_wo_rev(g) == _hf_wo_rev(q)
    assert _diff(_j("configs/poc_v2/poc_v2_smoke.json"), _j("configs/gemma4/poc_v2_gemma4_smoke.json")) <= ALLOWED


def test_gate_configs_unchanged_interface_and_fresh_bank():
    for suf in ("", "_batched"):
        p, g = _j(f"configs/phi4/final_competence_phi4{suf}.json"), _j(f"configs/gemma4/final_competence_gemma4{suf}.json")
        assert _diff(p, g) <= ALLOWED | {"state_bank"}
        assert _hf_wo_rev(p) == _hf_wo_rev(g)
        keys = set(p["state_bank"]) - {"name", "path", "purpose", "base_seed", "exclude_banks"}
        assert {k: p["state_bank"][k] for k in keys} == {k: g["state_bank"][k] for k in keys}
    recs, _ = load_state_bank("data/state_banks/final_competence_v4.jsonl")
    mine = {r.state_hash for r in recs}
    assert len(recs) == 40
    for other in Path("data/state_banks").glob("*.jsonl"):
        if other.name != "final_competence_v4.jsonl":
            theirs = {json.loads(l)["canonical_state_hash"] for l in other.read_text().splitlines() if l.strip()}
            assert not mine & theirs, other
    assert hashlib.sha256(Path("configs/final_competence/gate_v1.json").read_bytes()).hexdigest() == \
        Path("configs/final_competence/gate_v1.sha256").read_text().split()[0]
