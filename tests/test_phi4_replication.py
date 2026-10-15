"""Phi-4 independent-model replication: the only differences from the frozen Qwen configs are the model entry,
the run name and the output directory (docs/phi4_replication/EXPERIMENT_SPEC.md)."""

import hashlib
import json
from pathlib import Path

from state_interface.config import load_config
from state_interface.state_bank import load_state_bank

ALLOWED_DIFF = {"_comment", "name", "models", "output_dir"}
PHI4_REVISION = "2db69c1c3e91a05d2c64a3185acfbaf36f744e25"


def _j(p: str) -> dict:
    return json.loads(Path(p).read_text())


def _diff_keys(a: dict, b: dict) -> set[str]:
    return {k for k in set(a) | set(b) if a.get(k) != b.get(k)}


def test_replication_config_differs_from_frozen_poc_v2_only_in_model():
    q, p = _j("configs/poc_v2/poc_v2_qwen14b.json"), _j("configs/phi4/poc_v2_phi4.json")
    assert _diff_keys(q, p) <= ALLOWED_DIFF
    qm, pm = q["models"][0], p["models"][0]
    assert pm["model"] == "microsoft/phi-4" and pm["hf"]["revision"] == PHI4_REVISION
    # every load/sampling setting other than the repo and revision is the frozen Qwen setting
    strip = lambda hf: {k: v for k, v in hf.items() if k != "revision"}  # noqa: E731
    assert strip(pm["hf"]) == strip(qm["hf"])
    assert pm["provider"] == qm["provider"] == "huggingface"


def test_smoke_and_gate_configs_differ_only_in_model_and_bank():
    assert _diff_keys(_j("configs/poc_v2/poc_v2_smoke.json"), _j("configs/phi4/poc_v2_phi4_smoke.json")) <= ALLOWED_DIFF
    for suffix in ("", "_batched"):
        q = _j(f"configs/final_competence/final_competence_q14{suffix}.json")
        p = _j(f"configs/phi4/final_competence_phi4{suffix}.json")
        assert _diff_keys(q, p) <= ALLOWED_DIFF | {"state_bank"}
        for k in ("serializers", "prompt_template", "parser", "generation", "samples_per_cell", "seed", "analysis"):
            assert q[k] == p[k], k
        assert {k: v for k, v in q["models"][0]["hf"].items() if k != "revision"} == \
            {k: v for k, v in p["models"][0]["hf"].items() if k != "revision"}
        gen_keys = set(q["state_bank"]) - {"name", "path", "purpose", "base_seed", "exclude_banks"}
        assert {k: q["state_bank"][k] for k in gen_keys} == {k: p["state_bank"][k] for k in gen_keys}


def test_gate_bank_is_fresh_and_gate_criteria_unchanged():
    assert hashlib.sha256(Path("configs/final_competence/gate_v1.json").read_bytes()).hexdigest() == \
        Path("configs/final_competence/gate_v1.sha256").read_text().split()[0]
    cfg = _j("configs/phi4/final_competence_phi4.json")
    recs, _ = load_state_bank(cfg["state_bank"]["path"])
    hashes = {r.state_hash for r in recs}
    assert len(recs) == 40
    for other in sorted(Path("data/state_banks").glob("*.jsonl")):
        if other.name == "final_competence_v3.jsonl":
            continue
        # banks that existed when final_competence_v3 was generated were excluded explicitly; later banks
        # (e.g. mechanism_v1) were generated excluding it. Either way the state sets must be disjoint.
        theirs = {json.loads(l)["canonical_state_hash"] for l in other.read_text().splitlines() if l.strip()}
        assert not hashes & theirs, other


def test_replication_loads_and_uses_frozen_bank():
    cfg = load_config("configs/phi4/poc_v2_phi4.json")
    assert cfg.models[0].model_id == "phi-4"
    assert cfg.state_bank.path == "data/state_banks/poc_v2.jsonl"
    assert hashlib.sha256(Path(cfg.state_bank.path).read_bytes()).hexdigest() == \
        _j("data/state_banks/poc_v2.manifest.json")["jsonl_sha256"]
