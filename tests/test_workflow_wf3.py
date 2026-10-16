"""workflow interface wf3 (docs/workflow_v1/DESIGN_v3.md): one shared answer instruction, unchanged serializers and
parser, the generation settings in the run identity, the fresh calibration bank, and the frozen attribution logic.
Fake agents only; no model, no GPU."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from state_interface.workflow.env import GeneratorConfig, WorkflowState, generate_bank, legal_actions
from state_interface.workflow.feasibility import pilot_feasibility
from state_interface.workflow.render import (
    INTERFACES, PROMPT_PREFIX, PROMPT_SUFFIX_WF3, SERIALIZERS_WF2, certify_wf2, parse_final, prompt_wf2, prompt_wf3,
)
from state_interface.workflow.run import RunConfig, fake_oracle, run

BANK_V1 = "data/workflow_banks/workflow_calib_v1.jsonl"
BANK_V2 = "data/workflow_banks/workflow_calib_v2.jsonl"
BANK_V3 = "data/workflow_banks/workflow_calib_v3.jsonl"
GEN = (("max_tokens", 2048), ("temperature", 0.7), ("top_p", 0.95))


def _bank(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines()]


def _states(path):
    return [WorkflowState.from_dict(r["state"]) for r in _bank(path)]


def test_wf3_state_text_identical_to_wf2_and_only_suffix_changes():
    for s in _states(BANK_V3) + _states(BANK_V2):
        for k in SERIALIZERS_WF2:
            p2, p3 = prompt_wf2(s, k), prompt_wf3(s, k)
            body = PROMPT_PREFIX + certify_wf2(s, k)
            assert p2.startswith(body) and p3.startswith(body)
            assert all(a in certify_wf2(s, k) for a in legal_actions(s))


def test_wf3_wrapper_byte_identical_across_formats():
    for s in _states(BANK_V3):
        suffixes = {prompt_wf3(s, k)[len(PROMPT_PREFIX + certify_wf2(s, k)):] for k in SERIALIZERS_WF2}
        assert len(suffixes) == 1
        (suf,) = suffixes
        assert "single next action" in suf and "nothing after it" in suf and "FINAL: <action>" in suf
    assert "{catalogue}" in PROMPT_SUFFIX_WF3


def test_parser_unchanged_and_strict():
    s = _states(BANK_V3)[0]
    a = legal_actions(s)[0]
    assert parse_final(f"reasoning\nFINAL: {a}", s) == (a, None)
    for bad in (f"FINAL: {a}\nRUN T1", f"**FINAL: {a}**", f"FINAL: {a}\n```", f"Final: {a}"):
        assert parse_final(bad, s) == (None, "no_exact_final_line")


def test_identity_includes_generation_from_wf3_and_legacy_ids_unchanged():
    base = dict(name="t", bank_path=BANK_V2, serializers=tuple(SERIALIZERS_WF2), samples_per_cell=5,
                episodes_per_cell=0, seed=20261019, model_id="qwen2.5-14b-instruct", n_states=None)
    sha = hashlib.sha256(Path(BANK_V2).read_bytes()).hexdigest()
    # the frozen wf2 pilot run id is reproduced whether or not generation settings are passed
    for gen in (None, (("max_tokens", 1024), ("temperature", 0.7), ("top_p", 0.95))):
        ident = RunConfig(**base, interface="wf2", generation=gen).identity(sha)
        assert hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest().startswith("2b78db5048")
    with pytest.raises(ValueError):
        RunConfig(**base, interface="wf3").identity(sha)
    i2048 = RunConfig(**base, interface="wf3", generation=GEN).identity(sha)
    i1024 = RunConfig(**base, interface="wf3", generation=(("max_tokens", 1024),) + GEN[1:]).identity(sha)
    assert i2048 != i1024 and i2048["generation"]["max_tokens"] == 2048
    assert i2048["template"] == "wf_brief_reasoning_final/v3"


def test_calib_v3_regenerates_and_excludes_earlier_banks():
    m = json.loads(Path(BANK_V3).with_suffix(".manifest.json").read_text())
    b = m["bank"]
    prior = frozenset(r["state_hash"] for p in (BANK_V1, BANK_V2) for r in _bank(p))
    extra = {k: (tuple(v) if isinstance(v, list) else v) for k, v in b["generator"].items()}
    recs, _ = generate_bank(GeneratorConfig(name=b["name"], base_seed=b["base_seed"], n_states=b["n_states"],
                                            min_distance=b["min_distance"], max_distance=b["max_distance"],
                                            dead_end_fraction=b["dead_end_fraction"], exclude_hashes=prior, **extra))
    text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in recs)
    assert hashlib.sha256(text.encode()).hexdigest() == m["jsonl_sha256"] == hashlib.sha256(Path(BANK_V3).read_bytes()).hexdigest()
    assert not {r["state_hash"] for r in recs} & prior


def test_frozen_configs_differ_from_wf2_only_where_documented():
    p2 = json.loads(Path("configs/workflow_v2/workflow_pilot_v2_qwen14b.json").read_text())
    p3 = json.loads(Path("configs/workflow_v3/workflow_pilot_v3_qwen14b.json").read_text())
    arm = json.loads(Path("configs/workflow_v3/workflow_attribution_v3_qwen14b.json").read_text())
    assert p3["model"] == p2["model"] == arm["model"]
    assert p3["generation"] == arm["generation"] == {**p2["generation"], "max_tokens": 2048}
    assert p3["interface"] == arm["interface"] == "wf3"
    assert p3["bank"]["path"] == BANK_V3 and p3["n_states"] is None and p3["samples_per_cell"] == 5
    assert arm["bank"] == p2["bank"] and arm["seed"] == p2["seed"] and arm["n_states"] == 12
    assert p3["episodes_per_cell"] == arm["episodes_per_cell"] == 0


def test_wf3_fake_run_pilot_check_and_attribution(tmp_path):
    cfg = RunConfig(name="t", bank_path=BANK_V3, serializers=tuple(SERIALIZERS_WF2), samples_per_cell=5,
                    episodes_per_cell=1, seed=1, model_id="fake", n_states=4, interface="wf3", generation=GEN)
    out = run(cfg, fake_oracle(epsilon=0.3, parse_fail=0.05), tmp_path / "a")
    pc = pilot_feasibility(out, BANK_V3, n_boot=200)
    assert set(pc["criteria"]) == {"P1", "P2", "P3", "P4"} and pc["n_states"] == 4
    assert INTERFACES["wf3"]["template"] in (out / "config.json").read_text()
    spec = importlib.util.spec_from_file_location("attr", "reports/workflow_v3_pilot/attribution.py")
    attr = importlib.util.module_from_spec(spec)
    sys.modules["attr"] = attr
    spec.loader.exec_module(attr)
    mk = lambda n, stop, cat: {"meta": {"new_tokens": n, "stop_reason": stop}, "category": cat}
    assert attr.at_cut(mk(1500, "eos", "optimal")) == {"truncated": True, "parse_failure": True, "optimal": False, "format_failure": None}
    assert attr.at_cut(mk(900, "eos", "optimal"))["optimal"] is True
    assert attr.at_cut(mk(1024, "length", "parse_failure"))["truncated"] is True
    assert attr.at_cut(mk(1024, "eos", "optimal"))["truncated"] is False
    assert attr.at_cut(mk(300, "eos", "parse_failure"))["format_failure"] is True


def test_placebo_serializer_certified_and_semantically_null():
    from state_interface.workflow.render import SERIALIZERS_WF3, certify_wf3, observation_facts
    from state_interface.workflow.render import DecodeError as _DE

    r = SERIALIZERS_WF3["json_keyorder"]
    for path in (BANK_V3, "data/workflow_banks/workflow_eval_v1.jsonl"):
        for s in _states(path):
            text = certify_wf3(s, "json_keyorder")
            base = certify_wf2(s, "json")
            assert text != base and sorted(text.replace(",", "").split()) != [] and r.decode(text) == observation_facts(s)
            assert json.loads(text) == json.loads(base)  # identical JSON value: only key order differs
    s = _states(BANK_V3)[0]
    with pytest.raises(_DE):
        r.decode(certify_wf2(s, "json"))  # the standard key order is rejected by the placebo decoder
    p3 = {prompt_wf3(s, k)[len(PROMPT_PREFIX + certify_wf3(s, k)):] for k in SERIALIZERS_WF3}
    assert len(p3) == 1


def test_eval_config_frozen_design():
    c = json.loads(Path("configs/workflow_eval_v1/workflow_eval_v1_qwen14b.json").read_text())
    p3 = json.loads(Path("configs/workflow_v3/workflow_pilot_v3_qwen14b.json").read_text())
    assert c["model"] == p3["model"] and c["generation"] == p3["generation"] and c["interface"] == "wf3"
    assert c["serializers"] == ["natural_language", "json", "key_value", "predicates", "json_keyorder"]
    assert c["samples_per_cell"] == 5 and c["episodes_per_cell"] == 0 and c["n_states"] is None
    recs = _bank(c["bank"]["path"])
    assert len(recs) == 200
    excluded = {r["state_hash"] for p in (BANK_V1, BANK_V2, BANK_V3) for r in _bank(p)}
    excluded |= {json.loads(l)["state_hash"] for l in Path("reports/workflow_v3_design/design_only_state_hashes.jsonl").read_text().splitlines()}
    assert not {r["state_hash"] for r in recs} & excluded
