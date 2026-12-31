"""Single-swap study v1 (docs/swap_v1/SPEC.md): serializers, configs, reproduction check and analysis."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from state_interface.renderers import (ORDER_SERIALIZERS_V1, PRIMARY_SERIALIZERS_V2, SWAP_SERIALIZERS_V1,
                                       DecodeError, get_renderer)
from state_interface.state_bank import load_state_bank

ROOT = Path(__file__).resolve().parents[1]
ALL_JSON = ("json@v2", "json_keyorder@v2") + ORDER_SERIALIZERS_V1 + SWAP_SERIALIZERS_V1
INNER_LINES = {"json_swapgrid@v2": 1, "json_swaporigin@v2": 3, "json_swapaxes@v2": 4, "json_swapdelta@v2": 5}


def _mod(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def bank():
    return load_state_bank(ROOT / "data/state_banks/poc_v2.jsonl")[0]


def test_registered_but_never_primary():
    assert SWAP_SERIALIZERS_V1 == ("json_swapgrid@v2", "json_swaporigin@v2", "json_swapaxes@v2", "json_swapdelta@v2")
    assert not set(SWAP_SERIALIZERS_V1) & set(PRIMARY_SERIALIZERS_V2)


def test_certified_and_exactly_one_line_changed(bank):
    j = get_renderer("json@v2")
    for ref, line in INNER_LINES.items():
        r = get_renderer(ref)
        for rec in bank:
            t, jt = r.render(rec.state), j.render(rec.state)
            assert r.decode(t) == r.expected_facts(rec.state) == j.expected_facts(rec.state)
            assert json.loads(t) == json.loads(jt) and sorted(t) == sorted(jt)
            diff = [i for i, (a, b) in enumerate(zip(t.splitlines(), jt.splitlines())) if a != b]
            assert diff == [line] and t.count("\n") == jt.count("\n")


def test_swaps_together_equal_innerorder(bank):
    """Applying the four line changes to json@v2 gives json_innerorder@v2 exactly."""
    for rec in bank[:20]:
        lines = get_renderer("json@v2").render(rec.state).splitlines()
        for ref, line in INNER_LINES.items():
            lines[line] = get_renderer(ref).render(rec.state).splitlines()[line]
        assert "\n".join(lines) == get_renderer("json_innerorder@v2").render(rec.state)


def test_all_arms_distinct_and_decoders_strict(bank):
    st = bank[0].state
    texts = {ref: get_renderer(ref).render(st) for ref in ALL_JSON}
    assert len(set(texts.values())) == len(ALL_JSON)
    for ref in SWAP_SERIALIZERS_V1:
        r = get_renderer(ref)
        for other in ALL_JSON:
            if other != ref:
                with pytest.raises(DecodeError):
                    r.decode(texts[other])
        with pytest.raises(DecodeError):
            r.decode(texts[ref].replace('"corner": "south_west"', '"corner": "north_west"'))


ALLOWED = {"_comment", "name", "serializers", "output_dir"}


@pytest.mark.parametrize("name,sers,extra", [
    ("swap_v1_repro_qwen14b.json", ("json@v2",), {"max_states": 20}),
    ("swap_v1_qwen14b.json", SWAP_SERIALIZERS_V1, {}),
    ("swap_v1_fresh_qwen14b.json", ("json@v2", "json_innerorder@v2") + SWAP_SERIALIZERS_V1, {}),
])
def test_configs_differ_from_order_a_only_where_allowed(name, sers, extra):
    base = json.loads((ROOT / "configs/order_v1/order_v1_A_qwen14b.json").read_text())
    cfg = json.loads((ROOT / "configs/swap_v1" / name).read_text())
    assert set(cfg) == set(base) | set(extra)
    assert {k for k in base if cfg[k] != base[k]} <= ALLOWED
    assert {k: cfg[k] for k in extra} == extra
    assert tuple(cfg["serializers"]) == sers and cfg["output_dir"] == "results/state_interface/swap_v1"


def test_manifest_hashes_match():
    import hashlib
    m = json.loads((ROOT / "reports/swap_v1/launch_manifest.json").read_text())
    for p, h in m["hashes_sha256"].items():
        assert hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == h, p
    for run in m["runs"].values():
        assert hashlib.sha256((ROOT / run["config"]).read_bytes()).hexdigest() == run["config_sha256"]
    assert hashlib.sha256((ROOT / "data/state_banks/poc_v2.jsonl").read_bytes()).hexdigest() == m["bank_sha256"]


def _write_run(d: Path, rows, k=5):
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({"identity": {"samples_per_cell": k}}))
    (d / "generations.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def _row(s, ser, i, act, opt="N"):
    return {"state_id": s, "serializer_id": ser, "serializer_version": "v2", "sample_index": i, "status": "ok",
            "parse_ok": True, "valid_action": True, "parsed_action": act, "optimal_actions": [opt],
            "optimal_action": act == opt, "valid_actions": ["N", "S", "E", "W"], "prompt_hash": f"{s}{ser}",
            "generation_seed": i, "provider_metadata": {"new_token_ids": [i, len(act)], "load_fingerprint": "f"}}


def test_synthetic_analysis(tmp_path):
    """json and origin always optimal; grid, axes, delta and innerorder never: the y-first pattern."""
    mod = _mod("swap_v1_analysis", "reports/swap_v1/analysis.py")
    sw, ref = [], []
    for s in range(12):
        for i in range(5):
            ref.append(_row(f"s{s}", "json", i, "N"))
            ref.append(_row(f"s{s}", "json_innerorder", i, "S"))
            for v in mod.SWAPS:
                sw.append(_row(f"s{s}", v, i, "N" if v == "json_swaporigin" else "S"))
    _write_run(tmp_path / "W", sw)
    _write_run(tmp_path / "R", ref)
    res = mod.analyze(tmp_path / "W", tmp_path / "R", n_perm=200)
    assert res["ref_source"] == "separate run (2a)"
    assert res["S0_innerorder_optimal_rate_minus_json"]["estimate"] == pytest.approx(-1.0)
    assert res["S1_harmful"] == {"json_swapgrid": True, "json_swaporigin": False,
                                 "json_swapaxes": True, "json_swapdelta": True}
    assert res["S1_main_driver"]["json_swapdelta"] and not res["S1_main_driver"]["json_swaporigin"]
    assert res["S2_yfirst_contrast"]["estimate"] == pytest.approx(1.0) and res["S2_yfirst_contrast"]["supported"]
    assert res["S3_additivity_sum_of_swaps_minus_innerorder"]["estimate"] == pytest.approx(-2.0)


def test_analysis_refuses_mismatched_states(tmp_path):
    mod = _mod("swap_v1_analysis", "reports/swap_v1/analysis.py")
    _write_run(tmp_path / "W", [_row("s0", v, i, "N") for v in mod.SWAPS for i in range(5)])
    _write_run(tmp_path / "R", [_row("s1", v, i, "N") for v in mod.REF for i in range(5)])
    with pytest.raises(SystemExit):
        mod.analyze(tmp_path / "W", tmp_path / "R", n_perm=10)


def test_repro_check_routes_to_2a_or_2b(tmp_path):
    mod = _mod("swap_v1_repro", "reports/swap_v1/repro_check.py")
    old = [_row("s0", "json", i, "N") for i in range(5)]
    _write_run(tmp_path / "F", old)
    _write_run(tmp_path / "same", old)
    bad = [dict(r, provider_metadata={"new_token_ids": [9], "load_fingerprint": "g"}) for r in old]
    _write_run(tmp_path / "diff", bad)
    assert mod.check(tmp_path / "same", tmp_path / "F")["next_step"].startswith("2a")
    r = mod.check(tmp_path / "diff", tmp_path / "F")
    assert not r["PASS"] and r["next_step"].startswith("2b")
