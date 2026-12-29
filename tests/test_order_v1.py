"""Key-order study v1 (docs/order_v1/SPEC.md): serializers, configs and analysis."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from state_interface.renderers import ORDER_SERIALIZERS_V1, PRIMARY_SERIALIZERS_V2, DecodeError, get_renderer
from state_interface.state_bank import load_state_bank

ROOT = Path(__file__).resolve().parents[1]
ALL_JSON = ("json@v2", "json_keyorder@v2") + ORDER_SERIALIZERS_V1


def _analysis():
    spec = importlib.util.spec_from_file_location("order_v1_analysis", ROOT / "reports/order_v1/analysis.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def bank():
    return load_state_bank(ROOT / "data/state_banks/poc_v2.jsonl")[0]


def _top(text):
    return [k for k, _ in json.loads(text, object_pairs_hook=lambda x: x)]


def test_registered_but_never_primary():
    assert ORDER_SERIALIZERS_V1 == ("json_toporder@v2", "json_innerorder@v2", "json_perm1@v2", "json_perm2@v2")
    assert not set(ORDER_SERIALIZERS_V1) & set(PRIMARY_SERIALIZERS_V2)


def test_certified_values_identical_and_pure_reorderings(bank):
    j = get_renderer("json@v2")
    for ref in ORDER_SERIALIZERS_V1:
        r = get_renderer(ref)
        for rec in bank:
            t, jt = r.render(rec.state), j.render(rec.state)
            assert r.decode(t) == r.expected_facts(rec.state) == j.expected_facts(rec.state)
            assert json.loads(t) == json.loads(jt)
            assert t != jt and t.count("\n") == jt.count("\n") and sorted(t) == sorted(jt)


def test_all_six_arms_render_differently_and_keep_fixed_parts(bank):
    st = bank[0].state
    texts = {ref: get_renderer(ref).render(st) for ref in ALL_JSON}
    assert len(set(texts.values())) == 6
    for t in texts.values():
        assert _top(t)[-1] == "legal_actions"
        assert t.index('"N"') < t.index('"S"') < t.index('"E"') < t.index('"W"')


def test_factor_arms_split_the_placebo(bank):
    st = bank[0].state
    j, p = get_renderer("json@v2").render(st), get_renderer("json_keyorder@v2").render(st)
    top, inner = get_renderer("json_toporder@v2").render(st), get_renderer("json_innerorder@v2").render(st)
    assert _top(top) == _top(p) and _top(inner) == _top(j)
    assert '"grid": {"width"' in j and '"grid": {"height"' in p
    assert '"grid": {"width"' in top and '"grid": {"height"' in inner
    assert '{"dx": 0, "dy": 1}' in top and '{"dy": 1, "dx": 0}' in inner


def test_decoders_are_strict(bank):
    st = bank[0].state
    for ref in ORDER_SERIALIZERS_V1:
        r = get_renderer(ref)
        for other in ALL_JSON:
            if other != ref:
                with pytest.raises(DecodeError):
                    r.decode(get_renderer(other).render(st))
        with pytest.raises(DecodeError):
            r.decode(r.render(st).replace('"corner": "south_west"', '"corner": "north_west"'))


ALLOWED = {"_comment", "name", "serializers", "output_dir"}


@pytest.mark.parametrize("name,n", [("order_v1_A_qwen14b.json", 6), ("order_v1_B_qwen14b.json", 3)])
def test_configs_differ_from_poc_v2_only_where_allowed(name, n):
    poc = json.loads((ROOT / "configs/poc_v2/poc_v2_qwen14b.json").read_text())
    cfg = json.loads((ROOT / "configs/order_v1" / name).read_text())
    assert set(cfg) == set(poc)
    assert {k for k in cfg if cfg[k] != poc[k]} <= ALLOWED
    assert len(cfg["serializers"]) == n and cfg["output_dir"] == "results/state_interface/order_v1"


def test_stages_cover_formats_and_orders_once():
    a = json.loads((ROOT / "configs/order_v1/order_v1_A_qwen14b.json").read_text())["serializers"]
    b = json.loads((ROOT / "configs/order_v1/order_v1_B_qwen14b.json").read_text())["serializers"]
    assert set(a) == set(ALL_JSON) and not set(a) & set(b)
    assert set(b) | {"json@v2"} == set(PRIMARY_SERIALIZERS_V2)


def test_holm():
    h = _analysis().holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert h == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def _write_run(d: Path, rows, k=5):
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({"identity": {"samples_per_cell": k}}))
    (d / "generations.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def _row(s, ser, i, act, opt="N"):
    return {"state_id": s, "serializer_id": ser, "serializer_version": "v2", "sample_index": i, "status": "ok",
            "parse_ok": True, "valid_action": True, "parsed_action": act, "optimal_actions": [opt],
            "optimal_action": act == opt, "valid_actions": ["N", "S", "E", "W"]}


def test_synthetic_analysis(tmp_path):
    """json always picks N; every variant always picks S; formats pick N: variants show excess, formats none."""
    mod = _analysis()
    a, b = [], []
    for s in range(12):
        for i in range(5):
            a.append(_row(f"s{s}", "json", i, "N"))
            for v in mod.VARIANTS:
                a.append(_row(f"s{s}", v, i, "S"))
            for f in mod.STAGE_B:
                b.append(_row(f"s{s}", f, i, "N"))
    _write_run(tmp_path / "A", a)
    _write_run(tmp_path / "B", b)
    res = mod.analyze(tmp_path / "A", tmp_path / "B", n_perm=200)
    assert res["P1_placebo_replication_exact_excess"]["excess"] == pytest.approx(1.0)
    assert res["P3_keyorder_floor_exact"]["estimate"] == pytest.approx(1.0)
    assert res["P2_variant_optimal_rate_minus_json"]["json_perm1"]["estimate"] == pytest.approx(-1.0)
    assert all(res["P2_factor_carries_placebo_effect"].values())
    assert res["P4_reference_4format_exact_excess"]["excess"] == pytest.approx(0.0)
    assert res["P4_formats_minus_floor_exact"]["estimate"] == pytest.approx(-1.0)
    assert res["P4_formats_exceed_floor"] is False


def test_incomplete_stage_a_is_refused(tmp_path):
    mod = _analysis()
    _write_run(tmp_path / "A", [_row("s0", "json", i, "N") for i in range(5)])
    with pytest.raises(SystemExit):
        mod.analyze(tmp_path / "A", None, n_perm=10)
