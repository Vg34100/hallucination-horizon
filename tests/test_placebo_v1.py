"""Gridworld placebo v1 (docs/placebo_v1/SPEC.md): serializer, configs, reproduction check and analysis."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from state_interface.config import load_config
from state_interface.evaluators.matched_state import generation_seed
from state_interface.renderers import PLACEBO_SERIALIZERS_V2, PRIMARY_SERIALIZERS_V2, DecodeError, get_renderer
from state_interface.state_bank import load_state_bank

ROOT = Path(__file__).resolve().parents[1]
POC_RUN = ROOT / "results/state_interface/poc_v2/si_poc_v2_qwen14b-hf-db1b8c434b"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"placebo_{name}", ROOT / "reports/placebo_v1" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def bank():
    return load_state_bank(ROOT / "data/state_banks/poc_v2.jsonl")[0]


def test_registered_but_never_primary():
    assert PLACEBO_SERIALIZERS_V2 == ("json_keyorder@v2",)
    assert "json_keyorder@v2" not in PRIMARY_SERIALIZERS_V2


def test_certified_and_values_identical_to_json_v2(bank):
    p, j = get_renderer("json_keyorder@v2"), get_renderer("json@v2")
    for rec in bank:
        pt, jt = p.render(rec.state), j.render(rec.state)
        assert p.decode(pt) == p.expected_facts(rec.state) == j.expected_facts(rec.state)
        assert json.loads(pt) == json.loads(jt)  # same values, lists and list orders
        assert pt != jt and pt.count("\n") == jt.count("\n")
        assert sorted(pt) == sorted(jt)  # same multiset of characters: a pure reordering
        assert p.render(rec.state) == pt  # deterministic


def test_placebo_key_order(bank):
    text = get_renderer("json_keyorder@v2").render(bank[0].state)
    top = [k for k, _ in json.loads(text, object_pairs_hook=lambda x: x)]
    assert top == ["walls", "goal", "agent", "actions", "axes", "origin", "position_format", "grid", "legal_actions"]
    assert '"actions": {"N": {"dy": 1, "dx": 0}, "S": {"dy": -1, "dx": 0}' in text


def test_decoder_is_strict(bank):
    p, j = get_renderer("json_keyorder@v2"), get_renderer("json@v2")
    st = bank[0].state
    with pytest.raises(DecodeError):
        p.decode(j.render(st))  # json@v2 key order is not the placebo order
    text = p.render(st)
    with pytest.raises(DecodeError):
        p.decode(text.replace('"grid": {"height"', '"grid": {"hint": 1, "height"'))
    with pytest.raises(DecodeError):
        p.decode(text.replace('"corner": "south_west"', '"corner": "north_west"'))
    swapped = text.replace('"N": {"dy": 1, "dx": 0}, "S": {"dy": -1, "dx": 0}', '"S": {"dy": -1, "dx": 0}, "N": {"dy": 1, "dx": 0}')
    with pytest.raises(DecodeError):
        p.decode(swapped)


ALLOWED = {"_comment", "name", "serializers", "output_dir", "max_states"}


@pytest.mark.parametrize("name,serializers,max_states", [
    ("placebo_v1_repro_qwen14b.json", ["json@v2"], 20),
    ("placebo_v1_qwen14b.json", ["json_keyorder@v2"], None),
    ("placebo_v1_fresh_qwen14b.json", ["json@v2", "json_keyorder@v2"], None),
])
def test_configs_differ_from_poc_v2_only_where_allowed(name, serializers, max_states):
    base = json.loads((ROOT / "configs/poc_v2/poc_v2_qwen14b.json").read_text())
    cfg = json.loads((ROOT / "configs/placebo_v1" / name).read_text())
    for k in set(base) | set(cfg):
        if k not in ALLOWED:
            assert cfg.get(k) == base.get(k), k
    assert cfg["serializers"] == serializers and cfg.get("max_states") == max_states
    load_config(ROOT / "configs/placebo_v1" / name)


def test_repro_seeds_equal_frozen_poc_v2_seeds(bank):
    cfg = load_config(ROOT / "configs/placebo_v1/placebo_v1_repro_qwen14b.json")
    base = load_config(ROOT / "configs/poc_v2/poc_v2_qwen14b.json")
    assert cfg.seed == base.seed
    s = bank[0].state_id
    assert generation_seed(cfg.seed, "qwen2.5-14b-instruct", s, "json", 0) == generation_seed(
        base.seed, "qwen2.5-14b-instruct", s, "json", 0)
    assert generation_seed(cfg.seed, "qwen2.5-14b-instruct", s, "json_keyorder", 0) != generation_seed(
        cfg.seed, "qwen2.5-14b-instruct", s, "json", 0)


# ---------- synthetic run directories ----------

def _row(state, ser, k, action, *, tokens=None, optimal=None, prompt="p", seed=None):
    return {"state_id": state, "serializer_id": ser, "serializer_version": "v2", "sample_index": k, "status": "ok",
            "parse_ok": action is not None, "parsed_action": action, "valid_action": action is not None,
            "optimal_action": optimal if optimal is not None else action == "N",
            "prompt_hash": f"{prompt}-{state}-{ser}", "generation_seed": seed if seed is not None else hash((state, ser, k)) % 10**6,
            "provider_metadata": {"new_token_ids": tokens if tokens is not None else [k], "load_fingerprint": "fp"}}


def _write(run: Path, rows: list[dict], k: int = 5) -> Path:
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({"identity": {"samples_per_cell": k}}))
    (run / "generations.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return run


def test_repro_check_pass_and_fail(tmp_path):
    rc = _load("repro_check")
    frozen = [_row(f"s{i}", "json", k, "N") for i in range(4) for k in range(5)]
    _write(tmp_path / "frozen", frozen + [_row("s0", "predicates", 0, "E")])
    _write(tmp_path / "same", [dict(r) for r in frozen])
    assert rc.check(tmp_path / "same", tmp_path / "frozen")["PASS"]
    drift = [dict(r, provider_metadata={"new_token_ids": [99], "load_fingerprint": "fp2"}) if r["sample_index"] < 2 else dict(r)
             for r in frozen]
    res = rc.check(_write(tmp_path / "drift", drift), tmp_path / "frozen")
    assert not res["PASS"] and res["token_identical_rate"] == pytest.approx(0.6) and res["next_step"].startswith("2b")
    bad_prompt = [dict(r, prompt_hash="x") if r["state_id"] == "s0" and r["sample_index"] == 0 else dict(r) for r in frozen]
    assert not rc.check(_write(tmp_path / "prompt", bad_prompt), tmp_path / "frozen")["PASS"]


def _poc_rows(n, keyorder_like_json: bool):
    rows, plac = [], []
    for i in range(n):
        s = f"s{i}"
        # json always N; NL always E; KV and predicates always N -> format pairs with NL disagree completely
        for k in range(5):
            rows += [_row(s, "json", k, "N"), _row(s, "natural_language", k, "E"),
                     _row(s, "key_value", k, "N"), _row(s, "predicates", k, "N")]
            plac.append(_row(s, "json_keyorder", k, "N" if keyorder_like_json else "W"))
    return rows, plac


def test_analysis_null_placebo(tmp_path):
    an = _load("analysis")
    poc, plac = _poc_rows(12, keyorder_like_json=True)
    res = an.analyze(_write(tmp_path / "poc", poc), _write(tmp_path / "pl", plac), "frozen", n_perm=50)
    assert res["NC1_G_placebo_pair_exact_excess"]["excess"] == pytest.approx(0.0)
    # 3 of 6 primary pairs involve NL and disagree fully: mean pair excess 0.5; placebo 0
    assert res["NC2_G_format_pairs_minus_placebo_exact"]["estimate"] == pytest.approx(0.5)
    assert res["NC2_J_json_pairs_minus_placebo_exact"]["estimate"] == pytest.approx(1 / 3)
    assert res["NC2_G_format_specific"] and not res["NC1_G_positive"]


def test_analysis_placebo_as_strong_as_formats(tmp_path):
    an = _load("analysis")
    poc, plac = _poc_rows(12, keyorder_like_json=False)
    res = an.analyze(_write(tmp_path / "poc", poc), _write(tmp_path / "pl", plac), "frozen", n_perm=50)
    assert res["NC1_G_placebo_pair_exact_excess"]["excess"] == pytest.approx(1.0)
    assert res["NC1_G_positive"] and not res["NC2_G_format_specific"]


def test_analysis_fresh_json_source_and_incomplete_cells(tmp_path):
    an = _load("analysis")
    poc, plac = _poc_rows(6, keyorder_like_json=True)
    fresh_json = [_row(r["state_id"], "json", r["sample_index"], "W") for r in plac]
    res = an.analyze(_write(tmp_path / "poc", poc), _write(tmp_path / "pl", plac + fresh_json), "fresh", n_perm=20)
    assert res["NC1_G_placebo_pair_exact_excess"]["excess"] == pytest.approx(1.0)  # fresh json W vs keyorder N
    with pytest.raises(SystemExit):
        an.analyze(tmp_path / "poc", _write(tmp_path / "short", plac[:-1]), "frozen", n_perm=5)


@pytest.mark.skipif(not POC_RUN.exists(), reason="frozen POC v2 raw run not present (results/ is not committed)")
def test_estimator_reproduces_poc_v2_headline():
    an = _load("analysis")
    from state_interface.analysis.metrics import action_outcome
    from state_interface.workflow.metrics import state_excess

    cells = an.load_cells(POC_RUN, an.PRIMARY, 5)
    ex = [state_excess({f: [action_outcome(r) for r in cells[s][f]] for f in an.PRIMARY}) for s in cells]
    assert len(ex) == 200
    assert sum(e[2] for e in ex) / 200 == pytest.approx(0.0610667, abs=1e-6)
