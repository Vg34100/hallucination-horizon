import json

import pytest
from helpers import tiny_bank_cfg

from state_interface.config import ConfigError, load_config
from state_interface.optimal_actions import compute_ground_truth
from state_interface.state_bank import (
    StateBankError,
    generate_state_bank,
    load_state_bank,
    manifest_path,
    write_state_bank,
)


def test_generation_is_deterministic(tmp_path):
    cfg = tiny_bank_cfg(tmp_path / "a.jsonl", n_states=12)
    a, sa = generate_state_bank(cfg)
    b, sb = generate_state_bank(cfg)
    assert [r.to_json_dict() for r in a] == [r.to_json_dict() for r in b]
    assert sa == sb


def test_written_bank_is_byte_identical_on_regeneration(tmp_path):
    cfg = tiny_bank_cfg(tmp_path / "a.jsonl", n_states=10)
    path, status = write_state_bank(cfg, *generate_state_bank(cfg))
    assert status == "created"
    first = path.read_bytes(), manifest_path(path).read_bytes()
    _, status = write_state_bank(cfg, *generate_state_bank(cfg))
    assert status == "unchanged"
    assert (path.read_bytes(), manifest_path(path).read_bytes()) == first


def test_different_seed_gives_different_bank(tmp_path):
    a, _ = generate_state_bank(tiny_bank_cfg(tmp_path / "a.jsonl", base_seed=1))
    b, _ = generate_state_bank(tiny_bank_cfg(tmp_path / "b.jsonl", base_seed=2))
    assert [r.state_id for r in a] != [r.state_id for r in b]


def test_bank_invariants(tmp_path):
    cfg = tiny_bank_cfg(tmp_path / "a.jsonl", n_states=40, detour_fraction=0.5)
    records, stats = generate_state_bank(cfg)
    assert len(records) == 40
    assert len({r.state_id for r in records}) == 40
    assert [r.bank_index for r in records] == list(range(40))
    for r in records:
        gt = compute_ground_truth(r.state)  # raises if unsolvable
        assert gt == r.ground_truth
        assert gt.shortest_distance >= cfg.min_distance
        assert len(gt.valid_actions) >= cfg.min_branching_factor
        assert r.metadata["branching_factor"] == len(gt.valid_actions)
        assert r.metadata["n_optimal_actions"] == len(gt.optimal_actions)
        assert r.source["generator"] and "attempt_seed" in r.source
    classes = [r.metadata["difficulty_class"] for r in records]
    assert classes.count("detour") == 20 and classes.count("direct") == 20
    assert stats["rejections"]["unreachable"] > 0, "generator should encounter and reject unsolvable layouts"


def test_refuses_to_overwrite_different_bank(tmp_path):
    p = tmp_path / "a.jsonl"
    write_state_bank(tiny_bank_cfg(p, base_seed=1), *generate_state_bank(tiny_bank_cfg(p, base_seed=1)))
    cfg2 = tiny_bank_cfg(p, base_seed=2)
    with pytest.raises(StateBankError):
        write_state_bank(cfg2, *generate_state_bank(cfg2))
    _, status = write_state_bank(cfg2, *generate_state_bank(cfg2), force=True)
    assert status == "overwritten"


def test_load_detects_tampering(tmp_path):
    cfg = tiny_bank_cfg(tmp_path / "a.jsonl", n_states=4)
    path, _ = write_state_bank(cfg, *generate_state_bank(cfg))
    records, manifest = load_state_bank(path)
    assert len(records) == 4 and manifest["n_states"] == 4

    lines = path.read_text().splitlines()
    rec = json.loads(lines[0])
    rec["ground_truth"]["optimal_actions"] = ["N", "S", "E", "W"]
    lines[0] = json.dumps(rec, sort_keys=True)
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(StateBankError, match="sha256"):
        load_state_bank(path)
    # Even with a matching checksum, recomputation catches the bad ground truth.
    import hashlib

    m = json.loads(manifest_path(path).read_text())
    m["jsonl_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path(path).write_text(json.dumps(m))
    with pytest.raises(StateBankError, match="ground truth"):
        load_state_bank(path)


def test_impossible_constraints_fail_loudly(tmp_path):
    cfg = tiny_bank_cfg(tmp_path / "a.jsonl", min_distance=100, max_attempts=200)
    with pytest.raises(StateBankError, match="relax"):
        generate_state_bank(cfg)


@pytest.mark.parametrize("name", ["tiny", "smoke", "poc", "hf_smoke", "instruct_smoke", "llama_pilot", "qwen_pilot"])
def test_repo_configs_load(name):
    cfg = load_config(f"configs/state_interface_{name}.json")
    assert len(cfg.serializers) == 4
    assert cfg.fake_models


def test_poc_config_matches_target_design():
    cfg = load_config("configs/state_interface_poc.json")
    assert cfg.state_bank.n_states == 200
    assert cfg.samples_per_cell == 5
    assert len([m for m in cfg.models if m.provider == "ollama"]) == 2
    assert cfg.ollama.base_url.startswith("http://localhost")


def test_config_rejects_unknown_keys(tmp_path):
    raw = json.loads(open("configs/state_interface_tiny.json").read())
    raw["samples"] = 3
    p = tmp_path / "c.json"
    p.write_text(json.dumps(raw))
    with pytest.raises(ConfigError, match="unknown keys"):
        load_config(p)


def test_balance_unique_direction_with_tied_states(tmp_path):
    cfg = tiny_bank_cfg(tmp_path / "u.jsonl", n_states=40, base_seed=9, grid_sizes=[[4, 4], [5, 5]],
                        wall_densities=[0.1, 0.2], max_branching_factor=3, detour_fraction=0.25, tied_fraction=0.2,
                        balance_unique_direction=True)
    records, stats = generate_state_bank(cfg)
    uniq = [r for r in records if not r.metadata["has_tied_optimal"]]
    tied = [r for r in records if r.metadata["has_tied_optimal"]]
    assert len(tied) == 8 and len(uniq) == 32
    by_dir = {a: sum(r.ground_truth.optimal_actions == (a,) for r in uniq) for a in "NSEW"}
    assert by_dir == {"N": 8, "S": 8, "E": 8, "W": 8}
    assert sum(r.metadata["difficulty_class"] == "detour" for r in records) == 10
    # unchanged default: option omitted from the manifest config when unset
    assert "balance_unique_direction" not in tiny_bank_cfg(tmp_path / "x.jsonl").to_dict()
