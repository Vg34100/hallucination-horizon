"""Final-competence candidate interface and gate evaluation."""

import json

import pytest
from helpers import HAND_STATE, tiny_bank_cfg

from state_interface.analysis.final_gate import evaluate_final_gate
from state_interface.analysis.run_analysis import analyze_run
from state_interface.config import ExperimentConfig, load_config
from state_interface.evaluators.matched_state import run_experiment
from state_interface.renderers import get_renderer
from state_interface.state import CanonicalGridState
from state_interface.state_bank import generate_state_bank, write_state_bank
from state_interface.verification import verify_rendering, verify_text

QUIET = lambda *_: None  # noqa: E731
GATE = "configs/final_competence/gate_v1.json"


def test_candidate_certifies_state_and_legal_set(tmp_path):
    r = get_renderer("natural_language_yup_legal")
    records, _ = generate_state_bank(tiny_bank_cfg(tmp_path / "b.jsonl", n_states=30, base_seed=8))
    for rec in records:
        assert verify_rendering(rec.state, r).ok
    boxed = CanonicalGridState(3, 3, (1, 1), (0, 0), ((1, 0), (0, 1), (2, 1), (1, 2)))  # no legal action
    assert "There are no legal actions" in r.render(boxed) and verify_rendering(boxed, r).ok


@pytest.mark.parametrize("old,new", [
    ("current position: N, S, E.", "current position: N, E."),        # changed legal set
    ("current position: N, S, E.", "current position: N, S, E, W."),  # added illegal action
    ("current position: N, S, E.", "current position: E, N, S."),     # wrong order
    ("\nLegal actions from the agent's current position: N, S, E.", ""),  # missing legal line
    ("The goal is at (3, 2).", "The goal is at (3, 0)."),              # unflipped coordinate
    ("current position: N, S, E.", "current position: N, S, E.\nBest action: E."),  # hint
])
def test_candidate_mutations_fail(old, new):
    r = get_renderer("natural_language_yup_legal")
    text = r.render(HAND_STATE)
    assert old in text
    assert not verify_text(HAND_STATE, r, text.replace(old, new, 1)).ok


def test_repo_final_competence_config():
    cfg = load_config("configs/final_competence/final_competence.json")
    assert cfg.serializers == ("natural_language_yup_legal",)
    assert cfg.prompt_template == "brief_reasoning_final/v1" and cfg.parser == "final_line/v1"
    assert cfg.models[0].generation.max_tokens == 1024 and cfg.samples_per_cell == 5
    assert "NOT PAPER-EVALUATION DATA" in cfg.state_bank.purpose


def _run(tmp_path, fake):
    bank = tiny_bank_cfg(tmp_path / "bank.jsonl", n_states=12, base_seed=11, grid_sizes=[[4, 4], [5, 5]],
                         max_branching_factor=3)
    if not (tmp_path / "bank.jsonl").exists():
        write_state_bank(bank, *generate_state_bank(bank))
    cfg = ExperimentConfig.from_dict(json.loads(json.dumps({
        "name": f"fc_{fake.get('behavior')}", "state_bank": bank.to_dict(), "serializers": ["natural_language_yup_legal"],
        "prompt_template": "brief_reasoning_final/v1", "parser": "final_line/v1", "samples_per_cell": 4, "seed": 2,
        "generation": {"temperature": 0.7, "top_p": 0.95, "max_tokens": 64},
        "fake_models": [{"model_id": "fake", "provider": "fake", "model": "x", "fake": fake}],
        "output_dir": str(tmp_path / "runs"), "analysis": {"bootstrap_samples": 300, "permutation_samples": 5},
    })))
    s = run_experiment(cfg, provider_mode="fake", log=QUIET)
    analyze_run(s.run_dir)
    return s.run_dir


def test_gate_passes_for_oracle_and_fails_for_constant(tmp_path):
    good = _run(tmp_path, {"behavior": "oracle", "prompt_template": "brief_reasoning_final/v1",
                           "answer_format": "final_line"})
    text, res = evaluate_final_gate(good, GATE)
    assert res["passed"] is True and res["gate_sha256_matches_recorded"] is True
    assert "reference only, not gated" in text
    bad = _run(tmp_path, {"behavior": "constant", "output": "FINAL: E"})
    res2 = evaluate_final_gate(bad, GATE)[1]
    assert res2["passed"] is False
    assert not res2["checks"]["6. CI low(tracking index T) > 0"]


def test_gate_file_hash_is_recorded():
    import hashlib
    from pathlib import Path

    recorded = Path(GATE).with_suffix(".sha256").read_text().split()[0]
    assert hashlib.sha256(Path(GATE).read_bytes()).hexdigest() == recorded
