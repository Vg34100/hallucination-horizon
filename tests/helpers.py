"""Shared test helpers (importable because pytest puts tests/ on sys.path)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from state_interface.config import ExperimentConfig, StateBankConfig
from state_interface.state import CanonicalGridState
from state_interface.state_bank import generate_state_bank, write_state_bank

# A hand-checkable 4x3 state:
#
#   y\x 0 1 2 3
#   0   . . # G
#   1   A . # .
#   2   . . . .
#
# Agent (0,1), goal (3,0), walls (2,0), (2,1).
HAND_STATE = CanonicalGridState(width=4, height=3, agent=(0, 1), goal=(3, 0), walls=((2, 1), (2, 0)))


def tiny_bank_cfg(path: Path, n_states: int = 6, base_seed: int = 7, **overrides: Any) -> StateBankConfig:
    d = {
        "name": "test_bank",
        "path": str(path),
        "n_states": n_states,
        "base_seed": base_seed,
        "grid_sizes": [[5, 5], [4, 6]],
        "wall_densities": [0.2, 0.3],
        "min_distance": 2,
        "min_branching_factor": 2,
        "detour_fraction": 0.5,
    }
    d.update(overrides)
    return StateBankConfig.from_dict(d)


def experiment_cfg(tmp_path: Path, n_states: int = 4, samples: int = 3, fake_models: list | None = None,
                   **overrides: Any) -> ExperimentConfig:
    bank_cfg = tiny_bank_cfg(tmp_path / "bank.jsonl", n_states=n_states)
    records, stats = generate_state_bank(bank_cfg)
    write_state_bank(bank_cfg, records, stats)
    raw = {
        "name": "test_exp",
        "state_bank": bank_cfg.to_dict(),
        "samples_per_cell": samples,
        "seed": 11,
        "generation": {"temperature": 0.7, "top_p": 0.95, "max_tokens": 16},
        "fake_models": fake_models
        or [{"model_id": "fake-a", "provider": "fake", "model": "oracle",
             "fake": {"behavior": "oracle", "epsilon": 0.3, "malformed_rate": 0.1}}],
        "output_dir": str(tmp_path / "runs"),
        "analysis": {"bootstrap_samples": 100, "permutation_samples": 50, "min_samples_for_js": 2},
    }
    raw.update(overrides)
    return ExperimentConfig.from_dict(json.loads(json.dumps(raw)))
