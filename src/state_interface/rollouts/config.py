"""Rollout experiment configuration.

A rollout config is an ordinary experiment config (same strict parsing for
the bank, serializers, template, parser, models and sampling) plus a
``rollout`` block. ``samples_per_cell`` is not allowed at the top level: in a
rollout run it is the observation-pool refill size, set from
``rollout.pool_refill``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

from state_interface.config import ConfigError, ExperimentConfig, _clean
from state_interface.parsing import FINAL_LINE_PARSER_ID
from state_interface.rollouts.engine import RULES_VERSION


@dataclass(frozen=True)
class RolloutSettings:
    episodes_per_cell: int
    step_cap_multiplier: int = 2
    step_cap_offset: int = 4
    # Samples generated per refill of an observation pool. 5 with an HF
    # per_row_seeded_batch/v2 batch_size of 5 reproduces the frozen POC v2 decoding path exactly.
    pool_refill: int = 5
    rules: str = RULES_VERSION
    # Optional pre-specified interim look: the first ``interim_states`` start states are a
    # deterministic stratified subset (difficulty class x tie; no RNG, no outcomes), followed by
    # the remaining start states in bank order. None: bank order.
    interim_states: int | None = None

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "RolloutSettings":
        s = cls(**_clean(d, set(cls.__dataclass_fields__), {"episodes_per_cell"}, "rollout"))
        if s.episodes_per_cell < 1 or s.pool_refill < 1:
            raise ConfigError("rollout: episodes_per_cell and pool_refill must be >= 1")
        if s.step_cap_multiplier < 1 or s.step_cap_offset < 0:
            raise ConfigError("rollout: step cap must be at least the shortest-path distance")
        if s.interim_states is not None and s.interim_states < 1:
            raise ConfigError("rollout: interim_states must be >= 1")
        if s.rules != RULES_VERSION:
            raise ConfigError(f"rollout: unknown rules {s.rules!r} (implemented: {RULES_VERSION})")
        return s

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RolloutConfig:
    base: ExperimentConfig
    rollout: RolloutSettings

    @property
    def name(self) -> str:
        return self.base.name

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any], source_path: str | None = None) -> "RolloutConfig":
        raw = dict(raw)
        if "rollout" not in raw:
            raise ConfigError("rollout config needs a 'rollout' block")
        if "samples_per_cell" in raw:
            raise ConfigError("rollout config: samples_per_cell is set by rollout.pool_refill")
        rollout = RolloutSettings.from_dict(raw.pop("rollout"))
        raw["samples_per_cell"] = rollout.pool_refill
        base = ExperimentConfig.from_dict(raw, source_path=source_path)
        if base.task != "next_action":
            raise ConfigError("rollouts need task next_action")
        if base.parser != FINAL_LINE_PARSER_ID and base.prompt_template.startswith("brief_reasoning"):
            raise ConfigError("reasoning templates need parser final_line/v1")
        if base.state_subset is not None:
            raise ConfigError("rollout configs select start states with max_states only")
        return cls(base, rollout)


def load_rollout_config(path: str | Path) -> RolloutConfig:
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        return RolloutConfig.from_dict(json.load(f), source_path=str(path))
