"""Deterministic fake provider for tests and pipeline smoke runs.

Outputs depend only on ``(behavior config, prompt, seed)``. They are not
evidence about any real model.

Behaviors (``fake.behavior``):

* ``constant``: always returns ``fake.output`` verbatim (may be malformed);
* ``uniform``: uniform over action labels (valid or not);
* ``oracle``: decodes the state from the prompt and returns an optimal action
  (uniformly among ties), except with probability ``epsilon`` it returns a
  uniform random label. ``epsilon`` may be a number or a mapping
  ``{serializer_id: eps, "default": eps}`` to simulate serializer sensitivity.

Common options: ``malformed_rate`` (return a malformed answer) and
``error_rate`` (simulate a transport error).
"""

from __future__ import annotations

import hashlib
import random
from typing import Any

from state_interface.config import ModelSpec
from state_interface.models.base import GenerationResult, ModelProvider
from state_interface.optimal_actions import compute_ground_truth
from state_interface.prompts import DEFAULT_TEMPLATE_ID, extract_state_block
from state_interface.renderers import (
    CALIBRATION_SERIALIZERS,
    MECHANISM_SERIALIZERS_V1,
    PRIMARY_SERIALIZERS_V2,
    DecodeError,
    all_renderers,
    get_renderer,
)
from state_interface.state import ACTIONS, InvalidStateError, facts_to_state

MALFORMED_OUTPUTS = ("I would move north.", "", "N or E", "**N**", "Action: S", "move west")
_BEHAVIORS = {"constant", "uniform", "oracle"}


class FakeProvider(ModelProvider):
    provider_name = "fake"

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__(spec)
        cfg = dict(spec.fake)
        self.behavior = cfg.pop("behavior", "oracle")
        if self.behavior not in _BEHAVIORS:
            raise ValueError(f"unknown fake behavior {self.behavior!r}")
        self.output = cfg.pop("output", "N")
        self.epsilon = cfg.pop("epsilon", 0.0)
        self.malformed_rate = float(cfg.pop("malformed_rate", 0.0))
        self.error_rate = float(cfg.pop("error_rate", 0.0))
        self.template_id = cfg.pop("prompt_template", DEFAULT_TEMPLATE_ID)
        self.answer_format = cfg.pop("answer_format", "label")  # "label" | "final_line" | "legal_line"
        if cfg:
            raise ValueError(f"unknown fake options {sorted(cfg)}")
        self.calls = 0

    def preflight(self) -> dict[str, Any]:
        return {"fake_behavior": self.behavior}

    def _rng(self, prompt: str, seed: int | None) -> random.Random:
        key = f"{self.spec.model_id}|{seed}|{prompt}".encode()
        return random.Random(int(hashlib.sha256(key).hexdigest()[:16], 16))

    def _epsilon_for(self, serializer_id: str) -> float:
        if isinstance(self.epsilon, dict):
            return float(self.epsilon.get(serializer_id, self.epsilon.get("default", 0.0)))
        return float(self.epsilon)

    def _decode_state(self, prompt: str):
        block = extract_state_block(prompt, self.template_id)
        for r in all_renderers() + [get_renderer(s) for s in CALIBRATION_SERIALIZERS + PRIMARY_SERIALIZERS_V2 + MECHANISM_SERIALIZERS_V1]:
            try:
                return r.serializer_id, facts_to_state(f for f in r.decode(block) if f[0] != "legal_action")
            except (DecodeError, InvalidStateError):
                continue
        return None, None

    def _legal_line(self, prompt: str, rng: random.Random) -> str:
        sid, state = self._decode_state(prompt)
        if state is None:
            return "unable to read state"
        legal = set(compute_ground_truth(state).valid_actions)
        if rng.random() < self._epsilon_for(sid):
            legal ^= {rng.choice(ACTIONS)}  # flip one action's membership
        return "Fake check of each neighbour.\nLEGAL: " + ", ".join(a for a in ACTIONS if a in legal)

    def _oracle(self, prompt: str, rng: random.Random) -> str:
        block = extract_state_block(prompt, self.template_id)
        for r in all_renderers() + [get_renderer(s) for s in CALIBRATION_SERIALIZERS + PRIMARY_SERIALIZERS_V2 + MECHANISM_SERIALIZERS_V1]:
            try:
                state = facts_to_state(f for f in r.decode(block) if f[0] != "legal_action")
            except (DecodeError, InvalidStateError):
                continue
            if rng.random() < self._epsilon_for(r.serializer_id):
                return rng.choice(ACTIONS)
            return rng.choice(compute_ground_truth(state).optimal_actions)
        return "unable to read state"

    def generate(self, prompt: str, seed: int | None) -> GenerationResult:
        self.calls += 1
        rng = self._rng(prompt, seed)
        if rng.random() < self.error_rate:
            return GenerationResult(None, None, error="simulated transport error",
                                    attempts=[{"attempt": 0, "error": "simulated", "latency_ms": 0.0}])
        if rng.random() < self.malformed_rate:
            out = rng.choice(MALFORMED_OUTPUTS)
        elif self.behavior == "constant":
            out = self.output
        elif self.behavior == "uniform":
            out = rng.choice(ACTIONS)
        elif self.answer_format == "legal_line":
            out = self._legal_line(prompt, rng)
        else:
            out = self._oracle(prompt, rng)
        if self.answer_format == "final_line" and out in ACTIONS:
            out = f"Fake reasoning about the grid.\nFINAL: {out}"
        return GenerationResult(out, 0.0, attempts=[{"attempt": 0, "error": None, "latency_ms": 0.0}])
