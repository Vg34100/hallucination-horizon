"""Model provider interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar

from state_interface.config import ModelSpec


class ProviderError(RuntimeError):
    """Provider unusable (e.g. model not installed). Raised before a run starts."""


@dataclass
class GenerationResult:
    """Outcome of one generation request.

    ``error`` is set only for transport/provider failures (after retries). A
    returned-but-unusable answer is *not* an error: it is a model output that
    the parser will record as a parse failure.
    """

    raw_output: str | None
    latency_ms: float | None
    error: str | None = None
    thinking: str | None = None
    attempts: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class ModelProvider(ABC):
    provider_name: ClassVar[str]

    def __init__(self, spec: ModelSpec) -> None:
        self.spec = spec

    @property
    def model_id(self) -> str:
        return self.spec.model_id

    def preflight(self) -> dict[str, Any]:
        """Cheap usability check (must not load model weights); return
        metadata worth recording."""
        return {}

    def runtime_metadata(self) -> dict[str, Any]:
        """Metadata known only after use (e.g. resolved weights, device)."""
        return {}

    def close(self) -> None:
        """Release resources (e.g. GPU memory) once this model's cells are done."""

    def request_settings(self) -> dict[str, Any]:
        """Everything that controls sampling, as sent/recorded per generation."""
        return {
            "generation": self.spec.generation.to_dict(),
            "options": dict(self.spec.options),
            "think": self.spec.think,
        }

    @abstractmethod
    def generate(self, prompt: str, seed: int | None) -> GenerationResult: ...

    def max_batch_size(self) -> int:
        """How many repeated samples of ONE prompt this provider can generate together."""
        return 1

    def generate_batch(self, prompt: str, seeds: list[int | None]) -> list[GenerationResult]:
        """Repeated independent samples of one prompt, one per seed (default: sequential)."""
        return [self.generate(prompt, s) for s in seeds]
