"""Model providers."""

from __future__ import annotations

from state_interface.config import ModelSpec, OllamaConfig
from state_interface.models.base import GenerationResult, ModelProvider, ProviderError
from state_interface.models.fake import FakeProvider
from state_interface.models.huggingface import HuggingFaceProvider
from state_interface.models.ollama import OllamaProvider


def make_provider(spec: ModelSpec, ollama_cfg: OllamaConfig) -> ModelProvider:
    if spec.provider == "huggingface":
        return HuggingFaceProvider(spec)
    if spec.provider == "ollama":
        return OllamaProvider(spec, ollama_cfg)
    if spec.provider == "fake":
        return FakeProvider(spec)
    raise ValueError(f"unknown provider {spec.provider!r}")


__all__ = ["GenerationResult", "ModelProvider", "ProviderError", "FakeProvider", "HuggingFaceProvider", "OllamaProvider", "make_provider"]
