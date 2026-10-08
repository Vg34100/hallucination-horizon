"""Ollama provider (local inference, no paid API).

Uses ``/api/chat`` with the prompt as a single user message, so each model's
own chat template is applied. (The legacy client sent ``raw: true`` to
``/api/generate``, which bypasses the chat template.)

Retries happen only for transport failures (connection errors, timeouts,
HTTP 5xx). Every attempt is logged, and the request payload, including all
sampling settings, is built once and reused unchanged across retries.
"""

from __future__ import annotations

import json
import socket
import time
import urllib.error
import urllib.request
from typing import Any, Callable

from state_interface.config import ModelSpec, OllamaConfig
from state_interface.models.base import GenerationResult, ModelProvider, ProviderError


class TransportError(RuntimeError):
    def __init__(self, message: str, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable


# (method, url, payload or None, timeout_s) -> decoded JSON response
Transport = Callable[[str, str, dict[str, Any] | None, float], dict[str, Any]]


def urllib_transport(method: str, url: str, payload: dict[str, Any] | None, timeout_s: float) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")[:500]
        raise TransportError(f"HTTP {e.code}: {body}", retryable=e.code >= 500) from e
    except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError) as e:
        raise TransportError(f"{type(e).__name__}: {e}", retryable=True) from e
    except json.JSONDecodeError as e:
        raise TransportError(f"invalid JSON response: {e}", retryable=True) from e


def list_models(cfg: OllamaConfig, transport: Transport = urllib_transport) -> list[dict[str, Any]]:
    data = transport("GET", f"{cfg.base_url.rstrip('/')}/api/tags", None, min(cfg.timeout_s, 10.0))
    return list(data.get("models", []))


def _normalise_tag(name: str) -> str:
    return name if ":" in name else f"{name}:latest"


class OllamaProvider(ModelProvider):
    provider_name = "ollama"

    def __init__(
        self,
        spec: ModelSpec,
        cfg: OllamaConfig,
        transport: Transport = urllib_transport,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(spec)
        self.cfg = cfg
        self.transport = transport
        self.sleep = sleep

    def preflight(self) -> dict[str, Any]:
        try:
            models = list_models(self.cfg, self.transport)
        except TransportError as e:
            raise ProviderError(f"cannot reach Ollama at {self.cfg.base_url}: {e}") from e
        wanted = _normalise_tag(self.spec.model)
        for m in models:
            if _normalise_tag(m.get("name", "")) == wanted or _normalise_tag(m.get("model", "")) == wanted:
                return {"ollama_name": m.get("name"), "digest": m.get("digest"), "details": m.get("details"),
                        "size": m.get("size"), "base_url": self.cfg.base_url}
        installed = sorted(m.get("name", "?") for m in models)
        raise ProviderError(
            f"model {self.spec.model!r} is not installed in Ollama at {self.cfg.base_url} "
            f"(installed: {installed}); run `ollama pull {self.spec.model}` or edit the config"
        )

    def build_payload(self, prompt: str, seed: int | None) -> dict[str, Any]:
        g = self.spec.generation
        options: dict[str, Any] = {"temperature": g.temperature, "top_p": g.top_p, "num_predict": g.max_tokens}
        if g.top_k is not None:
            options["top_k"] = g.top_k
        if g.num_ctx is not None:
            options["num_ctx"] = g.num_ctx
        if seed is not None:
            options["seed"] = seed
        overlap = set(options) & set(self.spec.options)
        if overlap:
            raise ValueError(f"model {self.model_id}: options {sorted(overlap)} must be set via 'generation'")
        options.update(self.spec.options)
        payload: dict[str, Any] = {
            "model": self.spec.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": options,
        }
        if self.spec.think is not None:
            payload["think"] = self.spec.think
        if self.cfg.keep_alive is not None:
            payload["keep_alive"] = self.cfg.keep_alive
        return payload

    def generate(self, prompt: str, seed: int | None) -> GenerationResult:
        payload = self.build_payload(prompt, seed)
        frozen = json.dumps(payload, sort_keys=True)
        url = f"{self.cfg.base_url.rstrip('/')}/api/chat"
        attempts: list[dict[str, Any]] = []
        last_error = "no attempt made"
        for attempt in range(self.cfg.max_retries + 1):
            assert json.dumps(payload, sort_keys=True) == frozen, "payload changed between retries"
            t0 = time.perf_counter()
            try:
                data = self.transport("POST", url, payload, self.cfg.timeout_s)
            except TransportError as e:
                elapsed = (time.perf_counter() - t0) * 1000
                last_error = str(e)
                attempts.append({"attempt": attempt, "error": last_error, "latency_ms": round(elapsed, 2)})
                if not e.retryable:
                    break
                if attempt < self.cfg.max_retries:
                    self.sleep(self.cfg.retry_backoff_s * (2**attempt))
                continue
            elapsed = (time.perf_counter() - t0) * 1000
            attempts.append({"attempt": attempt, "error": None, "latency_ms": round(elapsed, 2)})
            if "error" in data:
                return GenerationResult(None, elapsed, error=f"ollama error: {data['error']}", attempts=attempts)
            message = data.get("message") or {}
            return GenerationResult(
                raw_output=message.get("content", ""),
                latency_ms=round(elapsed, 2),
                thinking=message.get("thinking") or None,
                attempts=attempts,
                metadata={k: data.get(k) for k in (
                    "model", "done_reason", "prompt_eval_count", "eval_count", "total_duration",
                    "load_duration", "eval_duration",
                )},
            )
        return GenerationResult(None, None, error=last_error, attempts=attempts)
