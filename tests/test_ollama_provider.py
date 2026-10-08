"""Ollama provider tests with an injected transport (no network)."""

import pytest

from state_interface.config import ModelSpec, OllamaConfig
from state_interface.models.base import ProviderError
from state_interface.models.ollama import OllamaProvider, TransportError, list_models

GEN = {"temperature": 0.7, "top_p": 0.9, "max_tokens": 16}


def spec(**kw):
    d = {"model_id": "m", "provider": "ollama", "model": "llama3.2:3b"}
    d.update(kw)
    return ModelSpec.from_dict(d, GEN)


class Transport:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, method, url, payload, timeout):
        self.calls.append((method, url, payload, timeout))
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def test_default_endpoint_is_localhost():
    assert OllamaConfig().base_url == "http://localhost:11434"


def test_payload_contains_all_settings_and_seed():
    t = Transport([{"message": {"content": "N"}, "done_reason": "stop", "eval_count": 1}])
    p = OllamaProvider(spec(options={"repeat_penalty": 1.0}, think=False, generation={"top_k": 40}),
                       OllamaConfig(base_url="http://h:1"), transport=t)
    res = p.generate("PROMPT", seed=123)
    method, url, payload, _ = t.calls[0]
    assert method == "POST" and url == "http://h:1/api/chat"
    assert payload["model"] == "llama3.2:3b"
    assert payload["messages"] == [{"role": "user", "content": "PROMPT"}]
    assert payload["stream"] is False and payload["think"] is False
    assert payload["options"] == {"temperature": 0.7, "top_p": 0.9, "num_predict": 16, "top_k": 40,
                                  "seed": 123, "repeat_penalty": 1.0}
    assert res.raw_output == "N" and res.error is None
    assert res.metadata["done_reason"] == "stop"


def test_options_cannot_override_generation_settings():
    p = OllamaProvider(spec(options={"temperature": 0.0}), OllamaConfig(), transport=Transport([]))
    with pytest.raises(ValueError):
        p.build_payload("x", 1)


def test_retries_are_logged_and_do_not_change_settings():
    ok = {"message": {"content": "E"}}
    t = Transport([TransportError("timeout", retryable=True), TransportError("HTTP 503", retryable=True), ok])
    sleeps = []
    p = OllamaProvider(spec(), OllamaConfig(max_retries=2, retry_backoff_s=1.0), transport=t, sleep=sleeps.append)
    res = p.generate("P", seed=5)
    assert res.raw_output == "E" and res.error is None
    assert [a["error"] for a in res.attempts] == ["timeout", "HTTP 503", None]
    assert sleeps == [1.0, 2.0]
    payloads = [c[2] for c in t.calls]
    assert payloads[0] == payloads[1] == payloads[2]


def test_exhausted_retries_return_error_not_output():
    t = Transport([TransportError("down", retryable=True)] * 3)
    p = OllamaProvider(spec(), OllamaConfig(max_retries=2), transport=t, sleep=lambda s: None)
    res = p.generate("P", seed=1)
    assert res.raw_output is None and res.error == "down" and len(res.attempts) == 3


def test_non_retryable_error_stops_immediately():
    t = Transport([TransportError("HTTP 404: model not found", retryable=False)])
    p = OllamaProvider(spec(), OllamaConfig(max_retries=5), transport=t, sleep=lambda s: None)
    res = p.generate("P", seed=1)
    assert res.error.startswith("HTTP 404") and len(t.calls) == 1


def test_thinking_is_kept_separate_from_content():
    t = Transport([{"message": {"content": "", "thinking": "Let me think... N"}}])
    res = OllamaProvider(spec(), OllamaConfig(), transport=t).generate("P", seed=1)
    assert res.raw_output == "" and res.thinking == "Let me think... N"


def test_preflight_checks_installed_models():
    tags = {"models": [{"name": "llama3.2:3b", "digest": "abc", "details": {"family": "llama"}}]}
    p = OllamaProvider(spec(), OllamaConfig(), transport=Transport([tags]))
    assert p.preflight()["digest"] == "abc"
    p2 = OllamaProvider(spec(model="qwen2.5:7b"), OllamaConfig(), transport=Transport([tags]))
    with pytest.raises(ProviderError, match="not installed"):
        p2.preflight()
    p3 = OllamaProvider(spec(), OllamaConfig(), transport=Transport([TransportError("refused", True)]))
    with pytest.raises(ProviderError, match="cannot reach"):
        p3.preflight()


def test_untagged_model_name_matches_latest():
    tags = {"models": [{"name": "mistral:latest", "digest": "d"}]}
    p = OllamaProvider(spec(model="mistral"), OllamaConfig(), transport=Transport([tags]))
    assert p.preflight()["digest"] == "d"


def test_list_models():
    t = Transport([{"models": [{"name": "a"}]}])
    assert list_models(OllamaConfig(base_url="http://x:2/"), t) == [{"name": "a"}]
    assert t.calls[0][1] == "http://x:2/api/tags"
