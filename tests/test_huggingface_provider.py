"""HuggingFaceProvider tests with stub torch/transformers modules.

No real model, torch, or transformers is needed: the provider receives the
stub modules through its constructor.
"""

import contextlib
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest
from helpers import experiment_cfg

from state_interface.config import ConfigError, ModelSpec, load_config
from state_interface.evaluators.matched_state import run_experiment
from state_interface.models.base import ProviderError
from state_interface.models.huggingface import HuggingFaceProvider
from state_interface.results import read_jsonl

GEN = {"temperature": 0.7, "top_p": 0.95, "max_tokens": 4}
EOS = 2
VOCAB = {90: "N", 91: "S", 92: " maybe", 93: "E", EOS: "</s>"}


# ----------------------------------------------------------------- stubs --
class Row(list):
    """Mimics a 1-D tensor: slicing keeps the type, ``tolist()`` exists."""

    def __getitem__(self, i):
        out = super().__getitem__(i)
        return Row(out) if isinstance(i, slice) else out

    def tolist(self):
        return list(self)


class Tensor:
    def __init__(self, rows):
        self.rows = [Row(r) for r in rows]
        self.device = None

    @property
    def shape(self):
        return (len(self.rows), len(self.rows[0]))

    def to(self, device):
        self.device = device
        return self

    def __getitem__(self, i):
        return self.rows[i]


class GenConfig:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def to_dict(self):
        return dict(self.__dict__)


class Tokenizer:
    def __init__(self, chat_template):
        self.chat_template = chat_template
        self.name_or_path = "stub/tok"
        self.bos_token, self.eos_token = "<s>", "</s>"
        self.eos_token_id, self.pad_token_id = EOS, None
        self.calls = []

    def __len__(self):
        return 100

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kw):
        self.calls.append(("template", messages, tokenize, add_generation_prompt, kw))
        return f"<s><user>{messages[0]['content']}</user><assistant>"

    def __call__(self, text, return_tensors, add_special_tokens):
        self.calls.append(("encode", text, return_tensors, add_special_tokens))
        ids = ([1] if add_special_tokens else []) + [10 + (ord(c) % 50) for c in text]
        return {"input_ids": Tensor([ids]), "attention_mask": Tensor([[1] * len(ids)])}

    def decode(self, ids, skip_special_tokens):
        return "".join(VOCAB[i] for i in ids if not (skip_special_tokens and i == EOS))


class Model:
    def __init__(self, continuation):
        self.continuation = continuation
        self.generation_config = GenConfig(eos_token_id=[EOS, 3], pad_token_id=None, bos_token_id=1,
                                           repetition_penalty=1.05, top_k=20, temperature=0.6)
        self.device = "cuda:0"
        self.dtype = "torch.bfloat16"
        self.config = SimpleNamespace(quantization_config=GenConfig(load_in_4bit=True))
        self.generate_calls = []

    def eval(self):
        return self

    def num_parameters(self):
        return 8_000_000_000

    def generate(self, input_ids, attention_mask, generation_config):
        self.generate_calls.append(generation_config)
        if self.continuation == "oom":
            raise RuntimeError("CUDA out of memory")
        return Tensor([input_ids.rows[0] + list(self.continuation)])


def make_stubs(chat_template="{{ messages }}", continuation=(90, EOS), tf_version="5.17.0"):
    log = SimpleNamespace(model_loads=[], seeds=[], configs=0)

    def model_from_pretrained(path, **kw):
        log.model_loads.append((path, kw))
        log.model = Model(continuation)
        return log.model

    def config_from_pretrained(path, **kw):
        log.configs += 1
        if path == "missing/model":
            raise OSError("not found in local cache")
        return SimpleNamespace(model_type="llama", architectures=["LlamaForCausalLM"], _commit_hash="abc123",
                               to_json_string=lambda use_diff: '{"model_type": "llama"}')

    tokenizer = Tokenizer(chat_template)
    transformers = SimpleNamespace(
        __version__=tf_version,
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda path, **kw: tokenizer),
        AutoConfig=SimpleNamespace(from_pretrained=config_from_pretrained),
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=model_from_pretrained),
        BitsAndBytesConfig=lambda **kw: GenConfig(**kw),
        GenerationConfig=GenConfig,
        set_seed=log.seeds.append,
    )
    cuda = SimpleNamespace(
        is_available=lambda: True,
        get_device_properties=lambda i: SimpleNamespace(total_memory=16 * 2**30),
        get_device_name=lambda i: "Stub RTX",
        get_device_capability=lambda i: (12, 0),
        device_count=lambda: 1,
        memory_allocated=lambda: 6 * 2**30,
        empty_cache=lambda: None,
    )
    torch = SimpleNamespace(__version__="2.11.0", cuda=cuda, version=SimpleNamespace(cuda="12.8"),
                            bfloat16="torch.bfloat16", float16="torch.float16", float32="torch.float32",
                            inference_mode=contextlib.nullcontext)
    log.tokenizer = tokenizer
    return torch, transformers, log


def hf_spec(model="stub/model", generation=None, **hf):
    d = {"model_id": "hf-test", "provider": "huggingface", "model": model,
         "hf": {"quantization": "bnb_4bit", **hf}}
    if generation:
        d["generation"] = generation
    return ModelSpec.from_dict(d, GEN)


def provider(spec=None, **stub_kw):
    torch, tf, log = make_stubs(**stub_kw)
    return HuggingFaceProvider(spec or hf_spec(), torch_module=torch, transformers_module=tf), log


# ----------------------------------------------------------------- tests --
def test_preflight_resolves_without_loading_weights():
    p, log = provider()
    meta = p.preflight()
    assert log.model_loads == []
    assert meta["requested_model"] == "stub/model"
    assert meta["config_commit_hash"] == "abc123"
    assert meta["prompt_format"] == "chat_template"
    assert meta["tokenizer"]["has_chat_template"] and meta["tokenizer"]["chat_template_sha256"]
    assert meta["torch_version"] == "2.11.0" and meta["transformers_version"] == "5.17.0"
    assert meta["gpu"]["name"] == "Stub RTX" and meta["torch_cuda_version"] == "12.8"
    assert meta["hf_settings"]["quantization"] == "bnb_4bit"


def test_missing_local_model_is_a_clear_provider_error():
    p, _ = provider(hf_spec(model="missing/model"))
    with pytest.raises(ProviderError, match="not available locally"):
        p.preflight()


def test_chat_template_policies():
    p, _ = provider(chat_template=None)  # default policy: require
    with pytest.raises(ProviderError, match="no chat template"):
        p.preflight()
    p, _ = provider(hf_spec(chat_template="auto"), chat_template=None)
    assert p.preflight()["prompt_format"] == "raw"
    p, _ = provider(hf_spec(chat_template="never"))  # template exists but is deliberately unused
    assert p.preflight()["prompt_format"] == "raw"


def test_model_loads_once_and_reloads_only_after_close():
    p, log = provider()
    p.preflight()
    for seed in range(5):
        p.generate("PROMPT", seed)
    assert len(log.model_loads) == 1
    p.close()
    assert p.model is None
    p.generate("PROMPT", 9)
    assert len(log.model_loads) == 2


@pytest.mark.parametrize("tf_version,kw", [("5.17.0", "dtype"), ("4.57.1", "dtype"), ("4.44.0", "torch_dtype")])
def test_load_kwargs(tf_version, kw):
    spec = hf_spec(revision="deadbeef", attn_implementation="sdpa")
    p, log = provider(spec, tf_version=tf_version)
    p.generate("PROMPT", 1)
    path, kwargs = log.model_loads[0]
    assert path == "stub/model"
    assert kwargs[kw] == "torch.bfloat16"
    assert kwargs["device_map"] == "cuda" and kwargs["revision"] == "deadbeef"
    assert kwargs["local_files_only"] is True and kwargs["trust_remote_code"] is False
    assert kwargs["attn_implementation"] == "sdpa"
    q = kwargs["quantization_config"].to_dict()
    assert q == {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": "torch.bfloat16",
                 "bnb_4bit_use_double_quant": True}


def test_8bit_and_unquantized_and_auto_dtype():
    p, log = provider(hf_spec(quantization="bnb_8bit"))
    p.generate("P", 1)
    assert log.model_loads[0][1]["quantization_config"].to_dict() == {"load_in_8bit": True}
    p, log = provider(hf_spec(quantization=None, dtype="auto"))
    p.generate("P", 1)
    assert "quantization_config" not in log.model_loads[0][1]
    assert log.model_loads[0][1]["dtype"] == "auto"


def test_generation_config_is_explicit_and_model_defaults_do_not_leak():
    p, log = provider()
    p.generate("P", 1)
    gc = log.model.generate_calls[0].to_dict()
    assert gc["do_sample"] is True
    assert gc["temperature"] == 0.7 and gc["top_p"] == 0.95 and gc["max_new_tokens"] == 4
    assert gc["top_k"] == 0                       # model card says 20: not applied
    assert gc["repetition_penalty"] == 1.0        # model card says 1.05: not applied
    assert gc["eos_token_id"] == [EOS, 3] and gc["pad_token_id"] == EOS
    assert log.model.generation_config is log.model.generate_calls[0]  # replaced on the model too
    meta = p.runtime_metadata()
    assert meta["load"]["model_card_generation_defaults_not_applied"]["repetition_penalty"] == 1.05
    assert meta["load"]["effective_generation_kwargs"] == gc
    assert p.request_settings()["effective_generation_kwargs"] == gc


def test_explicit_top_k_and_greedy():
    p, log = provider(hf_spec(generation={"top_k": 40}))
    p.generate("P", 1)
    assert log.model.generate_calls[0].top_k == 40
    p, log = provider(hf_spec(generation={"temperature": 0.0}))
    p.generate("P", 1)
    assert log.model.generate_calls[0].do_sample is False


def test_prompt_sent_as_single_user_message_via_chat_template():
    p, log = provider(hf_spec(chat_template_kwargs={"enable_thinking": False}))
    res = p.generate("THE PROMPT", 3)
    template_calls = [c for c in log.tokenizer.calls if c[0] == "template"]
    assert template_calls == [("template", [{"role": "user", "content": "THE PROMPT"}], False, True,
                               {"enable_thinking": False})]
    encode = [c for c in log.tokenizer.calls if c[0] == "encode"][0]
    assert encode[1] == "<s><user>THE PROMPT</user><assistant>"
    assert encode[3] is False  # template already contains BOS
    assert res.metadata["prompt_format"] == "chat_template"


def test_raw_prompt_mode_adds_special_tokens():
    p, log = provider(hf_spec(chat_template="never"))
    p.generate("RAW", 3)
    encode = [c for c in log.tokenizer.calls if c[0] == "encode"][0]
    assert encode[1] == "RAW" and encode[3] is True


def test_decodes_only_new_tokens_and_records_stop_reason():
    p, _ = provider(continuation=(90, EOS))
    res = p.generate("PROMPT TEXT", 1)
    assert res.raw_output == "N"          # no prompt text, no special tokens
    assert res.metadata["new_token_ids"] == [90, EOS]
    assert res.metadata["new_tokens"] == 2 and res.metadata["stop_reason"] == "eos"
    assert res.metadata["input_tokens"] == len("<s><user>PROMPT TEXT</user><assistant>")
    assert res.error is None and res.latency_ms is not None

    p, _ = provider(continuation=(90, 92, 92, 92))
    res = p.generate("PROMPT", 1)
    assert res.raw_output == "N maybe maybe maybe"
    assert res.metadata["stop_reason"] == "length"


def test_per_generation_seed():
    p, log = provider()
    for s in (11, 12, 11):
        p.generate("P", s)
    assert log.seeds == [11, 12, 11]


def test_runtime_error_becomes_error_result_not_output():
    p, _ = provider(continuation="oom")
    res = p.generate("P", 1)
    assert res.raw_output is None and "out of memory" in res.error


def test_end_to_end_with_stub_hf_provider_and_strict_parser(tmp_path):
    cfg = experiment_cfg(tmp_path, n_states=2, samples=2, models=[
        {"model_id": "hf-stub", "provider": "huggingface", "model": "stub/model", "hf": {"quantization": "bnb_4bit"}}
    ])
    stubs = {}

    def factory(spec, _ollama):
        torch, tf, log = make_stubs(continuation=(90, 92, EOS))  # "N maybe": must NOT parse
        stubs["log"] = log
        return HuggingFaceProvider(spec, torch_module=torch, transformers_module=tf)

    s = run_experiment(cfg, provider_mode="hf", log=lambda *_: None, provider_factory=factory)
    recs = list(read_jsonl(s.run_dir / "generations.jsonl"))
    assert len(recs) == 2 * 4 * 2 and len(stubs["log"].model_loads) == 1
    for r in recs:
        assert r["provider"] == "huggingface" and r["raw_output"] == "N maybe"
        assert r["parse_ok"] is False and r["parsed_action"] is None and r["lenient_action"] is None
        assert r["provider_metadata"]["new_token_ids"] == [90, 92, EOS]
        assert r["request_settings"]["effective_generation_kwargs"]["repetition_penalty"] == 1.0
    session = list(read_jsonl(s.run_dir / "sessions.jsonl"))[0]
    rt = session["provider_runtime"]["hf-stub"]
    assert rt["load_count"] == 1 and rt["load"]["dtype"] == "torch.bfloat16"
    assert rt["load_fingerprint"] == recs[0]["provider_metadata"]["load_fingerprint"]
    conf = json.loads((s.run_dir / "config.json").read_text())
    assert conf["identity"]["models"][0]["hf"]["quantization"] == "bnb_4bit"


def test_models_are_closed_between_models(tmp_path):
    cfg = experiment_cfg(tmp_path, n_states=1, samples=1, models=[
        {"model_id": "m1", "provider": "huggingface", "model": "stub/a"},
        {"model_id": "m2", "provider": "huggingface", "model": "stub/b"},
    ])
    events = []

    class Tracking(HuggingFaceProvider):
        def _ensure_loaded(self):
            if self.model is None:
                events.append(("load", self.model_id))
            super()._ensure_loaded()

        def close(self):
            if self.model is not None:
                events.append(("close", self.model_id))
            super().close()

    def factory(spec, _o):
        torch, tf, _ = make_stubs()
        return Tracking(spec, torch_module=torch, transformers_module=tf)

    run_experiment(cfg, provider_mode="hf", log=lambda *_: None, provider_factory=factory)
    assert events == [("load", "m1"), ("close", "m1"), ("load", "m2"), ("close", "m2")]


# ------------------------------------------------------------ config ----
def test_hf_config_validation():
    with pytest.raises(ConfigError, match="only apply"):
        ModelSpec.from_dict({"model_id": "x", "provider": "ollama", "model": "m", "hf": {}}, GEN)
    with pytest.raises(ConfigError, match="Ollama-only"):
        ModelSpec.from_dict({"model_id": "x", "provider": "huggingface", "model": "m", "options": {"a": 1}}, GEN)
    for bad in ({"dtype": "int3"}, {"quantization": "gptq"}, {"chat_template": "maybe"}, {"unknown": 1}):
        with pytest.raises(ConfigError):
            ModelSpec.from_dict({"model_id": "x", "provider": "huggingface", "model": "m", "hf": bad}, GEN)
    spec = ModelSpec.from_dict({"model_id": "x", "provider": "huggingface", "model": "/local/dir"}, GEN)
    assert spec.hf.local_files_only is True and spec.hf.chat_template == "require"
    assert "hf" not in ModelSpec.from_dict({"model_id": "o", "provider": "ollama", "model": "m"}, GEN).to_dict()


def test_repo_hf_configs():
    poc = load_config("configs/state_interface_poc.json")
    hf_models = [m for m in poc.models if m.provider == "huggingface"]
    assert len(hf_models) == 2
    assert all(m.hf.quantization == "bnb_4bit" and m.hf.chat_template == "require" for m in hf_models)
    smoke = load_config("configs/state_interface_hf_smoke.json")
    (m,) = smoke.models
    assert m.provider == "huggingface" and m.hf.revision and m.hf.chat_template == "never"
    assert smoke.state_bank == load_config("configs/state_interface_smoke.json").state_bank


def test_core_package_never_imports_torch():
    code = ("import sys, state_interface.cli, state_interface.models, state_interface.models.huggingface; "
            "assert 'torch' not in sys.modules and 'transformers' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_missing_torch_gives_install_hint():
    try:
        import torch  # noqa: F401
        pytest.skip("torch is installed in this environment")
    except ImportError:
        pass
    p = HuggingFaceProvider(hf_spec())
    with pytest.raises(ProviderError, match=r"\.\[hf\]"):
        p.preflight()
