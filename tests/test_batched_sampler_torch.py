"""Real-torch checks of the per-row seeded batch sampler on a tiny, randomly
initialised Qwen2 model built locally from a config (nothing is downloaded).

Skipped when torch/transformers are not installed. The file also runs as a
plain script in an environment without pytest:
    PYTHONPATH=src python tests/test_batched_sampler_torch.py
"""

from __future__ import annotations

try:
    import pytest

    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
except ImportError:  # running as a script without pytest
    import torch
    import transformers

from state_interface.config import ModelSpec
from state_interface.models.huggingface import HuggingFaceProvider

VOCAB = 64


class TinyTokenizer:
    chat_template = None
    name_or_path = "tiny"
    bos_token, eos_token = "<s>", "</s>"
    eos_token_id, pad_token_id = 1, None

    def __len__(self):
        return VOCAB

    def __call__(self, text, return_tensors, add_special_tokens):
        ids = ([0] if add_special_tokens else []) + [2 + (ord(c) % (VOCAB - 2)) for c in text]
        t = torch.tensor([ids])
        return {"input_ids": t, "attention_mask": torch.ones_like(t)}

    def decode(self, ids, skip_special_tokens):
        return " ".join(str(int(i)) for i in ids)


_MODEL = None


def tiny_model():
    global _MODEL
    if _MODEL is None:
        torch.manual_seed(0)
        cfg = transformers.Qwen2Config(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                       num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
        _MODEL = transformers.Qwen2ForCausalLM(cfg).eval()
        _MODEL.generation_config.eos_token_id = 1
    return _MODEL


def provider(sampler: str, batch_size: int = 1, max_tokens: int = 12, eos=None) -> HuggingFaceProvider:
    spec = ModelSpec.from_dict({
        "model_id": "tiny", "provider": "huggingface", "model": "tiny",
        "generation": {"temperature": 0.7, "top_p": 0.95, "max_tokens": max_tokens},
        "hf": {"chat_template": "never", "device_map": "cpu", "dtype": "float32", "sampler": sampler,
               "batch_size": batch_size},
    }, {})
    p = HuggingFaceProvider(spec, torch_module=torch, transformers_module=transformers)
    model = tiny_model()
    p.tokenizer = TinyTokenizer()
    p.use_chat_template = False
    p.model = model
    if eos is not None:
        model.generation_config.eos_token_id = eos
    p.generation_config, p.generation_kwargs = p.build_generation_config(model.generation_config)
    model.generation_config = p.generation_config
    return p


PROMPT = "agent at (1, 2); goal at (3, 0)"
SEEDS = [11, 222, 3333, 44444, 555555]


def test_batch_of_one_matches_hf_generate_exactly():
    seq = provider("hf_generate")
    row = provider("per_row_seeded_batch/v2", batch_size=1)
    for s in SEEDS:
        a = seq.generate(PROMPT, s).metadata["new_token_ids"]
        b = row.generate_batch(PROMPT, [s])[0].metadata["new_token_ids"]
        assert a == b, (s, a, b)


def test_rows_depend_only_on_their_own_seed():
    p = provider("per_row_seeded_batch/v2", batch_size=5)
    fwd = {s: r.metadata["new_token_ids"] for s, r in zip(SEEDS, p.generate_batch(PROMPT, SEEDS))}
    rev = {s: r.metadata["new_token_ids"] for s, r in zip(SEEDS[::-1], p.generate_batch(PROMPT, SEEDS[::-1]))}
    assert fwd == rev
    single = {s: p.generate_batch(PROMPT, [s])[0].metadata["new_token_ids"] for s in SEEDS}
    assert fwd == single
    assert len({tuple(v) for v in fwd.values()}) > 1  # different seeds give different samples
    again = {s: r.metadata["new_token_ids"] for s, r in zip(SEEDS, p.generate_batch(PROMPT, SEEDS))}
    assert again == fwd  # deterministic


def test_partial_groups_are_padded_to_the_fixed_batch_size():
    p = provider("per_row_seeded_batch/v2", batch_size=5)
    full = p.generate_batch(PROMPT, SEEDS)
    part = p.generate_batch(PROMPT, SEEDS[:3])
    assert len(part) == 3
    assert [r.metadata["new_token_ids"] for r in part] == [r.metadata["new_token_ids"] for r in full[:3]]
    assert all(r.metadata["batch_size"] == 5 and r.metadata["batch_real_rows"] == 3 for r in part)
    try:
        p.generate_batch(PROMPT, SEEDS + [7])
        raise AssertionError("more seeds than batch_size must be rejected")
    except ValueError:
        pass


def test_finished_rows_stay_in_batch_without_changing_other_rows():
    eos = list(range(2, 40, 3))  # many end tokens: rows finish at different steps
    p = provider("per_row_seeded_batch/v2", batch_size=5, max_tokens=30, eos=eos)
    seq = provider("hf_generate", max_tokens=30, eos=eos)
    batch = p.generate_batch(PROMPT, SEEDS)
    lengths = [r.metadata["new_tokens"] for r in batch]
    assert len(set(lengths)) > 1, lengths
    for s, r in zip(SEEDS, batch):
        assert r.metadata["new_token_ids"] == seq.generate(PROMPT, s).metadata["new_token_ids"]
        assert r.metadata["stop_reason"] in ("eos", "length")
    tiny_model().generation_config.eos_token_id = 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
