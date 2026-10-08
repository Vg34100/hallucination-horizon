"""Hugging Face Transformers provider (local inference, no paid API).

This is the preferred real backend for the POC. ``torch`` and
``transformers`` are imported lazily, so the rest of the package and the
test suite never need them.

Design points:

* ``spec.model`` is a hub repo id or a local model/checkpoint directory. By
  default ``hf.local_files_only`` is true, so nothing is ever downloaded
  implicitly.
* ``preflight()`` resolves the config and tokenizer only. Weights load
  lazily, once, on the first ``generate()``, and are released by ``close()``.
  The evaluator closes each model before the next one loads, so two 8B models
  never share the GPU.
* The experiment prompt is sent as a single user message through the
  tokenizer's chat template (mirroring Ollama ``/api/chat``). A tokenizer
  without a template is an error unless ``hf.chat_template`` is ``auto`` or
  ``never``.
* Sampling is fully specified by the experiment config. ``generate()`` fills
  any unset field from the *model's* ``generation_config`` (e.g. a model card's
  ``repetition_penalty``). So every sampling field is set explicitly, and the
  model's generation config is replaced by the experiment's. The original
  model defaults are recorded as metadata but not applied.
* Only newly generated tokens are decoded. There is no constrained decoding:
  parse compliance is measured, not forced.
"""

from __future__ import annotations

import gc
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path
from typing import Any

from state_interface.config import ModelSpec
from state_interface.models.base import GenerationResult, ModelProvider, ProviderError


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _jsonable(obj: Any) -> Any:
    return json.loads(json.dumps(obj, default=str))


class HuggingFaceProvider(ModelProvider):
    provider_name = "huggingface"

    def __init__(self, spec: ModelSpec, torch_module: Any = None, transformers_module: Any = None) -> None:
        super().__init__(spec)
        if spec.hf is None:
            raise ValueError(f"model {spec.model_id}: missing hf settings")
        if spec.generation.num_ctx is not None:
            raise ValueError(f"model {spec.model_id}: generation.num_ctx is Ollama-only")
        self.hf = spec.hf
        self._torch = torch_module
        self._tf = transformers_module
        self.tokenizer: Any = None
        self.model: Any = None
        self.generation_config: Any = None
        self.generation_kwargs: dict[str, Any] = {}
        self.use_chat_template: bool | None = None
        self.load_count = 0
        self.load_fingerprint: str | None = None
        self._preflight_meta: dict[str, Any] = {}
        self._load_meta: dict[str, Any] = {}

    # ------------------------------------------------------------ helpers --
    def _modules(self) -> tuple[Any, Any]:
        if self._torch is None or self._tf is None:
            try:
                import torch  # noqa: PLC0415
                import transformers  # noqa: PLC0415
            except ImportError as e:
                raise ProviderError(
                    "the huggingface provider needs torch and transformers: run in your existing "
                    "PyTorch environment or `pip install -e '.[hf]'`"
                ) from e
            self._torch = self._torch or torch
            self._tf = self._tf or transformers
        return self._torch, self._tf

    def _hub_kwargs(self) -> dict[str, Any]:
        return {
            "revision": self.hf.revision,
            "local_files_only": self.hf.local_files_only,
            "trust_remote_code": self.hf.trust_remote_code,
        }

    def _dtype_kwarg(self) -> str:
        """transformers >= 4.56 renamed ``torch_dtype`` to ``dtype``."""
        _, tf = self._modules()
        try:
            major, minor = (int(p) for p in tf.__version__.split(".")[:2])
        except ValueError:
            return "dtype"
        return "dtype" if (major, minor) >= (4, 56) else "torch_dtype"

    def _resolve_snapshot(self) -> str | None:
        if Path(self.spec.model).is_dir():
            return str(Path(self.spec.model).resolve())
        try:
            # The cached config.json lives in the snapshot directory. (snapshot_download
            # rejects snapshots without README/LICENSE even when all model files exist.)
            from huggingface_hub import try_to_load_from_cache  # noqa: PLC0415

            path = try_to_load_from_cache(self.spec.model, "config.json", revision=self.hf.revision)
            return str(Path(path).parent) if isinstance(path, str) else None
        except Exception:  # noqa: BLE001 - best-effort metadata only
            return None

    def _environment(self) -> dict[str, Any]:
        torch, tf = self._modules()
        env: dict[str, Any] = {
            "torch_version": getattr(torch, "__version__", None),
            "transformers_version": getattr(tf, "__version__", None),
            "accelerate_version": _pkg_version("accelerate"),
            "bitsandbytes_version": _pkg_version("bitsandbytes"),
            "cuda_available": bool(torch.cuda.is_available()),
            "torch_cuda_version": getattr(getattr(torch, "version", None), "cuda", None),
        }
        if env["cuda_available"]:
            props = torch.cuda.get_device_properties(0)
            env["gpu"] = {
                "name": torch.cuda.get_device_name(0),
                "total_memory_gb": round(props.total_memory / 2**30, 2),
                "capability": list(torch.cuda.get_device_capability(0)),
                "device_count": torch.cuda.device_count(),
            }
        return env

    def _tokenizer_identity(self) -> dict[str, Any]:
        tok = self.tokenizer
        template = getattr(tok, "chat_template", None)
        return {
            "class": type(tok).__name__,
            "name_or_path": getattr(tok, "name_or_path", None),
            "vocab_size": len(tok),
            "bos_token": getattr(tok, "bos_token", None),
            "eos_token": getattr(tok, "eos_token", None),
            "has_chat_template": bool(template),
            "chat_template_sha256": _sha256(template) if isinstance(template, str) else None,
        }

    # ------------------------------------------------------------ loading --
    def _load_tokenizer(self) -> Any:
        if self.tokenizer is None:
            _, tf = self._modules()
            self.tokenizer = tf.AutoTokenizer.from_pretrained(self.hf.tokenizer or self.spec.model,
                                                              **self._hub_kwargs())
            has_template = bool(getattr(self.tokenizer, "chat_template", None))
            if self.hf.chat_template == "never":
                self.use_chat_template = False
            elif self.hf.chat_template == "require" and not has_template:
                raise ProviderError(
                    f"model {self.spec.model_id} ({self.spec.model}): tokenizer has no chat template, "
                    "which usually means a base (non-instruct) model. Use an instruct model, or set "
                    "hf.chat_template to 'auto'/'never' to send the raw prompt deliberately."
                )
            else:
                self.use_chat_template = has_template
        return self.tokenizer

    def preflight(self) -> dict[str, Any]:
        """Resolves config + tokenizer locally; does NOT load weights."""
        torch, tf = self._modules()
        try:
            config = tf.AutoConfig.from_pretrained(self.spec.model, **self._hub_kwargs())
            self._load_tokenizer()
        except ProviderError:
            raise
        except (OSError, ValueError) as e:
            hint = (" It is not available locally; download it deliberately (e.g. `hf download "
                    f"{self.spec.model}`) or set hf.local_files_only=false.") if self.hf.local_files_only else ""
            raise ProviderError(f"cannot load HF model {self.spec.model!r}: {type(e).__name__}: {e}.{hint}") from e
        needs_cuda = self.hf.quantization is not None or self.hf.device_map.startswith("cuda")
        if needs_cuda and not torch.cuda.is_available():
            raise ProviderError(f"model {self.spec.model_id}: device_map/quantization requires CUDA, "
                                "but torch.cuda.is_available() is False")
        try:
            config_json = config.to_json_string(use_diff=False)
        except Exception:  # noqa: BLE001
            config_json = json.dumps(_jsonable(getattr(config, "__dict__", {})), sort_keys=True)
        self._preflight_meta = {
            "requested_model": self.spec.model,
            "requested_revision": self.hf.revision,
            "is_local_dir": Path(self.spec.model).is_dir(),
            "resolved_snapshot": self._resolve_snapshot(),
            "config_commit_hash": getattr(config, "_commit_hash", None),
            "model_type": getattr(config, "model_type", None),
            "architectures": getattr(config, "architectures", None),
            "config_sha256": _sha256(config_json),
            "tokenizer": self._tokenizer_identity(),
            "prompt_format": "chat_template" if self.use_chat_template else "raw",
            "hf_settings": self.hf.to_dict(),
            **self._environment(),
        }
        return self._preflight_meta

    def _quantization_config(self) -> Any:
        torch, tf = self._modules()
        if self.hf.quantization == "bnb_4bit":
            return tf.BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=self.hf.bnb_4bit_quant_type,
                bnb_4bit_compute_dtype=getattr(torch, self.hf.bnb_4bit_compute_dtype),
                bnb_4bit_use_double_quant=self.hf.bnb_4bit_use_double_quant,
            )
        if self.hf.quantization == "bnb_8bit":
            return tf.BitsAndBytesConfig(load_in_8bit=True)
        return None

    def build_generation_config(self, model_generation_config: Any) -> tuple[Any, dict[str, Any]]:
        """Explicit config: every sampling field set, so no model-card default leaks in."""
        _, tf = self._modules()
        g = self.spec.generation
        mg = model_generation_config
        eos = getattr(mg, "eos_token_id", None)
        if eos is None:
            eos = self.tokenizer.eos_token_id
        pad = getattr(mg, "pad_token_id", None)
        if pad is None:
            pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = eos[0] if isinstance(eos, (list, tuple)) else eos
        kw: dict[str, Any] = {
            "max_new_tokens": g.max_tokens,
            "num_beams": 1,
            "eos_token_id": eos,
            "pad_token_id": pad,
            "bos_token_id": getattr(mg, "bos_token_id", None),
            # Neutral values for every logits processor a model card might enable.
            "repetition_penalty": 1.0,
            "no_repeat_ngram_size": 0,
            "min_p": 0.0,
            "typical_p": 1.0,
            "epsilon_cutoff": 0.0,
            "eta_cutoff": 0.0,
        }
        if g.temperature > 0:
            # top_k unset in the experiment config means "no top-k truncation".
            kw.update(do_sample=True, temperature=g.temperature, top_p=g.top_p,
                      top_k=g.top_k if g.top_k is not None else 0)
        else:
            kw.update(do_sample=False, temperature=1.0, top_p=1.0, top_k=0)
        return tf.GenerationConfig(**kw), _jsonable(kw)

    def _ensure_loaded(self) -> None:
        if self.model is not None:
            return
        torch, tf = self._modules()
        self._load_tokenizer()
        kwargs: dict[str, Any] = {**self._hub_kwargs(), "device_map": self.hf.device_map}
        kwargs[self._dtype_kwarg()] = "auto" if self.hf.dtype == "auto" else getattr(torch, self.hf.dtype)
        qcfg = self._quantization_config()
        if qcfg is not None:
            kwargs["quantization_config"] = qcfg
        if self.hf.attn_implementation:
            kwargs["attn_implementation"] = self.hf.attn_implementation
        if torch.cuda.is_available() and hasattr(torch.cuda, "reset_peak_memory_stats"):
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        try:
            model = tf.AutoModelForCausalLM.from_pretrained(self.spec.model, **kwargs)
        except (OSError, ValueError, RuntimeError, ImportError) as e:
            raise ProviderError(f"failed to load {self.spec.model!r}: {type(e).__name__}: {e}") from e
        model.eval()
        load_s = time.perf_counter() - t0
        model_defaults = {k: v for k, v in model.generation_config.to_dict().items() if v is not None}
        self.generation_config, self.generation_kwargs = self.build_generation_config(model.generation_config)
        model.generation_config = self.generation_config  # model-card defaults can no longer leak in
        self.model = model
        self.load_count += 1
        qc = getattr(model.config, "quantization_config", None)
        self._load_meta = {
            "load_seconds": round(load_s, 2),
            "model_class": type(model).__name__,
            "dtype": str(getattr(model, "dtype", None)),
            "device": str(getattr(model, "device", None)),
            "hf_device_map": _jsonable(getattr(model, "hf_device_map", None)),
            "quantization_config": _jsonable(qc.to_dict() if hasattr(qc, "to_dict") else qc),
            "num_parameters": model.num_parameters() if hasattr(model, "num_parameters") else None,
            "cuda_memory_allocated_gb": (round(torch.cuda.memory_allocated() / 2**30, 2)
                                         if torch.cuda.is_available() else None),
            "effective_generation_kwargs": self.generation_kwargs,
            "model_card_generation_defaults_not_applied": _jsonable(model_defaults),
        }
        self.load_fingerprint = _sha256(json.dumps(_jsonable({
            "pre": {k: self._preflight_meta.get(k) for k in ("resolved_snapshot", "config_sha256", "tokenizer")},
            "hf": self.hf.to_dict(), "gen": self.generation_kwargs, "dtype": self._load_meta["dtype"],
            "quant": self._load_meta["quantization_config"],
        }), sort_keys=True))[:16]

    # --------------------------------------------------------- generation --
    def format_prompt(self, prompt: str) -> tuple[str, str]:
        """Returns ``(model input text, "chat_template" | "raw")``."""
        tok = self._load_tokenizer()
        if self.use_chat_template:
            text = tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                **self.hf.chat_template_kwargs,
            )
            return text, "chat_template"
        return prompt, "raw"

    # ------------------------------------------------ per-row seeded batching --
    def max_batch_size(self) -> int:
        return self.hf.batch_size if self.hf.sampler == "per_row_seeded_batch/v2" else 1

    def generate_batch(self, prompt: str, seeds: list[int | None]) -> list[GenerationResult]:
        """Independent samples of one prompt, decoded together at a FIXED batch size.

        Every row has its own ``torch.Generator`` seeded with that sample's
        seed. The sampling step reproduces ``generate()``: float32 last-position
        logits, then the logits-processor list that transformers itself builds
        from the same explicit generation config, then softmax and multinomial.
        The prompt is prefilled once at batch size 1 and the cache repeated.

        Numerics: on GPU (4-bit kernels) next-token distributions depend on the
        batch SIZE but not on the other rows' contents (measured). So every
        decode step runs at exactly ``hf.batch_size`` rows: finished rows keep
        receiving pad tokens (output discarded), and groups with fewer seeds are
        padded with discarded dummy rows. Each sample then depends only on its
        own seed, whatever the other rows do and whatever the group size.
        """
        if self.hf.sampler != "per_row_seeded_batch/v2":
            return [self.generate(prompt, s) for s in seeds]
        self._ensure_loaded()
        torch, _ = self._modules()
        text, fmt = self.format_prompt(prompt)
        enc = self.tokenizer(text, return_tensors="pt", add_special_tokens=(fmt == "raw"))
        input_ids = enc["input_ids"].to(self.model.device)
        attention_mask = enc["attention_mask"].to(self.model.device)
        n_in = int(input_ids.shape[-1])
        n_real = len(seeds)
        if n_real > self.hf.batch_size:
            raise ValueError(f"{n_real} seeds exceed hf.batch_size={self.hf.batch_size}")
        # discarded dummy rows keep the batch size fixed (they cannot affect real rows)
        seeds = list(seeds) + [seeds[0]] * (self.hf.batch_size - n_real)
        b = len(seeds)
        max_new = self.spec.generation.max_tokens
        eos = self.generation_kwargs["eos_token_id"]
        eos_set = set(eos) if isinstance(eos, (list, tuple)) else {eos}
        gen_cfg, _ = self.model._prepare_generation_config(self.generation_config)
        processors = self.model._get_logits_processor(
            generation_config=gen_cfg, input_ids_seq_length=n_in, encoder_input_ids=input_ids,
            device=input_ids.device, model_kwargs={"attention_mask": attention_mask})
        generators = []
        for s in seeds:
            g = torch.Generator(device=self.model.device)
            g.manual_seed(int(s) if s is not None else 0)
            generators.append(g)
        new_tokens: list[list[int]] = [[] for _ in range(b)]
        t0 = time.perf_counter()
        try:
            with torch.inference_mode():
                out = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True, logits_to_keep=1)
                cache = out.past_key_values
                logits = out.logits[:, -1].to(copy=True, dtype=torch.float32)
                if b > 1:
                    cache.batch_repeat_interleave(b)
                    logits = logits.repeat(b, 1)
                seqs = input_ids.repeat(b, 1)
                mask = attention_mask.repeat(b, 1)
                pad = self.generation_kwargs["pad_token_id"]
                done = [False] * b
                for _ in range(max_new):
                    scores = processors(seqs, logits)
                    if gen_cfg.do_sample:
                        probs = torch.nn.functional.softmax(scores, dim=-1)
                        nxt = torch.cat([torch.multinomial(probs[r : r + 1], num_samples=1, generator=generators[r])
                                         for r in range(b)]).squeeze(1)
                    else:
                        nxt = torch.argmax(scores, dim=-1)
                    for r in range(b):
                        if done[r]:
                            nxt[r] = pad  # finished rows stay in the batch with pad tokens
                            continue
                        tok = int(nxt[r])
                        new_tokens[r].append(tok)
                        if tok in eos_set or len(new_tokens[r]) >= max_new:
                            done[r] = True
                    if all(done):
                        break
                    step = nxt[:, None]
                    seqs = torch.cat([seqs, step], dim=1)
                    mask = torch.cat([mask, mask.new_ones((b, 1))], dim=1)
                    out = self.model(input_ids=step, attention_mask=mask, past_key_values=cache, use_cache=True,
                                     logits_to_keep=1)
                    cache = out.past_key_values
                    logits = out.logits[:, -1].to(copy=True, dtype=torch.float32)
        except RuntimeError as e:  # includes CUDA OOM
            elapsed = round((time.perf_counter() - t0) * 1000, 2)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            err = f"{type(e).__name__}: {e}"
            return [GenerationResult(None, None, error=err, attempts=[{"attempt": 0, "error": err, "latency_ms": elapsed}])
                    for _ in range(n_real)]
        elapsed = round((time.perf_counter() - t0) * 1000, 2)
        proc_names = [type(p).__name__ for p in processors]
        results = []
        for r, ids in enumerate(new_tokens[:n_real]):
            stop = "eos" if ids and ids[-1] in eos_set else ("length" if len(ids) >= max_new else "other")
            results.append(GenerationResult(
                raw_output=self.tokenizer.decode(ids, skip_special_tokens=True),
                latency_ms=elapsed,
                attempts=[{"attempt": 0, "error": None, "latency_ms": elapsed}],
                metadata={
                    "prompt_format": fmt, "model_input_sha256": _sha256(text), "input_tokens": n_in,
                    "new_tokens": len(ids), "new_token_ids": ids, "stop_reason": stop,
                    "load_fingerprint": self.load_fingerprint, "sampler": "per_row_seeded_batch/v2",
                    "batch_size": b, "batch_real_rows": n_real, "batch_row": r, "batch_latency_ms": elapsed, "logits_processors": proc_names,
                },
            ))
        return results

    def generate(self, prompt: str, seed: int | None) -> GenerationResult:
        if self.hf.sampler == "per_row_seeded_batch/v2":
            return self.generate_batch(prompt, [seed])[0]
        self._ensure_loaded()
        torch, tf = self._modules()
        text, fmt = self.format_prompt(prompt)
        # A chat template already contains BOS; a raw prompt gets the
        # tokenizer's normal special tokens.
        enc = self.tokenizer(text, return_tensors="pt", add_special_tokens=(fmt == "raw"))
        input_ids = enc["input_ids"].to(self.model.device)
        attention_mask = enc["attention_mask"].to(self.model.device)
        n_in = int(input_ids.shape[-1])
        if seed is not None:
            tf.set_seed(seed)
        t0 = time.perf_counter()
        try:
            with torch.inference_mode():
                out = self.model.generate(input_ids=input_ids, attention_mask=attention_mask,
                                          generation_config=self.generation_config)
        except RuntimeError as e:  # includes CUDA OOM
            elapsed = round((time.perf_counter() - t0) * 1000, 2)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            err = f"{type(e).__name__}: {e}"
            return GenerationResult(None, None, error=err,
                                    attempts=[{"attempt": 0, "error": err, "latency_ms": elapsed}])
        elapsed = round((time.perf_counter() - t0) * 1000, 2)
        new_ids = out[0][n_in:]
        ids = [int(i) for i in new_ids.tolist()]
        raw = self.tokenizer.decode(new_ids, skip_special_tokens=True)
        eos = self.generation_kwargs["eos_token_id"]
        eos_set = set(eos) if isinstance(eos, (list, tuple)) else {eos}
        if any(i in eos_set for i in ids):
            stop = "eos"
        elif len(ids) >= self.spec.generation.max_tokens:
            stop = "length"
        else:
            stop = "other"
        return GenerationResult(
            raw_output=raw,
            latency_ms=elapsed,
            attempts=[{"attempt": 0, "error": None, "latency_ms": elapsed}],
            metadata={
                "prompt_format": fmt,
                "model_input_sha256": _sha256(text),
                "input_tokens": n_in,
                "new_tokens": len(ids),
                "new_token_ids": ids,
                "stop_reason": stop,
                "load_fingerprint": self.load_fingerprint,
            },
        )

    def request_settings(self) -> dict[str, Any]:
        return {
            "generation": self.spec.generation.to_dict(),
            "hf": self.hf.to_dict(),
            "effective_generation_kwargs": self.generation_kwargs or None,
        }

    def _peak_memory(self) -> dict[str, Any]:
        torch, _ = self._modules()
        if not (torch.cuda.is_available() and hasattr(torch.cuda, "max_memory_allocated")):
            return {}
        return {"peak_cuda_memory_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                "peak_cuda_memory_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2)}

    def runtime_metadata(self) -> dict[str, Any]:
        # Peak since the last model load (torch allocator view; excludes other processes).
        return {**self._preflight_meta, "load": self._load_meta, "load_count": self.load_count,
                "load_fingerprint": self.load_fingerprint, **(self._peak_memory() if self.model else {})}

    def close(self) -> None:
        if self.model is None:
            return
        self.model = None
        gc.collect()
        torch, _ = self._modules()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
