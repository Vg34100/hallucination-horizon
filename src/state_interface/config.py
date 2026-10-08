"""Experiment configuration (JSON files under ``configs/``).

Parsing is strict: unknown keys are errors (keys starting with ``_`` are
treated as comments). Every value that affects a run lives here, not in code.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

from state_interface.prompts import DEFAULT_TEMPLATE_ID, TEMPLATES
from state_interface.renderers import PRIMARY_SERIALIZERS, get_renderer


class ConfigError(ValueError):
    pass


def _clean(d: Mapping[str, Any], allowed: set[str], required: set[str], where: str) -> dict[str, Any]:
    if not isinstance(d, Mapping):
        raise ConfigError(f"{where}: expected an object")
    d = {k: v for k, v in d.items() if not k.startswith("_")}
    unknown = set(d) - allowed
    if unknown:
        raise ConfigError(f"{where}: unknown keys {sorted(unknown)}")
    missing = required - set(d)
    if missing:
        raise ConfigError(f"{where}: missing keys {sorted(missing)}")
    return d


@dataclass(frozen=True)
class StateBankConfig:
    name: str
    path: str
    n_states: int
    base_seed: int
    grid_sizes: tuple[tuple[int, int], ...]
    wall_densities: tuple[float, ...]
    min_distance: int = 2
    max_distance: int | None = None
    min_branching_factor: int = 1
    detour_fraction: float | None = None
    max_attempts: int = 200_000
    # Optional (omitted from to_dict when unset, so existing bank manifests are unchanged):
    max_branching_factor: int | None = None
    tied_fraction: float | None = None  # joint quota with detour_fraction when both set
    exclude_banks: tuple[str, ...] = ()  # reject any state present in these bank files
    purpose: str | None = None  # e.g. "calibration (not paper-evaluation data)"
    # Calibration diagnostics (also omitted from to_dict when unset):
    require_aligned_straight: bool = False  # agent/goal share a row or column and the straight path is open
    balance_optimal_action: bool = False  # unique-optimal states only, equal quota per optimal action label
    min_adjacent_walls: int | None = None  # at least this many of the agent's 4 neighbours are walls
    # With tied_fraction: split each unique-optimal (class) quota equally across N, S, E, W.
    balance_unique_direction: bool = False

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "StateBankConfig":
        d = _clean(
            d,
            {f for f in cls.__dataclass_fields__},
            {"name", "path", "n_states", "base_seed", "grid_sizes", "wall_densities"},
            "state_bank",
        )
        d["grid_sizes"] = tuple(tuple(s) for s in d["grid_sizes"])
        d["exclude_banks"] = tuple(d.get("exclude_banks", ()))
        d["wall_densities"] = tuple(d["wall_densities"])
        cfg = cls(**d)
        if cfg.n_states < 1 or not cfg.grid_sizes or not cfg.wall_densities:
            raise ConfigError("state_bank: n_states, grid_sizes and wall_densities must be non-empty")
        if any(len(s) != 2 or min(s) < 2 for s in cfg.grid_sizes):
            raise ConfigError("state_bank: grid sizes must be [width, height] with both >= 2")
        if any(not 0 <= p < 1 for p in cfg.wall_densities):
            raise ConfigError("state_bank: wall densities must be in [0, 1)")
        for frac in ("detour_fraction", "tied_fraction"):
            v = getattr(cfg, frac)
            if v is not None and not 0 <= v <= 1:
                raise ConfigError(f"state_bank: {frac} must be in [0, 1]")
        if cfg.balance_unique_direction and cfg.tied_fraction is None:
            raise ConfigError("state_bank: balance_unique_direction requires tied_fraction")
        if cfg.max_branching_factor is not None and cfg.max_branching_factor < cfg.min_branching_factor:
            raise ConfigError("state_bank: max_branching_factor < min_branching_factor")
        return cfg

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["grid_sizes"] = [list(s) for s in self.grid_sizes]
        d["wall_densities"] = list(self.wall_densities)
        d["exclude_banks"] = list(self.exclude_banks)
        for k, default in (("max_branching_factor", None), ("tied_fraction", None), ("exclude_banks", []),
                           ("purpose", None), ("require_aligned_straight", False),
                           ("balance_optimal_action", False), ("min_adjacent_walls", None),
                           ("balance_unique_direction", False)):
            if d[k] == default:
                del d[k]
        return d


@dataclass(frozen=True)
class GenerationSettings:
    temperature: float
    top_p: float
    max_tokens: int
    top_k: int | None = None
    num_ctx: int | None = None

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], where: str = "generation") -> "GenerationSettings":
        d = _clean(d, set(cls.__dataclass_fields__), {"temperature", "top_p", "max_tokens"}, where)
        return cls(**d)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


PROVIDERS = ("huggingface", "ollama", "fake")
_DTYPES = ("auto", "bfloat16", "float16", "float32")
_QUANT = (None, "bnb_4bit", "bnb_8bit")


@dataclass(frozen=True)
class HFLoadSettings:
    """How a Hugging Face model is loaded. Part of the run identity: precision
    and quantization change model behavior."""

    revision: str | None = None
    tokenizer: str | None = None  # defaults to the model path/id
    dtype: str = "bfloat16"
    quantization: str | None = None  # None | "bnb_4bit" | "bnb_8bit"
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_use_double_quant: bool = True
    device_map: str = "cuda"
    attn_implementation: str | None = None
    # "require": error if the tokenizer has no chat template (default, so a
    # base model cannot silently run with a different prompt format);
    # "auto": use it when present, else the raw prompt; "never": raw prompt.
    chat_template: str = "require"
    chat_template_kwargs: dict[str, Any] = field(default_factory=dict)
    local_files_only: bool = True
    trust_remote_code: bool = False
    # Inference path (omitted from to_dict at defaults, so existing run identities are unchanged):
    # "hf_generate": transformers generate(), one sample at a time, global RNG seeded per sample;
    # "per_row_seeded_batch/v2": custom decoding loop that batches the repeated samples of one
    # prompt at a FIXED batch size (finished rows are kept, partial groups padded with discarded
    # rows), each row sampled with its own torch.Generator seeded with that sample's seed.
    sampler: str = "hf_generate"
    batch_size: int = 1

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], where: str = "hf") -> "HFLoadSettings":
        cfg = cls(**_clean(d, set(cls.__dataclass_fields__), set(), where))
        if cfg.dtype not in _DTYPES or cfg.bnb_4bit_compute_dtype not in _DTYPES[1:]:
            raise ConfigError(f"{where}: dtype must be one of {_DTYPES}")
        if cfg.quantization not in _QUANT:
            raise ConfigError(f"{where}: quantization must be one of {_QUANT}")
        if cfg.bnb_4bit_quant_type not in ("nf4", "fp4"):
            raise ConfigError(f"{where}: bnb_4bit_quant_type must be nf4 or fp4")
        if cfg.chat_template not in ("require", "auto", "never"):
            raise ConfigError(f"{where}: chat_template must be require, auto or never")
        if cfg.sampler not in ("hf_generate", "per_row_seeded_batch/v2"):
            raise ConfigError(f"{where}: sampler must be hf_generate or per_row_seeded_batch/v2")
        if cfg.batch_size < 1 or (cfg.batch_size > 1 and cfg.sampler == "hf_generate"):
            raise ConfigError(f"{where}: batch_size > 1 requires sampler per_row_seeded_batch/v2")
        return cfg

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k, default in (("sampler", "hf_generate"), ("batch_size", 1)):
            if d[k] == default:
                del d[k]
        return d


@dataclass(frozen=True)
class ModelSpec:
    """One model condition. ``model_id`` is the label used in results;
    ``model`` is the provider-side name (Hugging Face repo id or local
    directory, or an Ollama tag)."""

    model_id: str
    provider: str
    model: str
    generation: GenerationSettings
    options: dict[str, Any] = field(default_factory=dict)
    think: bool | None = None
    fake: dict[str, Any] = field(default_factory=dict)
    hf: HFLoadSettings | None = None

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], default_generation: Mapping[str, Any]) -> "ModelSpec":
        where = f"model {d.get('model_id', '?')}"
        d = _clean(
            d,
            {"model_id", "provider", "model", "generation", "options", "think", "fake", "hf"},
            {"model_id", "provider", "model"},
            where,
        )
        provider = d["provider"]
        if provider not in PROVIDERS:
            raise ConfigError(f"{where}: unknown provider {provider!r}; expected one of {PROVIDERS}")
        if "hf" in d and provider != "huggingface":
            raise ConfigError(f"{where}: 'hf' settings only apply to provider 'huggingface'")
        if provider == "huggingface" and (d.get("options") or d.get("think") is not None):
            raise ConfigError(f"{where}: 'options'/'think' are Ollama-only; use 'generation' and 'hf'")
        gen = dict(default_generation)
        gen.update(d.get("generation", {}))
        return cls(
            model_id=d["model_id"],
            provider=provider,
            model=d["model"],
            generation=GenerationSettings.from_dict(gen, f"{where} generation"),
            options=dict(d.get("options", {})),
            think=d.get("think"),
            fake=dict(d.get("fake", {})),
            hf=HFLoadSettings.from_dict(d.get("hf", {}), f"{where} hf") if provider == "huggingface" else None,
        )

    def to_dict(self) -> dict[str, Any]:
        d = {
            "model_id": self.model_id,
            "provider": self.provider,
            "model": self.model,
            "generation": self.generation.to_dict(),
            "options": self.options,
            "think": self.think,
            "fake": self.fake,
        }
        # Only present for HF specs, so identities of existing runs are unchanged.
        if self.hf is not None:
            d["hf"] = self.hf.to_dict()
        return d


@dataclass(frozen=True)
class OllamaConfig:
    """Transport settings. Not part of a run's scientific identity."""

    base_url: str = "http://localhost:11434"
    timeout_s: float = 120.0
    max_retries: int = 2
    retry_backoff_s: float = 2.0
    keep_alive: str | None = "10m"

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "OllamaConfig":
        return cls(**_clean(d, set(cls.__dataclass_fields__), set(), "ollama"))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AnalysisConfig:
    bootstrap_samples: int = 2000
    permutation_samples: int = 1000
    ci_level: float = 0.95
    min_samples_for_js: int = 5
    seed: int = 20260101

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "AnalysisConfig":
        return cls(**_clean(d, set(cls.__dataclass_fields__), set(), "analysis"))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


SUBSET_KEYS = ("difficulty_class", "has_tied_optimal", "branching_3plus", "greedy_misleading", "width")


@dataclass(frozen=True)
class StateSubsetConfig:
    """Deterministic stratified subset of the bank (no RNG, no outcome data):
    proportional largest-remainder allocation over the strata, then states in
    bank order within each stratum."""

    n_states: int
    stratify_by: tuple[str, ...]

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "StateSubsetConfig":
        d = _clean(d, {"n_states", "stratify_by"}, {"n_states", "stratify_by"}, "state_subset")
        cfg = cls(n_states=d["n_states"], stratify_by=tuple(d["stratify_by"]))
        bad = set(cfg.stratify_by) - set(SUBSET_KEYS)
        if bad or cfg.n_states < 1:
            raise ConfigError(f"state_subset: n_states >= 1 and stratify_by keys from {SUBSET_KEYS}")
        return cfg

    def to_dict(self) -> dict[str, Any]:
        return {"n_states": self.n_states, "stratify_by": list(self.stratify_by)}


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    state_bank: StateBankConfig
    serializers: tuple[str, ...]
    prompt_template: str
    samples_per_cell: int
    seed: int
    models: tuple[ModelSpec, ...]
    fake_models: tuple[ModelSpec, ...]
    output_dir: str
    max_states: int | None
    state_subset: StateSubsetConfig | None
    parser: str
    task: str
    ollama: OllamaConfig
    analysis: AnalysisConfig
    source_path: str | None = None

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any], source_path: str | None = None) -> "ExperimentConfig":
        d = _clean(
            raw,
            {
                "name", "state_bank", "serializers", "prompt_template", "samples_per_cell", "seed",
                "generation", "models", "fake_models", "output_dir", "max_states", "state_subset", "ollama", "analysis", "parser", "task",
            },
            {"name", "state_bank", "samples_per_cell", "seed"},
            "config",
        )
        serializers = tuple(d.get("serializers", PRIMARY_SERIALIZERS))
        for s in serializers:
            get_renderer(s)
        # A single serializer is allowed (calibration/competence runs); sensitivity
        # metrics then are simply undefined.
        resolved_ids = [get_renderer(s).serializer_id for s in serializers]
        if len(set(resolved_ids)) != len(resolved_ids) or len(serializers) < 1:
            raise ConfigError("serializers must be >= 1 distinct ids (one version per id per run)")
        from state_interface.parsing import PARSERS, STRICT_PARSER_ID  # noqa: PLC0415

        parser = d.get("parser", STRICT_PARSER_ID)
        if parser not in PARSERS:
            raise ConfigError(f"unknown parser {parser!r}; known: {sorted(PARSERS)}")
        from state_interface.parsing import LEGAL_SET_PARSER_ID, TASKS  # noqa: PLC0415

        task = d.get("task", "next_action")
        if task not in TASKS:
            raise ConfigError(f"unknown task {task!r}; known: {TASKS}")
        if (task == "legal_moves") != (parser == LEGAL_SET_PARSER_ID):
            raise ConfigError("task 'legal_moves' requires parser legal_set_final_line/v1 (and only that task uses it)")
        template = d.get("prompt_template", DEFAULT_TEMPLATE_ID)
        if template not in TEMPLATES:
            raise ConfigError(f"unknown prompt_template {template!r}")
        gen_default = d.get("generation", {})
        models = tuple(ModelSpec.from_dict(m, gen_default) for m in d.get("models", []))
        fake_models = tuple(ModelSpec.from_dict(m, gen_default) for m in d.get("fake_models", []))
        for group in (models, fake_models):
            ids = [m.model_id for m in group]
            if len(set(ids)) != len(ids):
                raise ConfigError(f"duplicate model_id in {ids}")
        if any(m.provider != "fake" for m in fake_models):
            raise ConfigError("fake_models must all use provider 'fake'")
        if d.get("max_states") is not None and d.get("state_subset"):
            raise ConfigError("use either max_states or state_subset, not both")
        if d["samples_per_cell"] < 1:
            raise ConfigError("samples_per_cell must be >= 1")
        return cls(
            name=d["name"],
            state_bank=StateBankConfig.from_dict(d["state_bank"]),
            serializers=serializers,
            prompt_template=template,
            samples_per_cell=d["samples_per_cell"],
            seed=d["seed"],
            models=models,
            fake_models=fake_models,
            output_dir=d.get("output_dir", "results/state_interface"),
            max_states=d.get("max_states"),
            state_subset=StateSubsetConfig.from_dict(d["state_subset"]) if d.get("state_subset") else None,
            parser=parser,
            task=task,
            ollama=OllamaConfig.from_dict(d.get("ollama", {})),
            analysis=AnalysisConfig.from_dict(d.get("analysis", {})),
            source_path=source_path,
        )


def load_config(path: str | Path) -> ExperimentConfig:
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        raw = json.load(f)
    return ExperimentConfig.from_dict(raw, source_path=str(path))
