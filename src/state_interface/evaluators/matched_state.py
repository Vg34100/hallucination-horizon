"""Matched-state evaluator.

For each ``state x serializer x model x sample`` cell, the same frozen state
is rendered and the model is queried. The environment is never advanced.
One long-form record is written per generation.

Run directories are content-addressed: by default the run id contains a hash
of the run's *scientific identity* (bank checksum, serializer versions,
prompt template, parser, models and sampling settings, samples, seed).
Re-running the same command therefore resumes the same run, and a changed
configuration can never be silently appended to an existing run.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from state_interface.config import ExperimentConfig, ModelSpec, OllamaConfig
from state_interface.models import ModelProvider, make_provider
from state_interface.parsing import PARSERS, STRICT_PARSER_ID
from state_interface.prompts import RenderedObservation, render_observation
from state_interface.renderers import get_renderer
from state_interface.results import GenerationLog
from state_interface.state import ACTIONS
from state_interface.state_bank import StateRecord, load_state_bank
from state_interface.verification import verify_states

RECORD_SCHEMA = "generation_record/v1"
PROVIDER_MODES = ("config", "fake", "hf", "ollama")
_MODE_PROVIDER = {"hf": "huggingface", "ollama": "ollama"}

ProviderFactory = Callable[[ModelSpec, OllamaConfig], ModelProvider]


class RunConfigMismatch(RuntimeError):
    pass


class EquivalenceFailure(RuntimeError):
    pass


@dataclass
class RunSummary:
    run_id: str
    run_dir: Path
    planned_cells: int
    already_complete: int
    new_ok: int = 0
    new_errors: int = 0
    interrupted: bool = False
    preflight: dict[str, Any] = field(default_factory=dict)

    @property
    def remaining(self) -> int:
        return self.planned_cells - self.already_complete - self.new_ok


def resolve_models(cfg: ExperimentConfig, provider_mode: str) -> tuple[ModelSpec, ...]:
    if provider_mode not in PROVIDER_MODES:
        raise ValueError(f"provider mode must be one of {PROVIDER_MODES}")
    if provider_mode == "fake":
        models = cfg.fake_models
    elif provider_mode in _MODE_PROVIDER:
        models = tuple(m for m in cfg.models if m.provider == _MODE_PROVIDER[provider_mode])
    else:
        models = cfg.models
    if not models:
        raise ValueError(f"config {cfg.name!r} defines no models for provider mode {provider_mode!r}")
    return models


def _stratum_value(rec: StateRecord, key: str) -> Any:
    if key == "branching_3plus":
        return rec.metadata["branching_factor"] >= 3
    return rec.metadata[key]


def stratified_subset(records: list[StateRecord], n: int, keys: tuple[str, ...]) -> list[StateRecord]:
    """Proportional largest-remainder allocation; within a stratum, bank order.
    Deterministic and independent of any model output."""
    if n > len(records):
        raise ValueError(f"state_subset asks for {n} states but the bank has {len(records)}")
    strata: dict[tuple[Any, ...], list[StateRecord]] = {}
    for r in records:
        strata.setdefault(tuple(_stratum_value(r, k) for k in keys), []).append(r)
    order = sorted(strata, key=repr)
    exact = {s: n * len(strata[s]) / len(records) for s in order}
    quota = {s: int(exact[s]) for s in order}
    by_remainder = sorted(order, key=lambda s: (-(exact[s] - quota[s]), repr(s)))
    for s in by_remainder[: n - sum(quota.values())]:
        quota[s] += 1
    chosen = [r for s in order for r in strata[s][: quota[s]]]
    return sorted(chosen, key=lambda r: r.bank_index)


def select_states(cfg: ExperimentConfig, records: list[StateRecord]) -> list[StateRecord]:
    if cfg.state_subset is not None:
        return stratified_subset(records, cfg.state_subset.n_states, cfg.state_subset.stratify_by)
    return records[: cfg.max_states] if cfg.max_states is not None else list(records)


def experiment_identity(
    cfg: ExperimentConfig, models: tuple[ModelSpec, ...], bank_manifest: dict[str, Any],
    states: list[StateRecord] | None = None,
) -> dict[str, Any]:
    identity = {
        "record_schema": RECORD_SCHEMA,
        "name": cfg.name,
        "state_bank": {
            "name": bank_manifest["bank_name"],
            "jsonl_sha256": bank_manifest["jsonl_sha256"],
            "n_states": bank_manifest["n_states"],
        },
        "max_states": cfg.max_states,
        # Resolved (id, version): bare refs are v1, so pre-v2 identities are unchanged.
        "serializers": [{"id": get_renderer(s).serializer_id, "version": get_renderer(s).version}
                        for s in cfg.serializers],
        "prompt_template": cfg.prompt_template,
        "parser": cfg.parser,
        **({"task": cfg.task} if cfg.task != "next_action" else {}),
        "samples_per_cell": cfg.samples_per_cell,
        "seed": cfg.seed,
        "models": [m.to_dict() for m in models],
    }
    # Only for subset runs, so identities of earlier runs are unchanged.
    if cfg.state_subset is not None:
        identity["state_subset"] = cfg.state_subset.to_dict()
        identity["selected_state_ids_sha256"] = hashlib.sha256(
            "\n".join(r.state_id for r in (states or [])).encode()).hexdigest()
    return identity


def identity_hash(identity: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def generation_seed(run_seed: int, model_id: str, state_id: str, serializer_id: str, sample_index: int) -> int:
    """Distinct per cell, so repeated samples are genuinely independent draws."""
    key = f"{run_seed}|{model_id}|{state_id}|{serializer_id}|{sample_index}".encode()
    return int(hashlib.sha256(key).hexdigest()[:8], 16) & 0x7FFFFFFF


def _git_info() -> dict[str, Any]:
    def git(*args: str) -> str | None:
        try:
            out = subprocess.run(["git", *args], capture_output=True, text=True, timeout=10, check=True)
            return out.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    status = git("status", "--porcelain")
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(status) if status is not None else None}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")


def prepare_observations(
    cfg: ExperimentConfig, states: list[StateRecord]
) -> dict[tuple[str, str], RenderedObservation]:
    renderers = [get_renderer(s) for s in cfg.serializers]
    report = verify_states([r.state for r in states], renderers, cfg.prompt_template)
    if not report.ok:
        details = [f.describe() for f in report.failures[:5]] + report.wrapper_errors[:5]
        raise EquivalenceFailure("serializer equivalence verification failed:\n" + "\n".join(details))
    return {
        (rec.state_id, r.serializer_id): render_observation(rec.state, r, cfg.prompt_template, rec.state_id)
        for rec in states
        for r in renderers
    }


def build_record(
    *,
    run_id: str,
    rec: StateRecord,
    obs: RenderedObservation,
    provider: ModelProvider,
    sample_index: int,
    seed: int,
    result: Any,
    parser_id: str = STRICT_PARSER_ID,
    task: str = "next_action",
) -> dict[str, Any]:
    parse, lenient_id, lenient = PARSERS[parser_id]
    gt = rec.ground_truth
    record: dict[str, Any] = {
        "record_schema": RECORD_SCHEMA,
        "run_id": run_id,
        "state_id": rec.state_id,
        "bank_index": rec.bank_index,
        "canonical_state_hash": rec.state_hash,
        "serializer_id": obs.serializer_id,
        "serializer_version": obs.serializer_version,
        "prompt_template_id": obs.prompt_template_id,
        "prompt_hash": obs.prompt_hash,
        "model_id": provider.model_id,
        "provider": provider.provider_name,
        "provider_model": provider.spec.model,
        "request_settings": provider.request_settings(),
        "sample_index": sample_index,
        "generation_seed": seed,
        "valid_actions": list(gt.valid_actions),
        "optimal_actions": list(gt.optimal_actions),
        "shortest_distance": gt.shortest_distance,
        "latency_ms": result.latency_ms,
        "attempts": result.attempts,
        "provider_metadata": result.metadata,
        "created_at": _now(),
        "parser_id": parser_id,
        "lenient_parser_id": lenient_id,
    }
    if result.error is not None:
        record.update(status="error", error=result.error, raw_output=None, thinking=None, parsed_action=None,
                      parse_ok=None, parse_failure_reason=None, lenient_action=None, valid_action=None,
                      optimal_action=None)
        return record
    parsed = parse(result.raw_output)
    if task == "legal_moves":
        true_set = set(gt.valid_actions)
        got = set(parsed.action_set or ()) if parsed.ok else None
        record.update(
            status="ok", error=None, raw_output=result.raw_output, thinking=result.thinking,
            task="legal_moves", parsed_action=None, parse_ok=parsed.ok,
            parse_failure_reason=parsed.failure_reason, lenient_action=lenient(result.raw_output),
            valid_action=None, optimal_action=None,
            parsed_legal_set=[a for a in ACTIONS if got is not None and a in got] if parsed.ok else None,
            legal_exact_match=(got == true_set) if parsed.ok else None,
            legal_action_correct=({a: (a in got) == (a in true_set) for a in ACTIONS} if parsed.ok else None),
        )
        return record
    record.update(
        status="ok",
        error=None,
        raw_output=result.raw_output,
        thinking=result.thinking,
        parsed_action=parsed.action,
        parse_ok=parsed.ok,
        parse_failure_reason=parsed.failure_reason,
        # Diagnostic only; never used by primary metrics.
        lenient_action=lenient(result.raw_output),
        # None means "not applicable": nothing parsed, so validity/optimality
        # are undefined. There is no fallback move.
        valid_action=gt.is_valid(parsed.action) if parsed.ok else None,
        optimal_action=gt.is_optimal(parsed.action) if parsed.ok else None,
    )
    return record


def run_experiment(
    cfg: ExperimentConfig,
    provider_mode: str = "config",
    run_id: str | None = None,
    limit_states: int | None = None,
    provider_factory: ProviderFactory = make_provider,
    log: Callable[[str], None] = print,
    progress_every: int = 50,
) -> RunSummary:
    bank, manifest = load_state_bank(cfg.state_bank.path)
    if manifest["config"] != cfg.state_bank.to_dict():
        raise RunConfigMismatch(
            f"state bank at {cfg.state_bank.path} was generated from a different state_bank config; "
            "regenerate it with `generate-states` or fix the config"
        )
    states = select_states(cfg, bank)
    observations = prepare_observations(cfg, states)
    models = resolve_models(cfg, provider_mode)
    identity = experiment_identity(cfg, models, manifest, states)
    ihash = identity_hash(identity)
    run_id = run_id or f"{cfg.name}-{provider_mode}-{ihash[:10]}"
    run_dir = Path(cfg.output_dir) / run_id

    # Check every provider (e.g. Ollama reachable, model installed) before
    # touching the filesystem, so a failed preflight leaves no empty run behind.
    providers = [provider_factory(spec, cfg.ollama) for spec in models]
    preflight = {p.model_id: p.preflight() for p in providers}

    config_path = run_dir / "config.json"
    if config_path.exists():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if existing["identity_hash"] != ihash:
            raise RunConfigMismatch(
                f"{run_dir} was created with a different experiment identity; refusing to mix results. "
                "Use a new --run-id or restore the original config."
            )
        log(f"Resuming run {run_id}")
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
        _write_json(config_path, {
            "run_id": run_id,
            "identity": identity,
            "identity_hash": ihash,
            "provider_mode": provider_mode,
            "source_config": cfg.source_path,
            "state_bank_path": cfg.state_bank.path,
            "state_bank_manifest": manifest,
            "ollama": cfg.ollama.to_dict(),
            "analysis": cfg.analysis.to_dict(),
            "created_at": _now(),
        })
        _write_jsonl(run_dir / "states.jsonl", [r.to_json_dict() for r in states])
        _write_jsonl(run_dir / "prompts.jsonl", [o.to_dict() for o in observations.values()])
        log(f"Created run {run_id}")

    session_states = states[:limit_states] if limit_states is not None else states
    glog = GenerationLog(run_dir / "generations.jsonl")
    if glog.recovered_tail is not None:
        log("Recovered an interrupted partial record (moved to generations.jsonl.partial_tail)")
    completed = glog.completed_keys()
    plan = [
        (p, rec, ser, k)
        for p in providers
        for rec in session_states
        for ser in [get_renderer(s).serializer_id for s in cfg.serializers]
        for k in range(cfg.samples_per_cell)
    ]
    todo = [c for c in plan if (c[1].state_id, c[2], c[0].model_id, c[3]) not in completed]
    summary = RunSummary(run_id, run_dir, len(plan), len(plan) - len(todo), preflight=preflight)
    log(f"Cells planned this session: {len(plan)}; already complete: {summary.already_complete}; "
        f"to generate: {len(todo)}")

    session = {"started_at": _now(), "provider_mode": provider_mode, "limit_states": limit_states,
               "planned_cells": len(plan), "already_complete": summary.already_complete,
               "preflight": preflight, "git": _git_info(), "python": sys.version,
               "platform": platform.platform()}
    t0 = time.monotonic()
    current: ModelProvider | None = None
    try:
        groups: list[list[tuple[Any, StateRecord, str, int]]] = []
        for cell in todo:  # consecutive cells sharing (provider, state, serializer) form a group
            p, rec, ser, _ = cell
            if groups and groups[-1][0][0] is p and groups[-1][0][1] is rec and groups[-1][0][2] == ser:
                groups[-1].append(cell)
            else:
                groups.append([cell])
        batches = []
        for g in groups:
            size = g[0][0].max_batch_size()
            batches += [g[i : i + size] for i in range(0, len(g), size)]
        i = 0
        for batch in batches:
            provider, rec, ser, _ = batch[0]
            if provider is not current:
                # Plan is model-major: release the previous model (GPU memory)
                # before the next one loads.
                if current is not None:
                    current.close()
                current = provider
                log(f"Model {provider.model_id} ({provider.provider_name}: {provider.spec.model})")
            obs = observations[(rec.state_id, ser)]
            seeds = [generation_seed(cfg.seed, provider.model_id, rec.state_id, ser, k) for (_, _, _, k) in batch]
            if len(batch) == 1:
                results = [provider.generate(obs.prompt_text, seeds[0])]
            else:
                results = provider.generate_batch(obs.prompt_text, seeds)
            for (_, _, _, k), seed, result in zip(batch, seeds, results):
                i += 1
                record = build_record(run_id=run_id, rec=rec, obs=obs, provider=provider,
                                      sample_index=k, seed=seed, result=result, parser_id=cfg.parser,
                                      task=cfg.task)
                glog.append(record)
                if record["status"] == "ok":
                    summary.new_ok += 1
                else:
                    summary.new_errors += 1
                    log(f"  transport error [{provider.model_id} {rec.state_id} {ser} #{k}]: {result.error}")
                if progress_every and i % progress_every == 0:
                    rate = i / max(time.monotonic() - t0, 1e-9)
                    log(f"  {i}/{len(todo)} generations ({rate:.2f}/s)")
    except KeyboardInterrupt:
        summary.interrupted = True
        raise
    finally:
        runtime = {}
        for p in providers:
            runtime[p.model_id] = p.runtime_metadata()
            p.close()
        session.update(finished_at=_now(), new_ok=summary.new_ok, new_errors=summary.new_errors,
                       interrupted=summary.interrupted, provider_runtime=runtime)
        with (run_dir / "sessions.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(session, sort_keys=True) + "\n")
    log(f"Session done: {summary.new_ok} ok, {summary.new_errors} errors, {summary.remaining} cells remaining")
    return summary
