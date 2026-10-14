"""Command-line interface.

    python -m state_interface.cli generate-states --config configs/state_interface_poc.json
    python -m state_interface.cli validate        --config configs/state_interface_poc.json
    python -m state_interface.cli render          --config configs/state_interface_smoke.json --index 0
    python -m state_interface.cli run             --config configs/state_interface_smoke.json --provider fake
    python -m state_interface.cli check-models    --config configs/state_interface_poc.json --provider hf
    python -m state_interface.cli run             --config configs/state_interface_hf_smoke.json --provider hf
    python -m state_interface.cli run             --config configs/state_interface_poc.json --provider hf --yes
    python -m state_interface.cli analyze         --run results/state_interface/<run_id>
    python -m state_interface.cli ollama-models   --config configs/state_interface_poc.json
    python -m state_interface.cli rollout-run     --config configs/rollout_v1/rollout_v1_smoke.json --provider fake
    python -m state_interface.cli rollout-analyze --run results/state_interface/rollout_v1/<run_id> --out <dir>
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections import Counter
from pathlib import Path

from state_interface.analysis.run_analysis import analyze_run
from state_interface.config import ConfigError, ExperimentConfig, OllamaConfig, load_config
from state_interface.evaluators.matched_state import (
    PROVIDER_MODES,
    EquivalenceFailure,
    RunConfigMismatch,
    resolve_models,
    run_experiment,
    select_states,
)
from state_interface.gridworld import ascii_debug
from state_interface.models import ProviderError, make_provider
from state_interface.models.ollama import TransportError, list_models
from state_interface.optimal_actions import compute_ground_truth
from state_interface.prompts import render_observation
from state_interface.renderers import get_renderer
from state_interface.state_bank import (
    StateBankError,
    describe_state,
    generate_state_bank,
    load_state_bank,
    write_state_bank,
)
from state_interface.rollouts.analysis import analyze_rollouts
from state_interface.rollouts.config import load_rollout_config
from state_interface.rollouts.runner import ReplayMismatch, order_start_states, planned_bounds, run_rollouts
from state_interface.verification import verify_states

LARGE_RUN_THRESHOLD = 400
CLI_PROVIDERS = tuple(m for m in PROVIDER_MODES if m != "config")


def _load(args: argparse.Namespace) -> ExperimentConfig:
    if "rollout" in json.loads(Path(args.config).read_text(encoding="utf-8")):
        cfg = load_rollout_config(args.config).base  # bank/serializer/model commands work on rollout configs too
    else:
        cfg = load_config(args.config)
    if getattr(args, "ollama_url", None):
        cfg = dataclasses.replace(cfg, ollama=dataclasses.replace(cfg.ollama, base_url=args.ollama_url))
    return cfg


def cmd_generate_states(args: argparse.Namespace) -> int:
    cfg = _load(args)
    records, stats = generate_state_bank(cfg.state_bank)
    path, status = write_state_bank(cfg.state_bank, records, stats, force=args.force)
    classes = Counter(r.metadata["difficulty_class"] for r in records)
    ties = sum(r.metadata["has_tied_optimal"] for r in records)
    print(f"State bank {cfg.state_bank.name!r}: {len(records)} states -> {path} ({status})")
    print(f"  attempts={stats['attempts']} rejections={stats['rejections']}")
    print(f"  difficulty classes={dict(classes)} tied-optimal states={ties}")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    cfg = _load(args)
    # Loading re-verifies hashes, ids, ground truth and metadata for every state.
    records, manifest = load_state_bank(cfg.state_bank.path)
    print(f"Loaded {len(records)} states from {cfg.state_bank.path} (sha256 {manifest['jsonl_sha256'][:12]}...)")
    print("  stored hashes, ids, ground truth and metadata re-verified: OK")
    problems = 0
    if manifest["config"] != cfg.state_bank.to_dict():
        print("  WARNING: bank on disk was generated from a different state_bank config")
        problems += 1
    for r in records:
        gt = compute_ground_truth(r.state)
        if gt.shortest_distance < 1 or not gt.optimal_actions:
            print(f"  {r.state_id}: invalid ground truth")
            problems += 1
        if describe_state(r.state, gt) != r.metadata:
            problems += 1
    renderers = [get_renderer(s) for s in cfg.serializers]
    report = verify_states([r.state for r in records], renderers, cfg.prompt_template)
    n_checks = len(report.results)
    print(f"  serializer round-trip checks: {n_checks - len(report.failures)}/{n_checks} passed "
          f"({', '.join(r.qualified_id for r in renderers)})")
    for f in report.failures[: args.max_failures]:
        print("   ", f.describe())
    for e in report.wrapper_errors[: args.max_failures]:
        print("   ", e)
    print(f"  prompt wrapper identical across serializers: {'OK' if not report.wrapper_errors else 'FAIL'}")
    ok = report.ok and problems == 0
    print("VALIDATION " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


def cmd_render(args: argparse.Namespace) -> int:
    cfg = _load(args)
    records, _ = load_state_bank(cfg.state_bank.path)
    if args.state_id:
        matches = [r for r in records if r.state_id == args.state_id]
        if not matches:
            print(f"no state {args.state_id!r} in bank", file=sys.stderr)
            return 1
        rec = matches[0]
    else:
        rec = records[args.index]
    print(f"# {rec.state_id} (bank index {rec.bank_index})")
    print(ascii_debug(rec.state))
    print(json.dumps({"ground_truth": rec.ground_truth.to_dict(), "metadata": rec.metadata}, indent=2))
    sers = [args.serializer] if args.serializer else list(cfg.serializers)
    for s in sers:
        obs = render_observation(rec.state, get_renderer(s), cfg.prompt_template, rec.state_id)
        print(f"\n===== {s}@{obs.serializer_version} prompt_hash={obs.prompt_hash[:12]} =====")
        print(obs.prompt_text)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    cfg = _load(args)
    models = resolve_models(cfg, args.provider)
    bank, _ = load_state_bank(cfg.state_bank.path, verify=False)
    n_states = len(select_states(cfg, bank))
    if args.limit_states is not None:
        n_states = min(n_states, args.limit_states)
    real = [m for m in models if m.provider != "fake"]
    planned_real = n_states * len(cfg.serializers) * cfg.samples_per_cell * len(real)
    print(f"Config {cfg.name!r}: {n_states} states x {len(cfg.serializers)} serializers x "
          f"{cfg.samples_per_cell} samples x {len(models)} model(s) [{', '.join(m.model_id for m in models)}]")
    if any(m.provider == "ollama" for m in real):
        print(f"Ollama endpoint: {cfg.ollama.base_url}")
    if planned_real > LARGE_RUN_THRESHOLD and not args.yes:
        print(f"This would make up to {planned_real} real model calls (already-completed cells are skipped). "
              f"Re-run with --yes to proceed.")
        return 2
    try:
        summary = run_experiment(cfg, provider_mode=args.provider, run_id=args.run_id,
                                 limit_states=args.limit_states)
    except KeyboardInterrupt:
        print("\nInterrupted. Completed generations are saved; re-run the same command to resume.")
        return 130
    print(f"Run directory: {summary.run_dir}")
    if summary.remaining:
        print(f"{summary.remaining} cells not complete (errors or --limit-states); re-run to resume.")
    print(f"Analyze with: python -m state_interface.cli analyze --run {summary.run_dir}")
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    summary = analyze_run(args.run, bootstrap_samples=args.bootstrap, permutation_samples=args.permutations)
    print((Path(args.run) / "analysis" / "report.md").read_text(encoding="utf-8"))
    print(f"Wrote {args.run}/analysis/ (summary.json, report.md, state_level.csv, cell_level.csv, "
          f"pairwise.csv, action_distributions.jsonl)")
    return 0 if summary["models"] else 1


def cmd_check_models(args: argparse.Namespace) -> int:
    """Preflight each configured model (no weights are loaded)."""
    cfg = _load(args)
    failures = 0
    for spec in resolve_models(cfg, args.provider):
        provider = make_provider(spec, cfg.ollama)
        try:
            meta = provider.preflight()
        except (ProviderError, ValueError) as e:
            print(f"[FAIL] {spec.model_id} ({spec.provider}: {spec.model})\n       {e}")
            failures += 1
            continue
        print(f"[ OK ] {spec.model_id} ({spec.provider}: {spec.model})")
        print("       " + json.dumps(meta, indent=2, default=str).replace("\n", "\n       "))
    return 1 if failures else 0


def cmd_compare(args: argparse.Namespace) -> int:
    from state_interface.analysis.compare import compare_runs  # noqa: PLC0415

    text = compare_runs(args.runs)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"Wrote {args.out}")
    return 0


def cmd_calibration_report(args: argparse.Namespace) -> int:
    from state_interface.analysis.calibration import calibration_report  # noqa: PLC0415

    runs = {k: v for k, v in (("CURRENT", args.current), ("REASONING", args.reasoning), ("ASCII", args.ascii),
                              ("EXPLICIT_VALID", args.explicit_valid)) if v}
    text, result = calibration_report(runs)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        Path(args.out).with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Wrote {args.out}")
    return 0


def _kv_runs(items: list[str] | None) -> dict[str, str]:
    out = {}
    for item in items or []:
        key, _, path = item.partition("=")
        if not path:
            raise SystemExit(f"expected KEY=RUN_DIR, got {item!r}")
        out[key] = path
    return out


def cmd_capability_report(args: argparse.Namespace) -> int:
    from state_interface.analysis.capability import capability_report  # noqa: PLC0415

    text, result = capability_report(_kv_runs(args.direction), _kv_runs(args.legal), args.planning)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        Path(args.out).with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Wrote {args.out}")
    return 0


def cmd_final_gate(args: argparse.Namespace) -> int:
    from state_interface.analysis.final_gate import evaluate_final_gate  # noqa: PLC0415

    text, result = evaluate_final_gate(args.run, args.gate)
    print(text)
    out = Path(args.run) / "analysis" / "final_gate.md"
    out.write_text(text, encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    return 0 if result["passed"] else 3


def cmd_ollama_models(args: argparse.Namespace) -> int:
    cfg = _load(args) if args.config else None
    ocfg = cfg.ollama if cfg else OllamaConfig()
    if args.ollama_url:
        ocfg = dataclasses.replace(ocfg, base_url=args.ollama_url)
    try:
        models = list_models(ocfg)
    except TransportError as e:
        print(f"Ollama not reachable at {ocfg.base_url}: {e}")
        return 1
    print(f"Ollama at {ocfg.base_url}: {len(models)} model(s) installed")
    for m in models:
        d = m.get("details") or {}
        print(f"  {m.get('name')}  family={d.get('family')} params={d.get('parameter_size')} "
              f"quant={d.get('quantization_level')} digest={str(m.get('digest'))[:12]}")
    if cfg:
        installed = {m.get("name") for m in models}
        for spec in cfg.models:
            if spec.provider == "ollama":
                tag = spec.model if ":" in spec.model else spec.model + ":latest"
                print(f"  config model {spec.model_id} -> {spec.model}: "
                      f"{'installed' if tag in installed else 'NOT INSTALLED'}")
    return 0


def cmd_rollout_run(args: argparse.Namespace) -> int:
    cfg = load_rollout_config(args.config)
    models = resolve_models(cfg.base, args.provider)
    bank, _ = load_state_bank(cfg.base.state_bank.path, verify=False)
    starts = order_start_states(cfg, bank)
    if args.limit_states is not None:
        starts = starts[: args.limit_states]
    bounds = planned_bounds(cfg, len(starts), [r.ground_truth.shortest_distance for r in starts])
    real = [m for m in models if m.provider != "fake"]
    print(f"Rollout config {cfg.name!r}: {len(starts)} start states x {len(cfg.base.serializers)} serializers x "
          f"{cfg.rollout.episodes_per_cell} episodes x {len(models)} model(s) = {bounds['episodes']} episodes; "
          f"at most {bounds['max_decisions']} decisions per model (every episode at its cap)")
    if real and bounds["max_decisions"] * len(real) > LARGE_RUN_THRESHOLD and not args.yes:
        print("This is a long real-model run. Re-run with --yes to proceed (completed episodes are replayed, not regenerated).")
        return 2
    try:
        summary = run_rollouts(cfg, provider_mode=args.provider, run_id=args.run_id, limit_states=args.limit_states)
    except KeyboardInterrupt:
        print("\nInterrupted. Generated samples are saved; re-run the same command to resume.")
        return 130
    print(f"Run directory: {summary.run_dir}")
    print(f"Episodes complete: {summary.complete_episodes}/{summary.planned_episodes}")
    if summary.suspended_families:
        print(f"{len(summary.suspended_families)} families suspended by provider errors; re-run to resume.")
    print(f"Analyze with: python -m state_interface.cli rollout-analyze --run {summary.run_dir} --out <analysis dir>")
    return 0


def cmd_rollout_analyze(args: argparse.Namespace) -> int:
    out = args.out or str(Path(args.run) / "analysis")
    summary = analyze_rollouts(args.run, out, bootstrap_samples=args.bootstrap, permutation_samples=args.permutations,
                               first_states=args.first_states)
    print((Path(out) / "report.md").read_text(encoding="utf-8"))
    print(f"Wrote {out}/ (summary.json, report.md, episodes.csv)")
    return 0 if summary["models"] else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="state_interface", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def with_config(sp: argparse.ArgumentParser, required: bool = True) -> None:
        sp.add_argument("--config", required=required, help="experiment config JSON")
        sp.add_argument("--ollama-url", help="override ollama.base_url (transport only)")

    g = sub.add_parser("generate-states", help="generate the deterministic state bank")
    with_config(g)
    g.add_argument("--force", action="store_true", help="overwrite a different existing bank")
    g.set_defaults(func=cmd_generate_states)

    v = sub.add_parser("validate", help="re-verify bank ground truth and serializer equivalence")
    with_config(v)
    v.add_argument("--max-failures", type=int, default=20)
    v.set_defaults(func=cmd_validate)

    r = sub.add_parser("render", help="print one state's prompts for inspection")
    with_config(r)
    r.add_argument("--index", type=int, default=0)
    r.add_argument("--state-id")
    r.add_argument("--serializer")
    r.set_defaults(func=cmd_render)

    rn = sub.add_parser("run", help="run (or resume) a matched-state evaluation")
    with_config(rn)
    rn.add_argument("--provider", choices=CLI_PROVIDERS, required=True,
                    help="'fake' uses fake_models; 'hf'/'ollama' use the config's models for that backend")
    rn.add_argument("--run-id", help="explicit run id (default: content-addressed)")
    rn.add_argument("--limit-states", type=int, help="only the first N states this session")
    rn.add_argument("--yes", action="store_true", help=f"allow > {LARGE_RUN_THRESHOLD} real model calls")
    rn.set_defaults(func=cmd_run)

    a = sub.add_parser("analyze", help="compute metrics for a run directory")
    a.add_argument("--run", required=True)
    a.add_argument("--bootstrap", type=int, help="override bootstrap resamples")
    a.add_argument("--permutations", type=int, help="override permutation count")
    a.set_defaults(func=cmd_analyze)

    cp = sub.add_parser("compare", help="side-by-side table of analysed runs")
    cp.add_argument("--runs", nargs="+", required=True)
    cp.add_argument("--out", help="also write the markdown here")
    cp.set_defaults(func=cmd_compare)

    cr = sub.add_parser("calibration-report", help="competence diagnosis across calibration conditions")
    for flag in ("--current", "--reasoning", "--ascii", "--explicit-valid"):
        cr.add_argument(flag, help="analysed run directory for this condition")
    cr.add_argument("--out")
    cr.set_defaults(func=cmd_calibration_report)

    cap = sub.add_parser("capability-report", help="capability decomposition (direction / legality / planning)")
    cap.add_argument("--direction", nargs="+", help="CONVENTION=RUN_DIR (e.g. CURRENT_XY=..., ROW_COLUMN=..., Y_UP=...)")
    cap.add_argument("--legal", nargs="*", help="CONVENTION=RUN_DIR for the legal-move diagnostic")
    cap.add_argument("--planning", help="RUN_DIR of the short-planning diagnostic (if run)")
    cap.add_argument("--out")
    cap.set_defaults(func=cmd_capability_report)

    fg = sub.add_parser("final-gate", help="evaluate the pre-specified final competence gate on an analysed run")
    fg.add_argument("--run", required=True)
    fg.add_argument("--gate", default="configs/final_competence/gate_v1.json")
    fg.set_defaults(func=cmd_final_gate)

    ck = sub.add_parser("check-models", help="preflight configured models without loading weights")
    with_config(ck)
    ck.add_argument("--provider", choices=CLI_PROVIDERS, required=True)
    ck.set_defaults(func=cmd_check_models)

    rr = sub.add_parser("rollout-run", help="run (or resume) a closed-loop rollout experiment")
    rr.add_argument("--config", required=True, help="rollout config JSON")
    rr.add_argument("--provider", choices=CLI_PROVIDERS, required=True)
    rr.add_argument("--run-id", help="explicit run id (default: content-addressed)")
    rr.add_argument("--limit-states", type=int, help="only the first N start states this session")
    rr.add_argument("--yes", action="store_true", help="allow a long real-model run")
    rr.set_defaults(func=cmd_rollout_run)

    ra = sub.add_parser("rollout-analyze", help="pre-specified analysis of a rollout run")
    ra.add_argument("--run", required=True)
    ra.add_argument("--out", help="analysis directory (default: <run>/analysis); keep it outside the raw run")
    ra.add_argument("--bootstrap", type=int)
    ra.add_argument("--permutations", type=int)
    ra.add_argument("--first-states", type=int, help="analyse only the first K start states in run order "
                    "(the pre-specified interim look uses K = rollout.interim_states)")
    ra.set_defaults(func=cmd_rollout_analyze)

    o = sub.add_parser("ollama-models", help="list models installed in Ollama")
    with_config(o, required=False)
    o.set_defaults(func=cmd_ollama_models)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ConfigError, StateBankError, RunConfigMismatch, EquivalenceFailure, ProviderError, ReplayMismatch) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
