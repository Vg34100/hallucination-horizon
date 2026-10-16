"""CLI for the workflow environment.

    python -m state_interface.workflow.cli generate --config configs/workflow_v1/workflow_calib_v1.json
    python -m state_interface.workflow.cli validate --config configs/workflow_v1/workflow_calib_v1.json
    python -m state_interface.workflow.cli render --config ... --index 0
    python -m state_interface.workflow.cli run --config ... --provider fake|hf [--yes]
    python -m state_interface.workflow.cli analyze --run <run_dir>
    python -m state_interface.workflow.cli feasibility --config ... [--out f.json]   # design criteria F1-F5
    python -m state_interface.workflow.cli pilot-check --run <run_dir> --bank <bank>  # pilot criteria P1-P4
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from state_interface.workflow.env import GeneratorConfig, WorkflowState, generate_bank, ground_truth
from state_interface.workflow.render import INTERFACES
from state_interface.workflow.run import RunConfig, fake_oracle, hf_agent, run


def _cfg(path: str) -> dict:
    return json.loads(Path(path).read_text())


def _bank_hashes(paths: list[str]) -> frozenset[str]:
    hs = set()
    for p in paths:
        hs |= {json.loads(l)["state_hash"] for l in Path(p).read_text().splitlines() if l.strip()}
    return frozenset(hs)


def cmd_generate(a) -> int:
    c = _cfg(a.config)["bank"]
    path = Path(c["path"])
    extra = {k: (tuple(v) if isinstance(v, list) else v) for k, v in c.get("generator", {}).items()}
    gen = GeneratorConfig(name=c["name"], base_seed=c["base_seed"], n_states=c["n_states"],
                          min_distance=c["min_distance"], max_distance=c["max_distance"],
                          dead_end_fraction=c["dead_end_fraction"], exclude_hashes=_bank_hashes(c.get("exclude_banks", [])),
                          **extra)
    recs, stats = generate_bank(gen)
    text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in recs)
    if path.exists():
        if path.read_text() != text:
            raise SystemExit(f"{path} exists with different content; refusing to overwrite")
        print(f"{path}: identical bank already present")
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    manifest = {"bank": c, "jsonl_sha256": hashlib.sha256(text.encode()).hexdigest(), "generation": stats,
                "n_dead_end_states": sum(r["metadata"]["has_dead_end_action"] for r in recs),
                "n_tied_optimal_states": sum(r["metadata"]["has_tied_optimal"] for r in recs),
                "distance_counts": {str(d): sum(r["ground_truth"]["shortest_distance"] == d for r in recs)
                                    for d in sorted({r["ground_truth"]["shortest_distance"] for r in recs})}}
    path.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    path.chmod(0o444)
    path.with_suffix(".manifest.json").chmod(0o444)
    print(json.dumps({k: v for k, v in manifest.items() if k != "bank"}, indent=2, default=str))
    return 0


def _interface(c: dict) -> dict:
    return INTERFACES[c.get("interface", "wf1")]


def cmd_validate(a) -> int:
    c = _cfg(a.config)
    itf = _interface(c)
    n = 0
    for line in Path(c["bank"]["path"]).read_text().splitlines():
        r = json.loads(line)
        s = WorkflowState.from_dict(r["state"])
        assert s.state_id() == r["state_id"] and s.state_hash() == r["state_hash"], r["state_id"]
        assert ground_truth(s).to_dict() == r["ground_truth"], r["state_id"]
        for ser in c["serializers"]:
            itf["certify"](s, ser)
        n += 1
    print(f"VALIDATION PASSED: {n} states; ids, hashes and ground truth recomputed; "
          f"{n * len(c['serializers'])} certified renderings")
    return 0


def cmd_render(a) -> int:
    c = _cfg(a.config)
    r = json.loads(Path(c["bank"]["path"]).read_text().splitlines()[a.index])
    s = WorkflowState.from_dict(r["state"])
    print(json.dumps(r["ground_truth"], indent=1))
    for ser in c["serializers"]:
        print(f"===== {ser}@{c.get('interface', 'wf1')} =====")
        print(_interface(c)["prompt"](s, ser))
    return 0


def cmd_run(a) -> int:
    c = _cfg(a.config)
    n_states = c.get("n_states")
    total_bank = sum(1 for _ in Path(c["bank"]["path"]).read_text().splitlines())
    if a.provider == "fake":
        agent, model_id, meta = fake_oracle(**c.get("fake", {})), "fake-oracle", None
    else:
        from state_interface.config import ModelSpec  # noqa: PLC0415

        spec = ModelSpec.from_dict(c["model"], c["generation"])
        est = (n_states or total_bank) * len(c["serializers"]) * c["samples_per_cell"]
        if not a.yes and est > 100:
            raise SystemExit(f"refusing to start a real-model run with >= {est} generations without --yes")
        agent, prov = hf_agent(spec)
        model_id, meta = spec.model_id, prov.runtime_metadata
    rc = RunConfig(name=c["name"] + ("-fake" if a.provider == "fake" else ""), bank_path=c["bank"]["path"],
                   serializers=tuple(c["serializers"]), samples_per_cell=c["samples_per_cell"],
                   episodes_per_cell=c["episodes_per_cell"], seed=c["seed"], model_id=model_id, n_states=n_states,
                   interface=c.get("interface", "wf1"),
                   generation=tuple(sorted(c["generation"].items())) if "generation" in c else None)
    out = run(rc, agent, c["output_dir"], meta)
    print(f"Run directory: {out}")
    return 0


def cmd_feasibility(a) -> int:
    from state_interface.workflow.feasibility import bank_feasibility  # noqa: PLC0415

    c = _cfg(a.config)
    recs = [json.loads(l) for l in Path(c["bank"]["path"]).read_text().splitlines() if l.strip()]
    res = bank_feasibility(recs, c.get("interface", "wf1"))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "per_state"}, indent=2))
    return 0 if res["all_pass"] else 3


def cmd_pilot_check(a) -> int:
    from state_interface.workflow.feasibility import pilot_feasibility  # noqa: PLC0415

    res = pilot_feasibility(a.run, a.bank)
    print(json.dumps(res, indent=2))
    return 0 if res["all_pass"] else 3


def cmd_analyze(a) -> int:
    from state_interface.workflow.metrics import analyze_run  # noqa: PLC0415

    res = analyze_run(a.run, n_perm=a.permutations)
    out = Path(a.out) if a.out else Path(a.run) / "analysis.json"
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="state_interface.workflow.cli")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("generate", "validate"):
        s = sub.add_parser(name)
        s.add_argument("--config", required=True)
    r = sub.add_parser("render")
    r.add_argument("--config", required=True)
    r.add_argument("--index", type=int, default=0)
    rn = sub.add_parser("run")
    rn.add_argument("--config", required=True)
    rn.add_argument("--provider", choices=["fake", "hf"], required=True)
    rn.add_argument("--yes", action="store_true")
    fe = sub.add_parser("feasibility")
    fe.add_argument("--config", required=True)
    fe.add_argument("--out")
    pc = sub.add_parser("pilot-check")
    pc.add_argument("--run", required=True)
    pc.add_argument("--bank", required=True)
    an = sub.add_parser("analyze")
    an.add_argument("--run", required=True)
    an.add_argument("--out")
    an.add_argument("--permutations", type=int, default=1000)
    a = p.parse_args(argv)
    return {"generate": cmd_generate, "validate": cmd_validate, "render": cmd_render, "run": cmd_run,
            "analyze": cmd_analyze, "feasibility": cmd_feasibility, "pilot-check": cmd_pilot_check}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
