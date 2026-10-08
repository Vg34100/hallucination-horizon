"""Analysis for the legal-action extraction diagnostic (CALIBRATION ONLY).

Per generation the model outputs a set of actions; ground truth is the set of
valid actions. Metrics are means over states (state-clustered bootstrap):

* parse-failure rate;
* exact-set accuracy (parse failure counts as incorrect);
* micro precision / recall over parsed generations (ratio estimators);
* per-direction classification accuracy: for each action, was its
  legal/illegal status reported correctly (parse failure = incorrect), split
  by whether the action is truly legal or illegal.
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from state_interface.analysis.metrics import estimate, mean_stat, ratio_stat
from state_interface.config import AnalysisConfig
from state_interface.results import dedupe_ok_records, read_jsonl
from state_interface.state import ACTIONS

LEGAL_ANALYSIS_VERSION = "legal_moves_analysis/v1"


def _fmt(e: dict[str, Any]) -> str:
    if e["estimate"] is None:
        return "n/a"
    if e["ci_low"] is None:
        return f"{e['estimate']:.3f}"
    return f"{e['estimate']:.3f} [{e['ci_low']:.3f}, {e['ci_high']:.3f}]"


def analyze_legal_run(run_dir: Path, run_cfg: dict[str, Any], bootstrap_samples: int | None = None) -> dict[str, Any]:
    acfg = AnalysisConfig.from_dict({**run_cfg["analysis"], **({"bootstrap_samples": bootstrap_samples}
                                                               if bootstrap_samples is not None else {})})
    B, L = acfg.bootstrap_samples, acfg.ci_level
    rng = random.Random(f"{acfg.seed}|legal")
    states = {r["state_id"]: r for r in read_jsonl(run_dir / "states.jsonl")}
    all_records = list(read_jsonl(run_dir / "generations.jsonl"))
    recs, dupes = dedupe_ok_records(all_records)
    by_model: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in recs:
        by_model[r["model_id"]][r["state_id"]].append(r)

    models: dict[str, Any] = {}
    for model_id, per_state in sorted(by_model.items()):
        sids = sorted(per_state, key=lambda s: states[s]["bank_index"])

        def mean_over(fn) -> dict[str, Any]:
            return estimate([v for s in sids if (v := fn(s)) is not None], mean_stat, B, L, rng)

        def rate(s: str, pred) -> float:
            rs = per_state[s]
            return sum(1 for r in rs if pred(r)) / len(rs)

        def counts(s: str) -> tuple[float, float, float]:
            tp = fp = fn = 0
            true = set(states[s]["ground_truth"]["valid_actions"])
            for r in per_state[s]:
                if not r["parse_ok"]:
                    continue
                got = set(r["parsed_legal_set"])
                tp += len(got & true)
                fp += len(got - true)
                fn += len(true - got)
            return tp, fp, fn

        c = {s: counts(s) for s in sids}
        per_dir: dict[str, Any] = {}
        for a in ACTIONS:
            legal_states = [s for s in sids if a in states[s]["ground_truth"]["valid_actions"]]
            illegal_states = [s for s in sids if a not in states[s]["ground_truth"]["valid_actions"]]

            def correct(s: str, a: str = a) -> float:
                return rate(s, lambda r: bool(r["parse_ok"] and r["legal_action_correct"][a]))

            per_dir[a] = {
                "accuracy": mean_over(correct),
                "accuracy_when_truly_legal": estimate([correct(s) for s in legal_states], mean_stat, B, L, rng),
                "accuracy_when_truly_illegal": estimate([correct(s) for s in illegal_states], mean_stat, B, L, rng),
                "n_states_legal": len(legal_states),
                "n_states_illegal": len(illegal_states),
            }
        by_size: dict[str, Any] = {}
        for k in sorted({len(states[s]["ground_truth"]["valid_actions"]) for s in sids}):
            sub = [s for s in sids if len(states[s]["ground_truth"]["valid_actions"]) == k]
            by_size[str(k)] = {"n_states": len(sub), "exact_set_accuracy": estimate(
                [rate(s, lambda r: bool(r["legal_exact_match"])) for s in sub], mean_stat, B, L, rng)}
        models[model_id] = {
            "n_states": len(sids),
            "n_generations": sum(len(per_state[s]) for s in sids),
            "parse_failure_rate": mean_over(lambda s: rate(s, lambda r: not r["parse_ok"])),
            "exact_set_accuracy": mean_over(lambda s: rate(s, lambda r: bool(r["legal_exact_match"]))),
            "precision_micro": estimate([(c[s][0], c[s][0] + c[s][1]) for s in sids], ratio_stat, B, L, rng),
            "recall_micro": estimate([(c[s][0], c[s][0] + c[s][2]) for s in sids], ratio_stat, B, L, rng),
            "per_direction": per_dir,
            "by_true_set_size": by_size,
            "answer_distribution": dict(Counter(",".join(r["parsed_legal_set"]) if r["parse_ok"] else "<parse_failure>"
                                                for s in sids for r in per_state[s]).most_common(12)),
        }

    summary = {
        "analysis_version": LEGAL_ANALYSIS_VERSION,
        "task": "legal_moves",
        "run_id": run_cfg["run_id"],
        "provider_mode": run_cfg["provider_mode"],
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "analysis_settings": acfg.to_dict(),
        "serializers": [s["id"] for s in run_cfg["identity"]["serializers"]],
        "record_counts": {"total_records": len(all_records), "ok_records_used": len(recs),
                          "duplicate_ok_records_ignored": dupes},
        "models": models,
    }
    out = run_dir / "analysis"
    out.mkdir(exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = [f"# Legal-move extraction analysis: `{summary['run_id']}` (CALIBRATION ONLY)", ""]
    if summary["provider_mode"] == "fake":
        lines += ["> **FAKE PROVIDER RUN.** Pipeline check only.", ""]
    for model_id, m in models.items():
        lines += [f"## Model `{model_id}` ({m['n_states']} states, {m['n_generations']} generations)", "",
                  f"- parse failure {_fmt(m['parse_failure_rate'])}",
                  f"- exact-set accuracy {_fmt(m['exact_set_accuracy'])}",
                  f"- micro precision {_fmt(m['precision_micro'])}, micro recall {_fmt(m['recall_micro'])}",
                  f"- answers: {json.dumps(m['answer_distribution'])}", "",
                  "| action | accuracy | when truly legal | when truly illegal |", "|---|---|---|---|"]
        for a, d in m["per_direction"].items():
            lines.append(f"| {a} | {_fmt(d['accuracy'])} | {_fmt(d['accuracy_when_truly_legal'])} (n={d['n_states_legal']}) | "
                         f"{_fmt(d['accuracy_when_truly_illegal'])} (n={d['n_states_illegal']}) |")
        lines += ["", "| true legal-set size | states | exact-set accuracy |", "|---|---|---|"]
        lines += [f"| {k} | {v['n_states']} | {_fmt(v['exact_set_accuracy'])} |" for k, v in m["by_true_set_size"].items()]
        lines.append("")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary
