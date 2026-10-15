"""EXPLORATORY diagnosis of why the wf2 pilot failed P1/P4. Written AFTER seeing the pilot's pilot-check result.

Nothing here re-scores the pilot or changes a criterion. The frozen parser's verdicts stand. This script only
classifies the recorded parse failures and illegal actions by mechanism, to guide a calibration-only redesign.

    PYTHONPATH=src python reports/workflow_v2_pilot/diagnose_failures.py --run <dir> --out <json>
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from state_interface.workflow.env import WorkflowState, ground_truth

ACT = r"(?:RUN T\d+|GRANT P\d+)"


def failure_mechanism(x: dict) -> str:
    if (x["meta"] or {}).get("stop_reason") == "length":
        return "truncated_at_1024"
    lines = [l.strip() for l in x["raw_output"].strip().splitlines() if l.strip()]
    last = lines[-1]
    if re.fullmatch(r"\*\*\s*final:.*\*\*", last, re.I):
        return "markdown_bold_final_line"
    idx = [i for i, l in enumerate(lines) if re.match(r"^`*final:\s*\S", l, re.I)]
    if idx:
        tail = [t for t in lines[idx[-1] + 1:] if t.strip("`")]
        if not tail:
            return "code_fence_after_final_line"
        if all(re.fullmatch(rf"(\d+\.\s*)?{ACT}\.?", t.strip("*` ")) for t in tail):
            return "final_line_then_remaining_plan"
        return "final_line_then_prose"
    return "other_final_variant"


def illegal_kind(s: WorkflowState, a: str) -> str:
    verb, name = a.split()
    if verb == "GRANT":
        if name in s.held:
            return "grant_already_held"
        return "grant_unaffordable"
    t = next(t for t in s.tasks if t.name == name)
    if name in s.done:
        return "run_already_done"
    if any(d not in s.done for d in t.deps):
        return "run_unmet_prerequisite"
    return "run_missing_permission"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    smp = [json.loads(l) for l in (Path(a.run) / "samples.jsonl").read_text().splitlines()]
    mech: dict[str, Counter] = defaultdict(Counter)
    illegal: dict[str, Counter] = defaultdict(Counter)
    trunc: Counter = Counter()
    by_d0: dict[int, list[bool]] = defaultdict(list)
    for x in smp:
        f = x["pool_key"][1]
        s = WorkflowState.from_dict(x["state"])
        trunc[f] += (x["meta"] or {}).get("stop_reason") == "length"
        by_d0[ground_truth(s).shortest_distance].append(x["category"] == "optimal")
        if x["parse_failure_reason"]:
            mech[f][failure_mechanism(x)] += 1
        elif x["category"] == "illegal":
            illegal[f][illegal_kind(s, x["parsed_action"])] += 1
    n = Counter(x["pool_key"][1] for x in smp)
    out = {
        "status": "EXPLORATORY diagnosis written after seeing pilot results; frozen verdicts unchanged",
        "parse_failure_mechanisms": {f: dict(c) for f, c in sorted(mech.items())},
        "parse_failure_rate_excluding_truncation": {
            f: sum(v for k, v in c.items() if k != "truncated_at_1024") / n[f] for f, c in sorted(mech.items())},
        "truncation_rate": {f: trunc[f] / n[f] for f in sorted(n)},
        "illegal_action_kinds": {f: dict(c) for f, c in sorted(illegal.items())},
        "optimal_rate_by_d0": {d: {"n": len(v), "optimal": sum(v) / len(v)} for d, v in sorted(by_d0.items())},
        "output_tokens_mean": {f: sum(x["meta"]["new_tokens"] for x in smp if x["pool_key"][1] == f) / n[f] for f in sorted(n)},
    }
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
