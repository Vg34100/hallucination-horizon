"""Independent integrity re-check of a workflow feasibility pilot (wf2 or later; single-step samples).

Checks, without using any stored outcome field as input:
* completeness: every (bank state, format, sample index 0..k-1) exists exactly once; no provider errors;
* seeds follow the frozen formula; one load fingerprint, sampler and batch size;
* state equivalence: each sample's stored state equals the bank start state, and the prompt hash equals the
  hash of the interface's prompt rebuilt now from that state (so all four formats saw the same certified state);
* action labels: every legal-action answer string appears verbatim in every format's prompt;
* re-scoring: the frozen parser and ground truth reproduce each stored parsed action and category.

    PYTHONPATH=src python reports/workflow_v2_pilot/verify_pilot.py --run <dir> --bank <bank> --out <json>
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from state_interface.workflow.env import WorkflowState, ground_truth
from state_interface.workflow.render import INTERFACES, parse_final
from state_interface.workflow.run import classify, pool_seed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run = Path(a.run)
    cfg = json.loads((run / "config.json").read_text())
    ident = cfg["identity"]
    bank_bytes = Path(a.bank).read_bytes()
    problems: list[str] = []
    if hashlib.sha256(bank_bytes).hexdigest() != ident["bank_sha256"]:
        problems.append("bank sha differs from run identity")
    bank = {}
    for line in bank_bytes.decode().splitlines():
        if line.strip():
            s = WorkflowState.from_dict(json.loads(line)["state"])
            bank[s.state_id()] = s
    sers = [x.split("@")[0] for x in ident["serializers"]]
    build_prompt = INTERFACES[ident["serializers"][0].split("@")[1]]["prompt"]
    k = ident["samples_per_cell"]
    smp = [json.loads(l) for l in (run / "samples.jsonl").read_text().splitlines()]
    cells = Counter((x["pool_key"][0], x["pool_key"][1], x["index"]) for x in smp)
    n_states = ident.get("n_states")
    bank_ids = list(bank)[:n_states] if n_states else list(bank)
    expected = {(sid, f, i) for sid in bank_ids for f in sers for i in range(k)}
    if set(cells) != expected or any(v > 1 for v in cells.values()):
        problems.append(f"cells: {len(expected - set(cells))} missing, {len(set(cells) - expected)} unexpected, "
                        f"{sum(v > 1 for v in cells.values())} duplicated")
    errors = sum(bool(x["meta"].get("error")) for x in smp)
    if errors:
        problems.append(f"{errors} provider errors")
    n_state_mismatch = n_prompt_mismatch = n_seed = n_parse = n_cat = 0
    label_missing: set[tuple[str, str]] = set()
    prompts: dict[tuple[str, str], str] = {}
    for x in smp:
        sid, f, _ = x["pool_key"]
        s = WorkflowState.from_dict(x["state"])
        if sid not in bank or s != bank[sid] or x["pool_key"][2] != sid:
            n_state_mismatch += 1
            continue
        text = prompts.setdefault((sid, f), build_prompt(s, f))
        n_prompt_mismatch += hashlib.sha256(text.encode()).hexdigest() != x["prompt_sha256"]
        n_seed += pool_seed(ident["seed"], ident["model_id"], sid, f, sid, x["index"]) != x["seed"]
        act, _ = parse_final(x["raw_output"], s)
        n_parse += act != x["parsed_action"]
        n_cat += classify(s, act) != x["category"]
    for (sid, f), text in prompts.items():
        state_part = text.split("Available actions:")[0]
        for la in ground_truth(bank[sid]).legal_actions:
            if la not in state_part:
                label_missing.add((sid, f))
    for name, n in [("state mismatches", n_state_mismatch), ("prompt-hash mismatches", n_prompt_mismatch),
                    ("seed mismatches", n_seed), ("re-parse mismatches", n_parse), ("re-score mismatches", n_cat)]:
        if n:
            problems.append(f"{n} {name}")
    if label_missing:
        problems.append(f"{len(label_missing)} (state, format) prompts miss a verbatim legal-action label")
    uniform = {key: dict(Counter(x["meta"].get(key) for x in smp)) for key in ("load_fingerprint", "sampler", "batch_size")}
    for key, c in uniform.items():
        if len(c) != 1:
            problems.append(f"{key} not uniform")
    out = {"run": str(run), "n_samples": len(smp), "expected": len(expected), "uniform": uniform,
           "state_mismatches": n_state_mismatch, "prompt_hash_mismatches": n_prompt_mismatch,
           "seed_mismatches": n_seed, "reparse_mismatches": n_parse, "rescore_mismatches": n_cat,
           "prompts_missing_verbatim_label": len(label_missing),
           "distinct_prompts_per_state": dict(Counter(Counter(sid for sid, _ in prompts).values())),
           "problems": problems, "pass": not problems}
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0 if not problems else 3


if __name__ == "__main__":
    raise SystemExit(main())
