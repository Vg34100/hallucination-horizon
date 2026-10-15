"""Engineering integrity check of a completed matched-state run (no outcome fields are summarised).

Checks:
* the content-addressed identity matches the expected run id;
* the run is complete: every (state, serializer, sample) cell exists exactly once, with status ok;
* seeds follow the frozen formula and are unique;
* one load fingerprint, one sampler, one batch size and identical request settings throughout;
* the process exited with code 0, if a log is given.

Exit code 0 = PASS, 3 = FAIL. Used for the Phi-4 replication. Validated on the frozen Qwen POC v2 run, which
has the same schema.

    python reports/phi4_replication/verify_run.py --run <run_dir> --expected-id <run_id> [--log <console log>]
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--expected-id", required=True)
    ap.add_argument("--log")
    a = ap.parse_args()
    run = Path(a.run)
    cfg = json.loads((run / "config.json").read_text())
    ident = cfg["identity"]
    problems: list[str] = []
    if cfg["run_id"] != a.expected_id or not a.expected_id.endswith(cfg["identity_hash"][:10]):
        problems.append(f"run id {cfg['run_id']} / identity {cfg['identity_hash'][:10]} != expected {a.expected_id}")
    states = [json.loads(l)["state_id"] for l in (run / "states.jsonl").read_text().splitlines()]
    sers = [s["id"] if isinstance(s, dict) else s for s in ident["serializers"]]
    k = ident["samples_per_cell"]
    seed = ident["seed"]
    gens = [json.loads(l) for l in (run / "generations.jsonl").read_text().splitlines()]
    cells = Counter((g["state_id"], g["serializer_id"], g["sample_index"]) for g in gens)
    expected = {(s, r, i) for s in states for r in sers for i in range(k)}
    if set(cells) != expected:
        problems.append(f"cells: {len(expected - set(cells))} missing, {len(set(cells) - expected)} unexpected")
    dups = sum(v > 1 for v in cells.values())
    if dups:
        problems.append(f"{dups} duplicated cells")
    status = Counter(g["status"] for g in gens)
    if set(status) != {"ok"}:
        problems.append(f"non-ok statuses: {dict(status)}")
    bad_seed = 0
    for g in gens:
        key = f"{seed}|{g['model_id']}|{g['state_id']}|{g['serializer_id']}|{g['sample_index']}".encode()
        bad_seed += (int(hashlib.sha256(key).hexdigest()[:8], 16) & 0x7FFFFFFF) != g["generation_seed"]
    if bad_seed:
        problems.append(f"{bad_seed} seeds do not follow the frozen formula")
    if len({g["generation_seed"] for g in gens}) != len(gens):
        problems.append("duplicate seeds")
    pm = [g.get("provider_metadata") or {} for g in gens]
    uniform = {
        "load_fingerprint": Counter(p.get("load_fingerprint") for p in pm),
        "sampler": Counter(p.get("sampler") for p in pm),
        "batch_size": Counter(p.get("batch_size") for p in pm),
        "request_settings": Counter(json.dumps(g["request_settings"], sort_keys=True) for g in gens),
    }
    for name, c in uniform.items():
        if len(c) != 1:
            problems.append(f"{name} not uniform: {len(c)} distinct values")
    exit_ok = None
    if a.log:
        text = Path(a.log).read_text(errors="replace")
        exit_ok = "=== exit code 0 " in text
        if not exit_ok:
            problems.append("console log has no '=== exit code 0' line")
    stop = Counter(p.get("stop_reason") for p in pm)
    out = {"run": str(run), "run_id": cfg["run_id"], "n_states": len(states), "serializers": sers,
           "samples_per_cell": k, "n_generations": len(gens), "expected_generations": len(expected),
           "status": dict(status), "stop_reason": dict(stop), "batch_real_rows": dict(Counter(p.get("batch_real_rows") for p in pm)),
           "load_fingerprint": next(iter(uniform["load_fingerprint"])), "exit_code_0_in_log": exit_ok,
           "problems": problems, "pass": not problems}
    print(json.dumps(out, indent=2))
    return 0 if not problems else 3


if __name__ == "__main__":
    sys.exit(main())
