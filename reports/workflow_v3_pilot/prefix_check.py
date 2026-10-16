"""Pre-launch check of the budget-counterfactual assumption (docs/workflow_v1/DESIGN_v3.md §3). GPU, about 3 min.

Decodes ONE wf3 prompt with the same 5 seeds at max_tokens 2,048 and then at 1,024, on one loaded model. It
then checks that each 1,024-budget sample is exactly the first min(n, 1,024) tokens of its 2,048-budget sample.
The seeds are scratch seeds, not pilot pool seeds, and the outputs are not pilot data.

The prompt is the predicates rendering of the wf2-pilot calibration state with the most truncations, so that
some rows exceed 1,024 tokens.

    PYTHONPATH=src $HFPY reports/workflow_v3_pilot/prefix_check.py --config configs/workflow_v3/workflow_pilot_v3_qwen14b.json --out reports/workflow_v3_pilot/prefix_check.json
"""

import argparse
import dataclasses
import json
from collections import Counter
from pathlib import Path

from state_interface.config import ModelSpec
from state_interface.models.huggingface import HuggingFaceProvider
from state_interface.workflow.env import WorkflowState
from state_interface.workflow.render import prompt_wf3

WF2_RUN = "results/workflow_v2/pilot/wf2_pilot_qwen14b-2b78db5048/samples.jsonl"
SEEDS = [9001, 9002, 9003, 9004, 9005]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    c = json.loads(Path(a.config).read_text())
    smp = [json.loads(l) for l in Path(WF2_RUN).read_text().splitlines()]
    trunc = Counter(x["pool_key"][0] for x in smp if x["meta"]["stop_reason"] == "length")
    sid = trunc.most_common(1)[0][0]
    state = WorkflowState.from_dict(next(x["state"] for x in smp if x["pool_key"][0] == sid))
    text = prompt_wf3(state, "predicates")
    spec = ModelSpec.from_dict(c["model"], c["generation"])
    assert spec.generation.max_tokens == 2048
    prov = HuggingFaceProvider(spec)
    prov.preflight()
    long = prov.generate_batch(text, SEEDS)
    prov.spec = dataclasses.replace(spec, generation=dataclasses.replace(spec.generation, max_tokens=1024))
    short = prov.generate_batch(text, SEEDS)
    rows = []
    for lo, sh in zip(long, short):
        li, si = lo.metadata["new_token_ids"], sh.metadata["new_token_ids"]
        rows.append({"len_2048": len(li), "len_1024": len(si), "stop_2048": lo.metadata["stop_reason"],
                     "stop_1024": sh.metadata["stop_reason"], "prefix_equal": li[:1024] == si})
    out = {"state_id": sid, "format": "predicates", "seeds": SEEDS, "rows": rows,
           "any_row_over_1024": any(r["len_2048"] > 1024 for r in rows),
           "pass": all(r["prefix_equal"] for r in rows),
           "load_fingerprint": prov.load_fingerprint}
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0 if out["pass"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
