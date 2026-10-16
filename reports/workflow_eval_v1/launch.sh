#!/bin/bash
# Workflow evaluation v1 launcher (docs/workflow_v1/EVAL_v1_SPEC.md §7). Waits for the earlier GPU queue, runs a
# preflight against the frozen manifest, then the run with an 8-h watchdog (resumable with the identical command).
set -u
cd ~/dev/spatial_failure
HFPY=~/dev/vidi/multi-modality/.venv/bin/python
LOG=${1:?log}
echo "=== waiting for earlier queue $(date -Is)" >> $LOG
until grep -q "QUEUE-DONE" ~/pilot_logs/gpu_queue_20261016_115653.log; do sleep 30; done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; do sleep 15; done
M=reports/workflow_eval_v1/launch_manifest.json
ok=1
[ "$(sha256sum configs/workflow_eval_v1/workflow_eval_v1_qwen14b.json | cut -d' ' -f1)" = "$(python3 -c "import json;print(json.load(open('$M'))['config_sha256'])")" ] || ok=0
[ "$(sha256sum data/workflow_banks/workflow_eval_v1.jsonl | cut -d' ' -f1)" = "$(python3 -c "import json;print(json.load(open('$M'))['bank_sha256'])")" ] || ok=0
[ "$(git status --porcelain --untracked-files=no | wc -l)" = "0" ] || ok=0
PYTHONPATH=src timeout 300 $HFPY -m state_interface.cli check-models --config configs/poc_v2/poc_v2_qwen14b.json --provider hf 2>&1 | grep -q "\[ OK \]" || ok=0
echo "=== preflight ok=$ok commit $(git rev-parse HEAD) $(date -Is)" >> $LOG
if [ "$ok" != "1" ]; then echo "=== exit code PREFLIGHT-FAILED" >> $LOG; exit 3; fi
PYTHONPATH=src timeout 28800 $HFPY -u -m state_interface.workflow.cli run --config configs/workflow_eval_v1/workflow_eval_v1_qwen14b.json --provider hf --yes >> $LOG 2>&1
echo "=== exit code $? at $(date -Is) ===" >> $LOG
