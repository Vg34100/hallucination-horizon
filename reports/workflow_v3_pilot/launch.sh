#!/usr/bin/env bash
# wf3 corrected feasibility pilot (docs/workflow_v1/DESIGN_v3.md). Sequential, one GPU job at a time:
#   1. prefix check (budget-counterfactual assumption; ~3 min)
#   2. main pilot on workflow_calib_v3 (480 gens; watchdog 2.5 h; resumable with the identical command)
#   3. prompt-attribution arm on the first 12 workflow_calib_v2 states (240 gens; watchdog 1.25 h)
set -u
cd /home/pablo/dev/spatial_failure
HFPY=~/dev/vidi/multi-modality/.venv/bin/python
LOG=${1:?log path}
echo "=== launch $(date -Iseconds) commit $(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l) ===" >> "$LOG"
echo "=== step 1 prefix check $(date -Iseconds) ===" >> "$LOG"
PYTHONPATH=src timeout 900 $HFPY -u reports/workflow_v3_pilot/prefix_check.py --config configs/workflow_v3/workflow_pilot_v3_qwen14b.json --out reports/workflow_v3_pilot/prefix_check.json >> "$LOG" 2>&1
echo "=== prefix check exit $? ===" >> "$LOG"
echo "=== step 2 main pilot $(date -Iseconds) ===" >> "$LOG"
PYTHONPATH=src timeout 9000 $HFPY -u -m state_interface.workflow.cli run --config configs/workflow_v3/workflow_pilot_v3_qwen14b.json --provider hf --yes >> "$LOG" 2>&1
echo "=== main pilot exit $? $(date -Iseconds) ===" >> "$LOG"
echo "=== step 3 attribution arm $(date -Iseconds) ===" >> "$LOG"
PYTHONPATH=src timeout 4500 $HFPY -u -m state_interface.workflow.cli run --config configs/workflow_v3/workflow_attribution_v3_qwen14b.json --provider hf --yes >> "$LOG" 2>&1
echo "=== attribution exit $? $(date -Iseconds) ===" >> "$LOG"
echo "=== exit code ALL-DONE at $(date -Iseconds) ===" >> "$LOG"
