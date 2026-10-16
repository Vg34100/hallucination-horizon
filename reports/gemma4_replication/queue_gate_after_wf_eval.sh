#!/bin/bash
# Re-run the Gemma 4 gate chain after the workflow evaluation finishes (sequential GPU use).
set -u
cd ~/dev/spatial_failure
LOG=${1:?log}
until grep -q "=== exit code" ~/pilot_logs/wf3_eval_v1_20261016_120439.log; do sleep 60; done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; do sleep 15; done
echo "=== gemma gate chain (attempt 2, resharded weights) $(date -Is)" >> $LOG
bash reports/gemma4_replication/gate_chain.sh >> $LOG 2>&1
echo "=== exit code GEMMA-GATE-DONE $(date -Is)" >> $LOG
