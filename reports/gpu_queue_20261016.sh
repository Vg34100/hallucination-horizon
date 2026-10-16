#!/bin/bash
# Sequential GPU queue (2026-10-16). Waits for the wf3 pilot sequence to finish, then:
#   1. Gemma 4 compatibility + competence gate chain (calibration only)
#   2. mechanism v2 pilot (calibration only; 320 gens)
# Main runs (Gemma replication, mechanism main) are NOT queued: they depend on these gates.
set -u
cd ~/dev/spatial_failure
HFPY=~/dev/vidi/multi-modality/.venv/bin/python
LOG=${1:?log}
echo "=== queue start $(date -Is)" >> $LOG
until grep -q "ALL-DONE" ~/pilot_logs/wf3_pilot_20261016_113616.log; do sleep 30; done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; do sleep 15; done
echo "=== wf3 done; gemma gate chain $(date -Is)" >> $LOG
bash reports/gemma4_replication/gate_chain.sh >> $LOG 2>&1
while nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; do sleep 15; done
echo "=== mechanism v2 pilot $(date -Is) commit $(git rev-parse HEAD)" >> $LOG
PYTHONPATH=src $HFPY -u -m state_interface.cli run --config configs/mechanism_v2/mechanism_pilot_v2_qwen14b.json --provider hf --yes >> $LOG 2>&1
echo "=== mech2 pilot exit $? $(date -Is)" >> $LOG
echo "=== exit code QUEUE-DONE $(date -Is)" >> $LOG
