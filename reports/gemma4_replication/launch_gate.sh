#!/bin/bash
# Gemma 4 gate chain, attempt 2 (re-sharded weights), as ONE standalone detached job (replaces the chained
# queue_gate_after_wf_eval.sh, which died with the 2026-10-16 WSL shutdown). Operational only: the chain itself
# (gate_chain.sh), configs, bank and gate criteria are unchanged.
# Launch only after the previous GPU job has finished; this script refuses to start if another model process runs.
#   tmux new -d -s gemma_gate "bash reports/gemma4_replication/launch_gate.sh ~/pilot_logs/gemma4_gate_<ts>.log"
set -u
cd ~/dev/spatial_failure
HFPY=~/dev/vidi/multi-modality/.venv/bin/python
LOG=${1:?log}
exec >> $LOG 2>&1
echo "=== gemma gate launcher $(date -Is) commit $(git rev-parse HEAD)"
source reports/ops/gpu_guard.sh
ok=1
[ "$(sha256sum data/state_banks/final_competence_v4.jsonl | cut -d' ' -f1)" = "$(python3 -c "import json;print(json.load(open('data/state_banks/final_competence_v4.manifest.json'))['jsonl_sha256'])")" ] || { echo "bank sha mismatch"; ok=0; }
[ "$(git status --porcelain --untracked-files=no | wc -l)" = "0" ] || { echo "tracked tree dirty"; ok=0; }
[ -z "$(git diff d9f4527 HEAD -- configs/gemma4 configs/final_competence src)" ] || { echo "configs/src changed since the amendment commit"; ok=0; }
python3 -c "import json,sys;sys.exit(0 if json.load(open('reports/gemma4_replication/compat/reshard_verification_20261021.json'))['pass'] else 1)" || { echo "reshard verification missing/failed"; ok=0; }
for c in final_competence_gemma4 final_competence_gemma4_batched; do
  PYTHONPATH=src timeout 300 $HFPY -m state_interface.cli check-models --config configs/gemma4/$c.json --provider hf > /tmp/gemma_cm_$c.txt 2>&1
  grep -q "\[ OK \]" /tmp/gemma_cm_$c.txt || { echo "check-models failed for $c"; ok=0; }
  grep -q "ae53464bf3be2580" /tmp/gemma_cm_$c.txt || echo "note: template sha not printed by check-models for $c"
done
echo "=== preflight ok=$ok $(date -Is)"
if [ "$ok" != "1" ]; then echo "=== exit code PREFLIGHT-FAILED $(date -Is)"; exit 3; fi
bash reports/gemma4_replication/gate_chain.sh
echo "=== exit code GATE-CHAIN-DONE $? $(date -Is)"
