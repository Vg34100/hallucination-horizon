#!/bin/bash
# Key-order study v1 launcher (docs/order_v1/SPEC.md section 4). One step per invocation, each approved by hand.
# Every step of one study runs on the SAME machine (planned: luso). Never mix rows from different machines.
#   bash reports/order_v1/launch.sh smoke <log>   # speed / infrastructure check, 135 generations, not paper data
#   bash reports/order_v1/launch.sh A <log>       # stage A, 6,000 generations
#   bash reports/order_v1/launch.sh B <log>       # stage B, 3,000 generations
# Wrap it in gpu-queue on a shared GPU. HFPY selects the interpreter (default: the project .venv).
set -u
cd "$(dirname "$0")/../.."
STEP=${1:?step: smoke|A|B}
LOG=${2:?log}
HFPY=${HFPY:-.venv/bin/python}
M=reports/order_v1/launch_manifest.json
case $STEP in smoke|A|B) ;; *) echo "unknown step $STEP"; exit 2 ;; esac
CFG=$(python3 -c "import json;print(json.load(open('$M'))['runs']['$STEP']['config'])")
source reports/ops/gpu_guard.sh >> $LOG
ok=1
[ "$(sha256sum $CFG | cut -d' ' -f1)" = "$(python3 -c "import json;print(json.load(open('$M'))['runs']['$STEP']['config_sha256'])")" ] || ok=0
[ "$(git status --porcelain --untracked-files=no | wc -l)" = "0" ] || ok=0
if [ "$STEP" != "smoke" ]; then
  [ "$(sha256sum data/state_banks/poc_v2.jsonl | cut -d' ' -f1)" = "$(python3 -c "import json;print(json.load(open('$M'))['bank_sha256'])")" ] || ok=0
fi
echo "=== step $STEP config $CFG host $(hostname) gpu $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>&1)" >> $LOG
echo "=== interpreter $HFPY: $($HFPY -c 'import torch,transformers,accelerate,bitsandbytes as b;print(torch.__version__,transformers.__version__,accelerate.__version__,b.__version__)' 2>&1)" >> $LOG
echo "=== preflight ok=$ok commit $(git rev-parse HEAD) $(date -Is)" >> $LOG
if [ "$ok" != "1" ]; then echo "=== exit code PREFLIGHT-FAILED" >> $LOG; exit 3; fi
YES=$([ "$STEP" = "smoke" ] && echo "" || echo "--yes")
PYTHONPATH=src $HFPY -u -m state_interface.cli run --config $CFG --provider hf $YES >> $LOG 2>&1
rc=$?
echo "=== exit code $rc at $(date -Is) ===" >> $LOG
exit $rc
