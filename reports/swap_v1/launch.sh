#!/bin/bash
# Single-swap study v1 launcher (docs/swap_v1/SPEC.md section 4). One step per invocation, each approved by hand.
# Every step runs on the SAME machine as order v1 stage A (luso). Never mix rows from different machines.
#   bash reports/swap_v1/launch.sh repro <log>  # step 1: json@v2 on 20 states, 100 generations
#   bash reports/swap_v1/launch.sh 2a <log>     # step 2a, only after a committed step-1 PASS: 4 swap arms, 4,000 gens
#   bash reports/swap_v1/launch.sh 2b <log>     # step 2b, only after a committed step-1 FAIL: 6 arms, 6,000 gens
# Wrap it in gpu-queue on a shared GPU. HFPY selects the interpreter (default: the project .venv).
set -u
cd "$(dirname "$0")/../.."
STEP=${1:?step: repro|2a|2b}
LOG=${2:?log}
HFPY=${HFPY:-.venv/bin/python}
M=reports/swap_v1/launch_manifest.json
RC=reports/swap_v1/repro_check.json
case $STEP in repro|2a|2b) ;; *) echo "unknown step $STEP"; exit 2 ;; esac
CFG=$(python3 -c "import json;print(json.load(open('$M'))['runs']['$STEP']['config'])")
source reports/ops/gpu_guard.sh >> $LOG
ok=1
[ "$(sha256sum $CFG | cut -d' ' -f1)" = "$(python3 -c "import json;print(json.load(open('$M'))['runs']['$STEP']['config_sha256'])")" ] || ok=0
[ "$(git status --porcelain --untracked-files=no | wc -l)" = "0" ] || ok=0
[ "$(sha256sum data/state_banks/poc_v2.jsonl | cut -d' ' -f1)" = "$(python3 -c "import json;print(json.load(open('$M'))['bank_sha256'])")" ] || ok=0
if [ "$STEP" = "repro" ]; then
  [ ! -e $RC ] || ok=0   # step 1 is never repeated
else
  git ls-files --error-unmatch $RC >/dev/null 2>&1 || ok=0
  WANT=$([ "$STEP" = "2a" ] && echo True || echo False)
  [ "$(python3 -c "import json;print(json.load(open('$RC'))['PASS'])" 2>/dev/null)" = "$WANT" ] || ok=0
fi
echo "=== step $STEP config $CFG host $(hostname) gpu $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>&1)" >> $LOG
echo "=== interpreter $HFPY: $($HFPY -c 'import torch,transformers,accelerate,bitsandbytes as b;print(torch.__version__,transformers.__version__,accelerate.__version__,b.__version__)' 2>&1)" >> $LOG
echo "=== preflight ok=$ok commit $(git rev-parse HEAD) $(date -Is)" >> $LOG
if [ "$ok" != "1" ]; then echo "=== exit code PREFLIGHT-FAILED" >> $LOG; exit 3; fi
PYTHONPATH=src $HFPY -u -m state_interface.cli run --config $CFG --provider hf --yes >> $LOG 2>&1
rc=$?
echo "=== exit code $rc at $(date -Is) ===" >> $LOG
exit $rc
