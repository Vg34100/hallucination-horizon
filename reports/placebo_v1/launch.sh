#!/bin/bash
# Gridworld placebo v1 launcher (docs/placebo_v1/SPEC.md section 4). One step per invocation, each approved by hand.
#   bash reports/placebo_v1/launch.sh repro <log>   # step 1, 100 generations (~10 min)
#   bash reports/placebo_v1/launch.sh 2a <log>      # step 2a, only after step 1 PASS (1,000 generations, ~1.6 h)
#   bash reports/placebo_v1/launch.sh 2b <log>      # step 2b, only after step 1 FAIL (2,000 generations, ~3.2 h)
# HFPY selects the inference interpreter (default: the project .venv pinned to POC v2 versions; see SPEC section 3).
set -u
cd ~/dev/spatial_failure
STEP=${1:?step: repro|2a|2b}
LOG=${2:?log}
HFPY=${HFPY:-.venv/bin/python}  # project venv pinned by requirements-hf.lock.txt
M=reports/placebo_v1/launch_manifest.json
case $STEP in
  repro) KEY=repro ;;
  2a) KEY=keyorder ;;
  2b) KEY=fresh ;;
  *) echo "unknown step $STEP"; exit 2 ;;
esac
CFG=$(python3 -c "import json;print(json.load(open('$M'))['runs']['$KEY']['config'])")
RID=$(python3 -c "import json;print(json.load(open('$M'))['runs']['$KEY']['expected_run_id'])")
source reports/ops/gpu_guard.sh >> $LOG
ok=1
[ "$(sha256sum $CFG | cut -d' ' -f1)" = "$(python3 -c "import json;print(json.load(open('$M'))['runs']['$KEY']['config_sha256'])")" ] || ok=0
[ "$(sha256sum data/state_banks/poc_v2.jsonl | cut -d' ' -f1)" = "$(python3 -c "import json;print(json.load(open('$M'))['bank_sha256'])")" ] || ok=0
[ "$(git status --porcelain --untracked-files=no | wc -l)" = "0" ] || ok=0
if [ "$STEP" != "repro" ]; then
  R=reports/placebo_v1/repro_check.json
  [ -e $R ] || ok=0
  want=$([ "$STEP" = "2a" ] && echo True || echo False)
  [ -e $R ] && [ "$(python3 -c "import json;print(json.load(open('$R'))['PASS'])")" = "$want" ] || ok=0
fi
echo "=== step $STEP config $CFG expected run $RID" >> $LOG
echo "=== interpreter $HFPY: $($HFPY -c 'import torch,transformers,accelerate,bitsandbytes as b;print(torch.__version__,transformers.__version__,accelerate.__version__,b.__version__)' 2>&1)" >> $LOG
echo "=== preflight ok=$ok commit $(git rev-parse HEAD) $(date -Is)" >> $LOG
if [ "$ok" != "1" ]; then echo "=== exit code PREFLIGHT-FAILED" >> $LOG; exit 3; fi
PYTHONPATH=src $HFPY -u -m state_interface.cli run --config $CFG --provider hf --yes >> $LOG 2>&1
echo "=== exit code $? at $(date -Is) ===" >> $LOG
