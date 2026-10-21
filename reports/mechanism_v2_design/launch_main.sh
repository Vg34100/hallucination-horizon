#!/bin/bash
# Mechanism v2 MAIN (docs/mechanism_v2/EXPERIMENT_SPEC.md). Runs after the Gemma gate re-run; preflight against the
# frozen manifest; watchdog 4.25 h (cap 4 h projected; a run stopped by the watchdog is resumable but needs approval).
set -u
cd ~/dev/spatial_failure
HFPY=~/dev/vidi/multi-modality/.venv/bin/python
LOG=${1:?log}
# OPERATIONAL FIX 2026-10-21 (no scientific change): the original version waited on a Gemma gate log that did not
# exist yet (`ls` failed, GLOG was empty, and `grep` then blocked on stdin) and on nvidia-smi process listing, which is
# always empty under WSL. It is now a standalone job: it is launched by hand only after the previous GPU job is
# verified complete, and it refuses to start if another model process is running.
source reports/ops/gpu_guard.sh >> $LOG
M=reports/mechanism_v2_design/launch_manifest_main.json
ok=1
[ "$(sha256sum configs/mechanism_v2/mechanism_v2_qwen14b.json | cut -d' ' -f1)" = "$(python3 -c "import json;print(json.load(open('$M'))['config_sha256'])")" ] || ok=0
[ "$(sha256sum data/state_banks/mechanism_v1.jsonl | cut -d' ' -f1)" = "$(python3 -c "import json;print(json.load(open('$M'))['bank_sha256'])")" ] || ok=0
[ "$(git status --porcelain --untracked-files=no | wc -l)" = "0" ] || ok=0
[ ! -e results/state_interface/mechanism_v2/si_mech_v2_qwen14b-hf-3b109d8eb9/generations.jsonl ] || ok=0
echo "=== preflight ok=$ok commit $(git rev-parse HEAD) $(date -Is)" >> $LOG
if [ "$ok" != "1" ]; then echo "=== exit code PREFLIGHT-FAILED" >> $LOG; exit 3; fi
PYTHONPATH=src timeout 15300 $HFPY -u -m state_interface.cli run --config configs/mechanism_v2/mechanism_v2_qwen14b.json --provider hf --yes >> $LOG 2>&1
echo "=== exit code $? at $(date -Is) ===" >> $LOG
