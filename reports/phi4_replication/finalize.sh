#!/usr/bin/env bash
# Post-completion procedure for the Phi-4 replication (docs/phi4_replication/EXPERIMENT_SPEC.md §4-5).
# CPU only. Refuses to do anything unless the run is complete and verified. Never modifies raw data except
# making it read-only. Analysis runs in a separate workspace via read-only symlinks, as for POC v2.
#
#   bash reports/phi4_replication/finalize.sh
set -euo pipefail
cd ~/dev/spatial_failure
# Paths can be overridden for a dry run on a scratch copy (tested that way); defaults are the real run.
RID=${RID:-si_poc_v2_phi4-hf-7361c55817}
R=${R:-results/state_interface/phi4_replication/$RID}
LOG=${LOG:-~/phi4_logs/phi4_poc_20261014_222546.log}
DOCS=${DOCS:-docs/phi4_replication}
ARCH=${ARCH:-~/phi4_archive}
ANA=${ANA:-results/state_interface/phi4_replication_analysis}
XOUT=${XOUT:-reports/phi4_replication/cross_model.json}
MOUT=${MOUT:-reports/phase3_offline/mitigation_phi4_poc_v2.json}
PY=.venv/bin/python
if [ -z "${DRY_RUN_SCRATCH:-}" ] && pgrep -f "state_interface.cli run --config configs/phi4/poc_v2_phi4.json" >/dev/null; then
  echo "Phi-4 run still in progress; nothing done."; exit 2
fi
# 1. verify (counts, statuses, seeds, identity, uniform settings, exit code 0)
$PY reports/phi4_replication/verify_run.py --run $R --expected-id $RID --log $LOG > $DOCS/run_verification.json \
  || { cat $DOCS/run_verification.json; echo "VERIFICATION FAILED: stop (resume with the launch command if incomplete)"; exit 3; }
# 2. read-only + checksums + archive
chmod a-w $R/* && chmod a-w $R
(cd $R && sha256sum config.json generations.jsonl prompts.jsonl sessions.jsonl states.jsonl) > $DOCS/raw_results.SHA256SUMS
mkdir -p $ARCH
tar -czf $ARCH/phi4_${RID}_raw.tar.gz -C $(dirname $R) $RID
(cd $ARCH && sha256sum phi4_${RID}_raw.tar.gz) >> $DOCS/raw_results.SHA256SUMS
cp $LOG $ARCH/
# 3. frozen analysis (poc_analysis/v4, config defaults: B=2000, 1000 permutations) in a separate workspace
W=$ANA/$RID
mkdir -p $W
for f in config.json generations.jsonl prompts.jsonl sessions.jsonl states.jsonl; do ln -sfn "$(realpath "$R/$f")" "$W/$f"; done
$PY -m state_interface.cli analyze --run $W > $ANA/$RID.analyze_stdout.txt
# 4. pre-specified cross-model analysis, then the exploratory mitigation script (unchanged)
$PY reports/phi4_replication/cross_model.py --qwen results/state_interface/poc_v2/si_poc_v2_qwen14b-hf-db1b8c434b \
  --phi4 $R --out $XOUT > /dev/null
$PY reports/phase3_offline/mitigation.py --run $R --out $MOUT > /dev/null
# 5. confirm raw data unchanged by the analysis
SUMS=$(realpath $DOCS/raw_results.SHA256SUMS)
(cd $R && head -5 $SUMS | sha256sum -c)
echo "DONE: report at $W/analysis/report.md; cross-model at $XOUT"
