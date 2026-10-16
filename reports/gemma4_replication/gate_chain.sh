#!/bin/bash
# Gemma 4 12B-it compatibility + competence gate chain (CALIBRATION ONLY; docs/gemma4_replication/EXPERIMENT_SPEC.md §3).
# Sequential, one GPU job at a time: sampler checks (A/C/D/E) -> batch numerics -> sequential gate -> batched gate.
set -u
cd ~/dev/spatial_failure
HFPY=~/dev/vidi/multi-modality/.venv/bin/python
D=results/state_interface/gemma4_compat
mkdir -p $D
echo "=== start $(date -Is) commit $(git rev-parse HEAD) dirty=$(git status --porcelain | grep -v '^??' | wc -l)"
PYTHONPATH=src $HFPY -u -m state_interface.benchmarks.batching --config configs/gemma4/final_competence_gemma4_batched.json \
  --bank data/state_banks/final_competence_v1.jsonl --out $D/batching_benchmark > $D/batching_benchmark.log 2>&1
echo "=== batching exit $? $(date -Is)"
PYTHONPATH=src $HFPY -u -m state_interface.benchmarks.batch_numerics --config configs/gemma4/final_competence_gemma4.json \
  --bank data/state_banks/final_competence_v1.jsonl --n-states 4 --out $D/batch_numerics > $D/batch_numerics.log 2>&1
echo "=== numerics exit $? $(date -Is)"
for c in final_competence_gemma4 final_competence_gemma4_batched; do
  PYTHONPATH=src $HFPY -u -m state_interface.cli run --config configs/gemma4/$c.json --provider hf > $D/$c.run.log 2>&1
  echo "=== $c run exit $? $(date -Is)"
  RUN=$(grep -o "results/state_interface/final_competence/si_final_competence_gemma4[a-z_]*-hf-[0-9a-f]*" $D/$c.run.log | head -1)
  echo "RUN=$RUN"
  .venv/bin/python -m state_interface.cli analyze --run $RUN > $D/$c.analyze.log 2>&1
  .venv/bin/python -m state_interface.cli final-gate --run $RUN > $D/$c.gate.log 2>&1
  echo "=== $c gate exit $? (0=PASS, 3=FAIL) $(date -Is)"
done
echo "=== exit code ALL-DONE $(date -Is)"
