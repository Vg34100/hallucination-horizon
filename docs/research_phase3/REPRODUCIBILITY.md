# Phase 3 reproducibility record (as of 2026-10-15)

* All raw run directories are git-ignored, read-only, SHA-256 checksummed (tracked manifests) and archived as
  tarballs.
* Python for GPU runs: `~/dev/vidi/multi-modality/.venv/bin/python` (torch 2.11.0+cu128, transformers 5.17.0,
  bitsandbytes 0.50.2).
* Repo `.venv`: CPU analysis and tests (393 passed, 1 skipped on 2026-10-15).

| run | launch commit | raw dir (read-only) | checksums | archive |
|---|---|---|---|---|
| Phi-4 POC v2 replication | `b5d1cc4` | `results/state_interface/phi4_replication/si_poc_v2_phi4-hf-7361c55817` | `docs/phi4_replication/raw_results.SHA256SUMS` | `~/phi4_archive/` |
| workflow `wf2` pilot | `20a91cf` (clean) | `results/workflow_v2/pilot/wf2_pilot_qwen14b-2b78db5048` | `reports/workflow_v2_pilot/raw_results.SHA256SUMS` | `~/pilot_archive/wf2_pilot_qwen14b-2b78db5048_raw.tar.gz` |
| mechanism v1 pilot | `4f3e253` | `results/state_interface/mechanism_v1_pilot/si_mech_v1_pilot_qwen14b-hf-08f86b3d26` | `reports/mechanism_v1_design/pilot_raw_results.SHA256SUMS` | `~/pilot_archive/si_mech_v1_pilot_qwen14b-hf-08f86b3d26_raw.tar.gz` |

**Model loads.**
* Qwen2.5-14B-Instruct @ `cf98f3b3…`: load fingerprint `cb0f3a0f482636fb`, identical across POC v2, the workflow
  pilot and the mechanism pilot.
* Phi-4 @ `2db69c1c…`.
* All runs used NF4/bf16, `per_row_seeded_batch/v2` batch 5, T 0.7, top-p 0.95, 1,024 tokens.

## Re-running the checks (CPU only)

```bash
# Phi-4: integrity + frozen analysis + cross-model
python reports/phi4_replication/verify_run.py --run results/state_interface/phi4_replication/si_poc_v2_phi4-hf-7361c55817 --expected-id si_poc_v2_phi4-hf-7361c55817
python reports/phi4_replication/cross_model.py --qwen results/state_interface/poc_v2/si_poc_v2_qwen14b-hf-db1b8c434b --phi4 results/state_interface/phi4_replication/si_poc_v2_phi4-hf-7361c55817 --out /tmp/cross_model.json

# workflow pilot: integrity, frozen P1-P4, descriptive analysis, exploratory diagnosis
R=results/workflow_v2/pilot/wf2_pilot_qwen14b-2b78db5048; B=data/workflow_banks/workflow_calib_v2.jsonl
PYTHONPATH=src python reports/workflow_v2_pilot/verify_pilot.py --run $R --bank $B --out /tmp/wf_verify.json
PYTHONPATH=src python -m state_interface.workflow.cli pilot-check --run $R --bank $B
PYTHONPATH=src python -m state_interface.workflow.cli analyze --run $R --out /tmp/wf_analysis.json
PYTHONPATH=src python reports/workflow_v2_pilot/diagnose_failures.py --run $R --out /tmp/wf_diag.json

# mechanism pilot: integrity, frozen go rule, re-parse + descriptive analysis
M=results/state_interface/mechanism_v1_pilot/si_mech_v1_pilot_qwen14b-hf-08f86b3d26
python reports/phi4_replication/verify_run.py --run $M --expected-id si_mech_v1_pilot_qwen14b-hf-08f86b3d26
python reports/mechanism_v1_design/pilot_check.py --run $M --out /tmp/mech_check.json
PYTHONPATH=src python reports/mechanism_v1_design/pilot_diagnose.py --run $M --out /tmp/mech_diag.json

# raw-data integrity
sha256sum -c reports/workflow_v2_pilot/raw_results.SHA256SUMS reports/mechanism_v1_design/pilot_raw_results.SHA256SUMS
(cd results/state_interface/phi4_replication/si_poc_v2_phi4-hf-7361c55817 && sha256sum --ignore-missing -c ../../../../docs/phi4_replication/raw_results.SHA256SUMS)   # manifest paths are relative to the run dir
```

The tracked outputs of these commands are in:
* `reports/workflow_v2_pilot/*.json`;
* `reports/mechanism_v1_design/pilot_*.json`;
* `reports/phi4_replication/`.
