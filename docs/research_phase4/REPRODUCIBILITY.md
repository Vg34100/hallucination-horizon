# Phase 4 reproducibility record (as of 2026-10-21)

The phase-3 record (`docs/research_phase3/REPRODUCIBILITY.md`) still applies to the earlier runs.

**Conventions**
* Raw run directories are git-ignored, read-only, SHA-256 checksummed (tracked manifests) and archived as tarballs.
* GPU Python: `~/dev/vidi/multi-modality/.venv/bin/python` (torch 2.11.0+cu128, transformers 5.17.0, bitsandbytes
  0.50.2).
* CPU analysis and tests: repo `.venv`; the full suite passed on 2026-10-20.
* GPU job register, launch and resume commands, and recovery rules: `reports/ops/JOBS.md`.

| run | launch commit | raw dir (read-only) | checksums | archive |
|---|---|---|---|---|
| wf3 pilot and prompt attribution | `b6ce12f` | `results/workflow_v3/{pilot,attribution}/…` | `reports/workflow_v3_pilot/raw_results.SHA256SUMS` | `~/pilot_archive/wf3_pilot_and_attribution_raw.tar.gz` |
| mechanism v2 pilot | `49f8899` | `results/state_interface/mechanism_v2_pilot/si_mech_v2_pilot_qwen14b-hf-dc10bda06f` | `reports/mechanism_v2_design/pilot_raw_results.SHA256SUMS` | `~/pilot_archive/si_mech_v2_pilot_qwen14b-hf-dc10bda06f_raw.tar.gz` |
| **workflow eval v1** (5,000) | `6a6e378` (session 1), `dc6d6d0` (resume) | `results/workflow_eval_v1/wf3_eval_v1_qwen14b-b1f8cf3169` | `reports/workflow_eval_v1/raw_results.SHA256SUMS` (+ `.archive`) | `~/pilot_archive/wf3_eval_v1_qwen14b-b1f8cf3169_raw.tar.gz` + log |
| Gemma 4 gate (sequential / batched, 200 each) | `49cbcbd` | `results/state_interface/final_competence/si_final_competence_gemma4{-hf-9898537708,_batched-hf-5851c7d52a}` | calibration only; logs in `reports/gemma4_replication/compat/` | — |
| **mechanism v2 main** (1,920) | `e1a25be` | `results/state_interface/mechanism_v2/si_mech_v2_qwen14b-hf-3b109d8eb9` | `reports/mechanism_v2_main/raw_results.SHA256SUMS` | `~/pilot_archive/si_mech_v2_qwen14b-hf-3b109d8eb9_raw.tar.gz` |

**Model loads**
* Qwen2.5-14B-Instruct @ `cf98f3b3…`:
  * fingerprint `d497f945…` for the wf3 runs (2,048 tokens);
  * the mechanism v2 runs use 1,536 tokens.
* Gemma 4 12B-it @ `707f0a3b…` (re-sharded, verified): fingerprint `d76481f6e554dfe4`.

**Interruption on 2026-10-16.**
* A WSL/Windows shutdown at 14:39 PDT stopped the workflow evaluation at 3,205/5,000.
* It was audited before resuming: contiguous complete prefix; seeds, prompt hashes and fingerprint correct.
* It was resumed with the identical command on 2026-10-21. No completed cell was regenerated, and the final
  verification passed.

## Re-running the checks (CPU only)

```bash
# workflow eval v1: integrity, frozen analysis, exploratory
R=results/workflow_eval_v1/wf3_eval_v1_qwen14b-b1f8cf3169; B=data/workflow_banks/workflow_eval_v1.jsonl
PYTHONPATH=src .venv/bin/python reports/workflow_v2_pilot/verify_pilot.py --run $R --bank $B --out /tmp/v.json
PYTHONPATH=src .venv/bin/python reports/workflow_eval_v1/analysis.py --run $R --bank $B --out /tmp/a.json
PYTHONPATH=src .venv/bin/python reports/workflow_eval_v1/exploratory.py --run $R --out /tmp/e.json

# Gemma gate reports
.venv/bin/python -m state_interface.cli final-gate --run results/state_interface/final_competence/si_final_competence_gemma4_batched-hf-5851c7d52a

# mechanism v2 main: integrity, frozen primary/secondary, supplementary S1-S5
M=results/state_interface/mechanism_v2/si_mech_v2_qwen14b-hf-3b109d8eb9
.venv/bin/python reports/phi4_replication/verify_run.py --run $M --expected-id si_mech_v2_qwen14b-hf-3b109d8eb9
PYTHONPATH=src .venv/bin/python -c "import json,sys; from state_interface.analysis.mechanism import analyze; print(json.dumps(analyze(sys.argv[1]), indent=1))" $M
PYTHONPATH=src .venv/bin/python reports/mechanism_v2_design/supplementary.py --run $M --out /tmp/s.json
```

## GPU checks (re-run only with approval)

```bash
# re-shard weight integrity (CPU, reads 23 GB)
python3 reports/gemma4_replication/verify_reshard.py --dst ~/models/gemma-4-12B-it-707f0a3b-resharded --out /tmp/r.json

# check-A diagnostic (about 5 GPU-min)
PYTHONPATH=src $HFPY reports/gemma4_replication/diag_check_a.py --config configs/gemma4/final_competence_gemma4.json --bank data/state_banks/final_competence_v1.jsonl --out /tmp/d.json
```
