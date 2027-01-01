# GPU job register (operational; updated 2026-10-21)

**Rules**
* Since 2026-12-27 every GPU job goes through the machine-wide queue `gpu-queue` (`~/.local/bin/gpu-queue`, shared
  with other projects): `tmux new -d -s <name> "gpu-queue run <name> --need-gb 13 -- bash <launch script> ..."`.
  Check it with `gpu-queue status`.
* One model process at a time. `reports/ops/gpu_guard.sh` refuses to start a job if any
  `state_interface…cli`/`benchmarks` process is running. Under WSL, `nvidia-smi --query-compute-apps` lists no
  processes and must not be used as a busy check.
* Every job is its own detached tmux session. There is **no chained queue**: the next job is launched by hand only
  after the previous log ends in an explicit `=== exit code` line, and only after that run has been verified.
* On any interruption (for example a WSL or Windows restart):
  1. run `tmux ls`, then `pgrep -af state_interface` (both should be empty);
  2. verify the partial run (the contiguous prefix, seeds, prompt hashes, fingerprint) before resuming with the
     **identical** command;
  3. never delete or regenerate completed cells.
* The runners skip completed cells and seed each row independently, so a resumed run is identical to an
  uninterrupted one.

| # | job | run id | log | launch / resume command | status |
|---|---|---|---|---|---|
| 1 | workflow eval v1 (5,000 generations) | `results/workflow_eval_v1/wf3_eval_v1_qwen14b-b1f8cf3169` | `~/pilot_logs/wf3_eval_v1_20261016_120439.log` | `tmux new -d -s wf_eval "bash reports/workflow_eval_v1/launch.sh ~/pilot_logs/wf3_eval_v1_20261016_120439.log"` | **DONE** 2026-10-21 13:03 (exit 0; verified; archived). Interrupted 10-16 at 3,205 rows, resumed 10-21 10:06 |
| 2 | Gemma 4 gate chain, attempt 2 | `results/state_interface/final_competence/si_final_competence_gemma4{,_batched}-hf-<new>` and `results/state_interface/gemma4_compat/` | `~/pilot_logs/gemma4_gate_20261021_130551.log` | `tmux new -d -s gemma_gate "bash reports/gemma4_replication/launch_gate.sh <log>"` | **DONE** 2026-10-21 16:21; PASS both paths. Check-A diagnostic `~/pilot_logs/gemma4_diagA_20261021_162241.log` |
| 3 | mechanism v2 main (1,920 generations) | `results/state_interface/mechanism_v2/si_mech_v2_qwen14b-hf-3b109d8eb9` | `~/pilot_logs/mech_v2_main_20261021_162750.log` | `tmux new -d -s mech_main "bash reports/mechanism_v2_design/launch_main.sh <log>"` | **DONE** 2026-10-21 19:14 (exit 0; verified; archived). The preflight refuses an existing `generations.jsonl`, so resuming after an interruption needs explicit approval and the bare runner command from `launch_main.sh` |
| 4 | Gemma POC v2 replication (4,000 generations) | expected `si_poc_v2_gemma4-hf-978c2f2f68` | — | `tmux new -d -s gemma_rep "bash -c 'source reports/ops/gpu_guard.sh; PYTHONPATH=src ~/dev/vidi/multi-modality/.venv/bin/python -u -m state_interface.cli run --config configs/gemma4/poc_v2_gemma4.json --provider hf --yes'"` (resumable) | **NOT STARTED**: projected 9.8 h > 8 h; needs approval |
| 5 | gridworld placebo v1: step 1 repro (100), then step 2a (1,000) or 2b (2,000) | `si_placebo_v1_repro_qwen14b-hf-764a0fcaf7`, then `si_placebo_v1_qwen14b-hf-f0ddc92283` or `si_placebo_v1_fresh_qwen14b-hf-803659c19e` | — | `tmux new -d -s placebo "bash reports/placebo_v1/launch.sh <repro|2a|2b> <log>"` | Step 1 **DONE** 2026-12-27 17:31 (log `~/pilot_logs/placebo_repro_20261227_170828.log`; project `.venv`): **PASS**, 100/100 token-identical, same load fingerprint (`reports/placebo_v1/repro_check.json`). Step 1 took 22 min, not 10. Step 2a approved and started 21:33 via gpu-queue (`~/pilot_logs/placebo_2a_20261227_213309.log`); crashed 21:51 with CUDA 'unknown error' (dmesg: dxgkio_make_resident ENOMEM, likely VRAM pressure from outside the job) after 125/1000 rows, all ok, 25 complete cells. Re-queued with the identical command (`/home/pablo/pilot_logs/placebo_2a_resume_20261227_215211.log`) Resume **DONE** 2026-12-27 23:31 (exit 0, 1,000/1,000 ok). Analyzed: `reports/placebo_v1/RESULTS.md` |
| 6 | key-order study v1: smoke (135), stage A (6,000), stage B (3,000), all on ONE machine (planned luso) | `si_order_v1_A_qwen14b-hf-a16bc9b9f7`, `si_order_v1_B_qwen14b-hf-ae1f9f0136` | — | `gpu-queue run order-<step> --need-gb 13 -- bash reports/order_v1/launch.sh <smoke\|A\|B> <log>` | **NOT STARTED** (designed 2026-12-29, `docs/order_v1/SPEC.md`). luso set up 2026-12-29: `/mnt/scratch/nvme/prodriguezqu/spatial_failure`, venv OK (435 passed), model downloaded. Smoke OK 12-29 (about 11 s/gen). Stage A **DONE** 12-30 08:52 (6,000/6,000 ok; copied to PC; `reports/order_v1/RESULTS.md`). Stage B **DONE** 12-30 16:50 (3,000/3,000 ok; copied to PC). Full analysis in RESULTS.md |
| 7 | single-swap study v1 on luso: step 1 repro (100), then step 2a (4,000) or 2b (6,000) | `si_swap_v1_repro_qwen14b-hf-ad2d9e82af`, then `si_swap_v1_qwen14b-hf-9bcd7e8263` or `si_swap_v1_fresh_qwen14b-hf-f9dc8f0a59` | — | `gpu-queue run swap-<step> --need-gb 13 -- bash reports/swap_v1/launch.sh <repro\|2a\|2b> <log>` | Step 1 **DONE** 2026-12-31 01:33 on luso (14 min, log `~/pilot_logs/luso/swap_repro_20261231_011942.log`): **PASS**, 100/100 token-identical to order v1 stage A, same fingerprint (`reports/swap_v1/repro_check.json`). Step 2a approved 12-31; queued behind an SRQA job; first start 2027-01-01 00:34 exited 1 in 4 s before creating a run (tmux inherited another session's server env, so HF_HOME was unset and the model was not found). Re-queued 00:37 with env.sh sourced inside the tmux command (`/mnt/scratch/nvme/prodriguezqu/logs/swap_2a_20270101_003759.log`): **DONE** 2027-01-01 11:24 (4,000/4,000 ok; copied to PC, sha verified; `reports/swap_v1/RESULTS.md`) |

**Superseded:**
* `reports/gemma4_replication/queue_gate_after_wf_eval.sh`, which waited on another job's log.
* The original wait lines of `launch_main.sh`: an `ls` on a not-yet-existing log, after which `grep` read stdin.
