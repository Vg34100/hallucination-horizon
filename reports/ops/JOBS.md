# GPU job register (operational; updated 2026-10-21)

**Rules**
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
| 1 | workflow eval v1 (5,000 generations) | `results/workflow_eval_v1/wf3_eval_v1_qwen14b-b1f8cf3169` | `~/pilot_logs/wf3_eval_v1_20261016_120439.log` | `tmux new -d -s wf_eval "bash reports/workflow_eval_v1/launch.sh ~/pilot_logs/wf3_eval_v1_20261016_120439.log"` | interrupted 2026-10-16 14:39 at 3,205 rows; resumed 2026-10-21 10:06 |
| 2 | Gemma 4 gate chain, attempt 2 | `results/state_interface/final_competence/si_final_competence_gemma4{,_batched}-hf-<new>` and `results/state_interface/gemma4_compat/` | `~/pilot_logs/gemma4_gate_<ts>.log` | `tmux new -d -s gemma_gate "bash reports/gemma4_replication/launch_gate.sh <log>"` | after job 1 |
| 3 | mechanism v2 main (1,920 generations) | `results/state_interface/mechanism_v2/si_mech_v2_qwen14b-hf-3b109d8eb9` | `~/pilot_logs/mech_v2_main_<ts>.log` | `tmux new -d -s mech_main "bash reports/mechanism_v2_design/launch_main.sh <log>"` | after job 2. The preflight refuses an existing `generations.jsonl`, so resuming after an interruption needs explicit approval and the bare runner command from `launch_main.sh` |
| 4 | Gemma POC v2 replication (4,000 generations) | expected `si_poc_v2_gemma4-hf-978c2f2f68` | — | only if the gate passes on both paths and the projection is ≤ 8 h (otherwise ask) | not started |

**Superseded:**
* `reports/gemma4_replication/queue_gate_after_wf_eval.sh`, which waited on another job's log.
* The original wait lines of `launch_main.sh`: an `ls` on a not-yet-existing log, after which `grep` read stdin.
