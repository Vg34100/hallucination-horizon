# Session summary and handoff: 2026-10-13

This is for the next Claude or Codex session. Read `AGENTS.md`, then this file, then
`EXPERIMENT_SPEC.md`, `REPLICATION_PLAN.md` and `PAPER_STRATEGY.md` in this directory.

## State of the project

* **POC v2 is complete and frozen.**
  * Run: `results/state_interface/poc_v2/si_poc_v2_qwen14b-hf-db1b8c434b`. Read-only;
    checksums in `docs/poc_v2/raw_results.SHA256SUMS`; archive at
    `~/poc_v2_archive/…_raw.tar.gz`.
  * Report: `reports/poc_v2/RESULTS_REPORT.md`.
  * Re-verified this session: all 5 raw checksums OK, and every pre-existing file under
    `reports/poc_v2`, `configs/poc_v2`, `docs/poc_v2` and `data/state_banks` is
    byte-identical to its state at session start.
* **Confirmed numbers** (from `reports/poc_v2/analysis_frozen/summary.json`):

  | measure | value |
  |---|---|
  | same-serializer disagreement | 0.356 |
  | cross-serializer disagreement | 0.417 |
  | excess | +0.061 [0.046, 0.077], p = 0.001 (minimum attainable) |
  | decision-quality excess | +0.058 [0.043, 0.075] |
  | well-formed-only excess | +0.064 [0.048, 0.080] |

  Optimal rate by serializer: NL 0.834, JSON 0.696, KV 0.699, Pred 0.602.
* **Limitations, unchanged.**
  * One model family.
  * Single-step decisions only.
  * NL-calibrated interface.
  * The axis-confusion mechanism is exploratory.
  * Overlap with Wong et al. (TMLR 2026; see `PAPER_STRATEGY.md`).

## Done this session (all uncommitted; branch `poc-v2-frozen`, HEAD 5177080)

**Code.** New package `src/state_interface/rollouts/`:

| module | contents |
|---|---|
| `engine.py` | `episode_rules/v1`: transitions, termination, per-episode summaries |
| `config.py` | rollout config (strict; reuses the experiment config) |
| `runner.py` | per-observation sample pools on the frozen batched path; content-addressed run ids; deterministic replay; resume; `ReplayMismatch` check; stratified interim ordering |
| `stats.py` | state-stratified permutation tests, success excess |
| `analysis.py` | `rollout_analysis/v1`: primary, S1–S10, subsets, pool usage |

**CLI.**
* New commands: `rollout-run` and `rollout-analyze` (`--out`, `--first-states`).
* Existing bank, serializer and model commands now also accept rollout configs.
* No change to any existing command's behaviour.

**Configs.**
* `configs/rollout_v1/rollout_v1_qwen14b.json`: the experiment. Interface keys are identical
  to POC v2, and a test enforces this.
* `configs/rollout_v1/rollout_v1_smoke.json`: infrastructure smoke only.

**Bank.** `data/state_banks/rollout_v1.jsonl`, 40 fresh start states, read-only. SHA-256
`09bcf760…381b`. It excludes every earlier bank including `poc_v2`, and validation passed
160/160 round trips.

**Tests.** `tests/test_rollouts.py`, 25 tests. The full suite is **361 passed, 1 skipped**
(repo venv, no torch). It covers:
* moves, walls and boundary;
* parse failures (no fallback);
* loops, stalls, the cap, and immediate goal termination;
* determinism;
* pool seeds;
* whole-batch refills with distinct seeds;
* certification of every reached state;
* resume after staged sessions and after a simulated outage at the start of a family and
  mid-episode (identical to an uninterrupted run);
* tamper detection and identity mismatch;
* the analysis against a manual computation;
* the CLI end to end;
* the frozen-interface identity with POC v2;
* the stratified interim prefix.

**Design simulation.** `reports/rollout_v1_design/power_sim.py` (CPU only). Results are in
`power_sim_results.json` and `power_sim_cap2d2.json`.

**Fake-provider smoke.** The full 40 × 4 × 2 design ran on the fake oracle in seconds, and the
analysis took 5 s. Output in `results/state_interface/rollout_v1_fake_smoke/`; not evidence.

**Real-model infrastructure smoke** (calibration state `calibration_v1`[0]; NOT paper data;
not to be interpreted):

| check | result |
|---|---|
| run | `results/state_interface/rollout_v1_smoke/si_rollout_v1_smoke-hf-a9ba7cfd0b` |
| output | 4 episodes, 50 samples |
| batches | 10 refills, all full batches of 5 real rows on `per_row_seeded_batch/v2` |
| parsing | 50/50 parsed, all stopped on EOS |
| GPU time | 3.4 min (mean batch 16.2 s; mean 243 output tokens) |
| peak memory | 10.04 GB allocated |
| replay | re-running from the stored samples with a provider that refuses to generate reproduced all episodes exactly |

**Docs.**
* `docs/rollout_v1/`: spec, replication plan, paper strategy (bibliography verified), this
  summary.
* README: status line and a rollout section.

## Next actions (in order; each needs the user's approval)

1. **Commit** the rollout code, configs, bank and docs, so the launch is recorded against a
   clean tree. Never commit `results/`. Then write `docs/rollout_v1/launch_manifest.json`
   with the hashes below, as was done for POC v2.
2. **Launch rollout v1** (about 6.5–8.5 GPU-hours; stage 1 = 20 stratified start states,
   about 3.3–4.3 h).
3. **Archive and hash the raw rollout run**, then analyse into a separate directory.
4. **Phi-4 replication** (download about 29 GB). First the gate on a fresh calibration bank,
   then 4,000 generations on `poc_v2` (`REPLICATION_PLAN.md`).

## Launch decision (2026-10-13, later the same day)

The user approved the full run and decided **against** the interim look. The full 40-state run is
launched in one session, in a detached tmux session, with no `--limit-states`; intermediate
scientific results are not inspected. See `launch_manifest.json` for the frozen commit and hashes.
The staged commands below are superseded.

## Exact launch commands (as originally planned; superseded by the decision above)

```bash
cd ~/dev/spatial_failure
HFPY=~/dev/vidi/multi-modality/.venv/bin/python
# expected run id: si_rollout_v1_qwen14b-hf-056a3a03d9
# identity hash 056a3a03d9e713a830402cbcab4aa297947fafbbdb52251459721dfb6432a755
# config sha256 30ed3ca7465555792aac7baba8ab6cdc3475edb62d35a3c8aab4fb13f0e27788
# bank   sha256 09bcf76034a5389438df81d2bfb4ae09f41bdabb5b4abdc15d41edecbf9b381b
python -m pytest -q                                   # must pass
# stage 1: stratified first 20 start states
PYTHONPATH=src $HFPY -m state_interface.cli rollout-run --config configs/rollout_v1/rollout_v1_qwen14b.json \
    --provider hf --yes --limit-states 20 2>&1 | tee rollout_v1_stage1.log
# optional pre-specified interim look (stop only if p <= 0.001):
python -m state_interface.cli rollout-analyze --run results/state_interface/rollout_v1/si_rollout_v1_qwen14b-hf-056a3a03d9 \
    --first-states 20 --out results/state_interface/rollout_v1_analysis/interim20
# stage 2: the remaining 20 (completed episodes are replayed, never regenerated)
PYTHONPATH=src $HFPY -m state_interface.cli rollout-run --config configs/rollout_v1/rollout_v1_qwen14b.json \
    --provider hf --yes 2>&1 | tee rollout_v1_stage2.log
# final pre-specified analysis, outside the raw run
python -m state_interface.cli rollout-analyze --run results/state_interface/rollout_v1/si_rollout_v1_qwen14b-hf-056a3a03d9 \
    --out results/state_interface/rollout_v1_analysis/final
```

An interrupted session resumes with the identical command.

## Blockers and open decisions

* **Interim look.** Decide before launch whether to take it. The spec recommends yes, with the
  Haybittle–Peto p ≤ 0.001 rule.
* **Uncommitted work.** If the run is launched before committing, `sessions.jsonl` will record
  `dirty: true`. That is harmless (the content-addressed identity guards the science) but
  less clean.
* **Second off-machine copy of the POC v2 archive.** Still pending; it is the user's action.
* **Phi-4 download.** Needs approval. `input_audit.py` needs a model-specific
  special-token table (tooling only).
* **Untracked root file.** `poc_v2_run.log` is still untracked in the repo root.
