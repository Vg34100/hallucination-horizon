# Rollout v1: closed-loop (full-episode) observation-interface experiment

Status: **frozen and approved for launch (2026-10-13).** Written before any rollout output from
a real model on the evaluation bank. **Pre-launch decision: no interim look** (see §6); the full
40-state run is launched in one session. Launch record: `launch_manifest.json`.

## 1. Question and estimand

**Question.** Does changing only the observation serialization change an agent's ability to
finish a complete task, when every serializer exposes the same environment information at
every step?

**Relation to POC v2.** POC v2 measured one decision at a fixed state. Here, once actions
differ, later states differ. Later states are **not matched** across serializers. The matched
unit is the **start state**: episodes that begin from the same start state under four
observation conditions are compared. The comparison is between closed-loop policies, not
matched decisions.

**Agent.** The frozen POC v2 interface, unchanged:

| setting | value |
|---|---|
| model | Qwen2.5-14B-Instruct @ `cf98f3b3…`, NF4/bf16, double quant |
| serializers | `natural_language@v2`, `json@v2`, `key_value@v2`, `predicates@v2` |
| prompt / parser | `brief_reasoning_final/v1` / strict `final_line/v1` |
| sampling | T = 0.7, top-p 0.95, max 1024 new tokens |
| sampler | `per_row_seeded_batch/v2`, batch size 5 |

`tests/test_rollouts.py::test_rollout_v1_config_reuses_frozen_poc_v2_interface` enforces
that these keys are identical to `configs/poc_v2/poc_v2_qwen14b.json`.

The agent is **memoryless**. At every step it receives a fresh single-turn prompt with the
current full state (y-up coordinates plus the exact legal-action set). No history is given.
This is the minimal closed loop of the POC v2 interface. History, memory and summaries are
separate later ablations.

## 2. Episode rules (`episode_rules/v1`, identical for every serializer)

| event | effect |
|---|---|
| legal parsed action | agent moves one cell (deterministic) |
| illegal parsed action (wall / boundary) | agent stays; **one step consumed**; logged `illegal` |
| unparseable output (strict parser) | agent stays; **one step consumed**; logged `parse_failure`. Never replaced by a move. |
| goal reached | episode ends immediately: **success** |
| step cap reached | episode ends: **failure** (`step_cap`) |
| provider / transport error | not a model outcome; no step consumed; the episode is suspended and replayed on resume with the same seeds |

* Step cap is `2·d0 + 4`, where `d0` is the start state's shortest-path distance: 10, 12, 14
  and 16 steps for d0 = 3–6.
* There is no other early termination. Loops and stalls are measured, not truncated.
* The full trajectory is logged, so success within any smaller budget (≤ cap) can be read
  from the same data (pre-specified budgets in §5).

Implementation: `src/state_interface/rollouts/engine.py` (pure, deterministic, unit-tested).

## 3. Sampling design: per-observation pools (`rollout_runner/v1`)

Because the policy is memoryless, a decision depends only on (start-state family, serializer,
current state).

* **Pool key.** Each (model, start state, serializer, current state) has a pool of
  independent samples.
* **Seeds.** Sample *i* has seed `sha256("{seed}|rollout|{model}|{start}|{serializer}|{state}|{i}")[:8] & 0x7FFFFFFF`.
* **Consumption.** Steps consume pool samples in order, each at most once. Episodes of a
  family run sequentially (episode 0, then 1).
* **Refills.** An empty pool is refilled with 5 samples in one batch of 5 independently
  seeded rows. This is **exactly the frozen POC v2 decoding path** (same prompt, batch size,
  sampler). Refill blocks are aligned ([0,5), [5,10), …).

**Validity.** The pool samples at one observation are i.i.d. draws from the policy. The index
a step consumes depends only on earlier consumption, never on unconsumed samples. So the
consumed sequence at each observation is i.i.d., and the episodes have the same joint law as
live querying ("stack of cards" construction). Episodes of a family are independent.

**Cost.** One batch serves up to 5 decisions at a repeatedly visited state: the start state
(both episodes), shared path cells and loops. This needs about 2× fewer batches than
per-decision querying at batch size 5, with no change to numerics. Unconsumed samples are kept
(`samples.jsonl`) and reported but never enter episode outcomes.

**Not used: multi-prompt batching.** Batching *different* prompts with padding would change
per-row numerics relative to the frozen path. It would need its own numerics audit. The
existing sampler was audited only for repeated samples of one prompt.

## 4. Evaluation states

`data/state_banks/rollout_v1.jsonl` has 40 start states; the bank SHA-256 is in its manifest
and the files are read-only. It was generated with the same generator and settings as the
POC v2 bank:

* grid sizes 4×4 to 5×5; wall densities 0.10/0.15/0.20; branching 2–3;
* detour fraction 0.35, tied fraction 0.25, unique-optimal states balanced by direction;
* **new seed 20261013**;
* **d0 restricted to 3–6** (POC v2 used 2–6), so that every episode needs at least 3 decisions;
* **every earlier bank excluded**, including `poc_v2`. No state was chosen using any model
  output; POC v2 high-sensitivity states were not used.

Composition:

| property | counts |
|---|---|
| class × tie | 26 direct, 14 detour; 31 unique-optimal, 9 tied |
| d0 | 3 → 8, 4 → 12, 5 → 14, 6 → 6 |

**Coverage caveat.** With 14 detour and 9 tied start states, subset results are descriptive
only.

**Run order.** The first 20 start states form a deterministic stratified subset (difficulty
class × tie, largest remainder, no RNG). The other 20 follow in bank order. This allows the
pre-specified interim look in §6.

## 5. Outcomes and pre-specified analysis (`rollout_analysis/v1`)

The unit is the start state. Every number is a mean over start states of a per-(state,
serializer) cell mean. CIs are 95% percentile bootstraps resampling start states (B = 2000).
Tests are state-stratified permutation tests, permuting the 8 episodes of a start state across
serializer labels (1000 permutations; minimum p ≈ 0.001). Each block uses its own RNG stream.

**PRIMARY (single test).** Format main effect on episode success.
* Statistic: `T = Σ_a (S_a − S̄)²`, where `S_a` is serializer *a*'s state-averaged success rate.
* Test: one-sided state-stratified permutation test at α = 0.05.
* Reported with each serializer's success rate (CI) and the max−min range. The range is
  descriptive; the plug-in range is biased upward.

The primary was chosen before data for two reasons. A benchmark's success rate is the quantity
evaluations report. And in the design simulation (§7) this test had higher power than the
success-excess statistic.

**SECONDARY (pre-specified):**

| id | measure |
|---|---|
| S1 | **Success excess disagreement**: the POC v2 estimand applied to binary success (cross − same). Population value `(1/6)·Σ_{a<b}(s_a − s_b)²`. CI and permutation p. |
| S2 | All six paired success-rate differences (CIs). NL contrasts are confounded by NL calibration (§9). |
| S3 | **SPL**, success weighted by path length: `S·d0/max(d0, steps)`, after Anderson et al. 2018. By serializer, paired differences, format-effect permutation p. |
| S4 | Success within budgets d0, d0+2, d0+4 and the cap. |
| S5 | Normalised steps used, `n_steps/d0`. Failures count the full cap, a restricted-mean time-to-goal. |
| S6 | Normalised final distance, `final distance/d0`. |
| S7 | Process measures: illegal-step, parse-failure-step and optimal-step fractions; episodes with ≥1 illegal action, ≥1 parse failure, ≥1 revisit (loop), or a stall ≥3; step-cap terminations. |
| S8 | Exact-trajectory excess disagreement on action sequences, with permutation p. |
| S9 | **Fresh-state single-step replication.** The frozen POC v2 matched-state analysis (`analyze_model`) on the first 5 pool samples at each start state. Fresh-state replication of the POC v2 estimand on 40 new states, with the same decoding path. |
| S10 | Extra steps **among successful episodes only**. DESCRIPTIVE; not failure-sensitive, because a format that fails hard episodes can look efficient here. |

**Subsets (descriptive):** start-state unique vs tied and direct vs detour. Success rates and
the primary statistic with its permutation p.

**Failure-sensitive metrics are primary.** Success, SPL, budgeted success, steps used with the
cap for failures, and final distance all count failures. Mean path length among successes is
never used for inference.

**Interpretation rules (fixed now):**
* **Positive.** A significant primary result means formats change closed-loop task success
  for this model. It does not identify a "best" format (§9 confound). The effect size is the
  success-rate range and the paired differences.
* **Negative.** A null primary result with S9 positive means single-step sensitivity did not
  propagate to task success at this cap. That is also a reportable result.
* **Mechanism.** Analyses beyond §5 (e.g. axis confusion along trajectories, per-position
  policies from unconsumed pool samples) are EXPLORATORY and labelled as such.

## 6. Optional interim look (pre-specified Haybittle–Peto rule)

**Decision (2026-10-13, before launch): NOT taken.** The user chose to run all 40 start states
with no interim hypothesis test, no inspection of intermediate scientific results and no early
stopping. The stratified run order below is kept unchanged (it only affects the order in which
start states are run). The final primary test uses the full α = 0.05. The rule below is kept
for the record only.

After the first 20 start states (stratified prefix; the `--limit-states 20` session), the
primary test may be computed once with `rollout-analyze --first-states 20`. The run may stop
early only if **p ≤ 0.001** (1000 permutations, i.e. no permutation reaches the observed
statistic). Otherwise the run continues to 40 states, and the final primary test uses α = 0.05.
The interim spends at most 0.001 of α. No secondary result changes the stopping decision.
Whether to take the interim look is decided before launch: the recommendation is yes, to save
GPU time.

## 7. Power and compute (design simulation, no model calls)

Script: `reports/rollout_v1_design/power_sim.py`. Output:
`reports/rollout_v1_design/power_sim_results.json`.

**Behaviour model (an assumption).** Each reached position borrows the 5-sample category
frequencies of a random POC v2 state of the same (tied, detour) class. The same profile is
shared by all four serializers, which keeps POC v2's correlation and heterogeneity. Token
counts are resampled from the same cell. A refill costs 0.054 s × the longest of 5 outputs,
fit to the 800 POC v2 batches (mean batch 28.8 s). Start states come from a design-only bank
with a different seed.

Results (200 replicates; 200 permutations per replicate):

| design | scenario | power, primary | power, S1 | decisions | refill batches | GPU h (mean / p90) |
|---|---|---|---|---|---|---|
| 20 × 2 | full | 0.92 | 0.71 | 1357 | 536 | 3.9 / 4.3 |
| 30 × 2 | full | 1.00 | 0.87 | 2018 | 800 | 5.9 / 6.3 |
| **40 × 2** | full | **0.99** | 0.95 | 2710 | 1071 | **7.8 / 8.4** |
| 50 × 2 | full | 1.00 | 0.97 | 3392 | 1343 | 9.8 / 10.5 |
| 60 × 3 | full | 1.00 | 1.00 | 6101 | 2000 | 14.8 / 15.6 |
| 20 × 2 | attenuated (half the positions have no format effect) | 0.59 | 0.31 | 1221 | 504 | 3.3 / 3.7 |
| 30 × 2 | attenuated | 0.65 | 0.47 | 1821 | 757 | 4.9 / 5.3 |
| **40 × 2** | attenuated | **0.83** | 0.61 | 2447 | 1013 | **6.6 / 7.2** |
| 50 × 2 | attenuated | 0.87 | 0.66 | 3030 | 1260 | 8.2 / 8.7 |

Null scenario (every serializer uses the NL profile, 200 replicates): the primary test
rejected in 0.04 / 0.08 / 0.03 / 0.02 of replicates at 30×2 / 40×2 / 50×2 / 60×3, and S1 in
0.02–0.03. The Monte Carlo SE is about 0.015, and a permutation test is exact under
exchangeability, so 0.08 is within chance.

Simulated success rates under the full scenario (NL 0.90, JSON 0.61, KV 0.72, Pred 0.57) are
**model predictions from POC v2, not results**. Real trajectories can concentrate on
particular error modes that a uniform category-to-action mapping does not reproduce. A tighter
cap (2·d0+2) saved only about 5% of GPU time, so the proposed 2·d0+4 is kept.

**Chosen design: 40 start states × 4 serializers × 2 episodes = 320 episodes.**

| | estimate |
|---|---|
| decisions | about 2,450–2,700 |
| generated samples | about 5,100–5,400 |
| output tokens | about 2.0 M |
| GPU time | **about 6.5–8.5 h**, plus about 1 min model load |
| interim at 20 states | about 3.3–4.3 h |
| hard upper bound (every episode at its cap, no state ever revisited) | 4,128 decisions; not a realistic scenario |

**The user's 50 × 2 proposal** costs about 2 h more for little power gain under the full
scenario, and modest gain under the attenuated one. 40 × 2 with the interim look is the
recommended trade-off.

**Peak GPU memory** is expected to match POC v2 (10.6 GB allocated; about 14.4 GB whole-card
including other processes). The batch size and prompt lengths are the same.

## 8. Reproducibility, resume, logging

* **Run id.** Content-addressed: bank hash, serializers, template, parser, seed, seed formula,
  rollout rules, model settings. A changed config cannot be appended to an existing run.
* **Run files.**
  * `config.json`
  * `states.jsonl` (start states with `run_order`)
  * `prompts.jsonl` (every rendered observation; each reached state is certified equivalent
    across the four serializers when first reached)
  * `samples.jsonl` (append-only; full generation records incl. raw output and token ids)
  * `steps.jsonl` (one record per step)
  * `episodes.jsonl` (one summary per episode)
  * `sessions.jsonl`
* **Resume.** Re-run the same command. Every episode is replayed deterministically from stored
  samples, each replayed step is checked against `steps.jsonl` (`ReplayMismatch` on any
  difference), and only missing pool blocks are generated. Tests check that an interrupted run
  (staged sessions plus a simulated outage at the start of a family and mid-episode) ends with
  steps, episodes and ok samples identical to an uninterrupted run.
* **Raw data.** The raw run is treated like POC v2: read-only, SHA-256 manifest, archive.
  Analysis is written to a separate directory with `--out`.

## 9. Known confounds and limitations (stated before data)

* **NL calibration confound.** The interface was calibrated on natural language, so NL vs
  structured contrasts are not a fair format ranking. The primary test is an omnibus test, not
  a ranking.
* **Single model.** Qwen2.5-14B, NF4. Generality needs the replication in `REPLICATION_PLAN.md`.
* **Memoryless agent.** With no history, an agent can loop without "knowing" it. This is the
  closed loop of the frozen interface, not a general agent architecture.
* **Small environment.** Short horizons (d0 3–6) and small grids. Results do not transfer
  automatically to long-horizon tasks.
* **Assumed effect size.** The power simulation assumes POC v2-like behaviour at every reached
  state.
