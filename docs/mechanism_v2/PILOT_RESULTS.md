# Experiment 5b: mechanism v2 re-pilot. RESULTS (calibration only; not paper evidence; does not test H1–H3)

**Verdict under the frozen go rule (`EXPERIMENT_SPEC.md` §5): GO.** G1–G4 all pass.

## 1. Provenance

| item | value |
|---|---|
| run | `results/state_interface/mechanism_v2_pilot/si_mech_v2_pilot_qwen14b-hf-dc10bda06f` (expected id ✔; read-only; `reports/mechanism_v2_design/pilot_raw_results.SHA256SUMS`; archive `~/pilot_archive/si_mech_v2_pilot_qwen14b-hf-dc10bda06f_raw.tar.gz`) |
| time | 2026-10-16 12:06:46 → 12:42:31 PDT (**36 min**; approved budget 30–60 min) |
| design | `mechanism_pilot_v2` (8 fresh unique-optimal states, 2 per direction) × 8 `*@mech2` cells × 5 = 320 generations; 1,536 tokens; frozen POC v2 interface; Qwen2.5-14B |
| integrity | `verify_run.py`: **PASS** (320/320 `ok`; seeds; one fingerprint; uniform settings) |
| launch state | commit `49f8899`. The session records `dirty: true`. At launch the only uncommitted files were workflow-pilot documents and outputs, committed at 12:07 in `b4e06c9`. `git diff 49f8899 HEAD` over every mechanism-relevant path (renderers, analysis, models, evaluators, prompts, parser, `configs/mechanism_v2`, the pilot bank) is **empty**, so the code that ran is the frozen `d39125e` design |

## 2. Go rule

| id | rule | result | pass |
|---|---|---|---|
| G1 | parse failure ≤ 0.10 in every cell | max 0.050 (`predicates_ydown_labelled`); NL cells all 0.000 | ✔ |
| G2 | ≥ 1 predicates vertical wrong-axis choice | **42** | ✔ |
| G3 | truncation at 1,536 ≤ 0.05 in every cell | max 0.025; 3 truncations in total | ✔ |
| G4 | projected main runtime ≤ 4.0 h | **3.6 h** (mean batch 32.9 s × 384 + 5 min) | ✔ |

## 3. Per-cell counts

There are 40 samples per cell (20 vertical-optimal, 20 horizontal-optimal). WA = wrong axis; WS = wrong sign
(reported separately).

| cell | parse fail (trunc / format) | PF at the 1,024 counterfactual | optimal | illegal | vert WA | vert WS | horiz WA | horiz WS | out tokens |
|---|---|---|---|---|---|---|---|---|---|
| NL y-up bare | 0.000 | 0.025 | 0.475 | 0.050 | 8 | 3 | 0 | 10 | 377 |
| NL y-up labelled | 0.000 | 0.000 | 0.550 | 0.025 | 7 | 2 | 0 | 9 | 383 |
| NL y-down bare | 0.000 | 0.000 | 0.600 | 0.100 | 8 | 4 | 2 | 2 | 385 |
| NL y-down labelled | 0.000 | 0.025 | 0.550 | 0.125 | 7 | 3 | 3 | 5 | 405 |
| pred y-up bare | 0.000 | 0.000 | 0.275 | 0.175 | 15 | 2 | 4 | 8 | 439 |
| pred y-up labelled | 0.025 (0.025 / 0) | 0.025 | 0.525 | 0.175 | 7 | 1 | 4 | 6 | 427 |
| pred y-down bare | 0.025 (0.025 / 0) | 0.025 | 0.500 | 0.175 | 8 | 5 | 3 | 3 | 463 |
| pred y-down labelled | 0.050 (0.025 / 0.025) | 0.075 | 0.450 | 0.200 | 12 | 3 | 2 | 3 | 450 |

**Totals (vertical-optimal):**

| | WA | WS |
|---|---|---|
| predicates | 42 | 11 |
| NL | 30 | 12 |

**The budget change worked as intended.**
* At the 1,024-token counterfactual, parse failures in these cells would have been up to 0.075, with truncations
  concentrated in predicates.
* At 1,536, truncation is ≤ 0.025 everywhere.
* Compare the v1 pilot, where predicates y-up bare had 0.125 parse failures.

## 4. Descriptive analysis (frozen code; 8 states; NOT a test)

* "H1" +0.10 [−0.25, 0.50]; "H2" +0.09 [−0.05, 0.25]; "H3" +0.05 [−0.13, 0.23].
* Horizontal control +0.03.
* With 4 vertical states these numbers carry no evidential weight. Per spec §5 they were not used for the go
  decision and do not change the main design.

## 5. Decision

**GO.** Under the user's authorisation (one main study, Qwen, projected ≤ 4 GPU-h), the frozen main study is:
* config `configs/mechanism_v2/mechanism_v2_qwen14b.json`;
* bank `mechanism_v1`: 48 states, never evaluated;
* 1,920 generations;
* expected id `si_mech_v2_qwen14b-hf-3b109d8eb9`.

It is queued to run after the workflow evaluation and the Gemma gate, strictly sequentially. The token budget is
unchanged from the frozen design, so its runtime and analysis assumptions are as pre-registered.
