# Experiment 5: mechanism v1 pilot. RESULTS

**Verdict under the frozen go rule: NO-GO.**
* **G1 fails** in exactly one of 8 cells: `predicates_yup_bare` has a parse-failure rate of **0.125** (5/40)
  against a limit of 0.10. `predicates_ydown_bare` is at the limit (0.100). All other cells are ≤ 0.075.
* **G2 passes** clearly: **28** predicates wrong-axis choices on vertical-optimal states (threshold ≥ 1).

The go rule was fixed in `EXPERIMENT_SPEC.md` §5 before any data and was applied unchanged.
* This pilot is calibration-only. It does **not** test H1–H3 and is not paper evidence.
* **The 1,920-generation main experiment was not launched.** Whether to amend before data or drop the line is the
  user's decision (§5).

## 1. Provenance

| item | value |
|---|---|
| run | `results/state_interface/mechanism_v1_pilot/si_mech_v1_pilot_qwen14b-hf-08f86b3d26` (read-only; checksums `reports/mechanism_v1_design/pilot_raw_results.SHA256SUMS`; archive `~/pilot_archive/…_raw.tar.gz`, with console log) |
| launch / finish | 2026-10-15 11:19:51 → 11:53:50 PDT (**34 min**; budget 60 min); exit code 0; commit `4f3e253`, clean tree (`dirty: false`) |
| design | `mechanism_pilot_v1` (8 fresh unique-optimal gridworld states, 2 per direction; sha `1ba422b9…`; validated 64/64 round trips) × 8 `*@mech1` serializers × 5 samples = 320 generations. Frozen POC v2 interface: `brief_reasoning_final/v1`, `final_line/v1`, 1,024 tokens |
| model | Qwen2.5-14B-Instruct @ `cf98f3b3…`, NF4/bf16, batch 5; load fingerprint `cb0f3a0f482636fb`, identical to POC v2 and the workflow pilot |
| overlap | no state overlaps any other gridworld bank. The workflow pilot is a different domain and bank |
| integrity | `verify_run.py` → `reports/mechanism_v1_design/pilot_verification.json`: **PASS** (320/320 `ok`, seeds follow the formula, uniform settings, exit 0). Independent re-parse with `final_line/v1` and re-score: **0 mismatches** (`pilot_diagnosis.json`) |
| go rule | `reports/mechanism_v1_design/pilot_check.py` → `pilot_check.json` |

## 2. Per-cell results (counts; 40 samples per cell, 20 on vertical-optimal and 20 on horizontal-optimal states)

WA = wrong-axis choice; WS = wrong-sign choice (the opposite direction on the right axis). They are reported
separately, as required.

| cell | parse fail | (of which truncated) | optimal | illegal | vertical WA | vertical WS | horizontal WA | horizontal WS |
|---|---|---|---|---|---|---|---|---|
| NL y-up bare | 0.025 | 0 | 0.700 | 0.000 | 2 | 5 | 3 | 1 |
| NL y-up labelled | 0.000 | 0 | 0.675 | 0.025 | 2 | 5 | 5 | 1 |
| NL y-down bare | 0.000 | 0 | 0.500 | 0.025 | 6 | 4 | 8 | 2 |
| NL y-down labelled | 0.025 | 1 | 0.350 | 0.075 | 8 | 4 | 12 | 1 |
| predicates y-up bare | **0.125** | 4 | 0.450 | 0.125 | 7 | 3 | 5 | 2 |
| predicates y-up labelled | 0.075 | 2 | 0.575 | 0.200 | 6 | 0 | 7 | 1 |
| predicates y-down bare | 0.100 | 3 | 0.400 | 0.200 | 7 | 4 | 5 | 4 |
| predicates y-down labelled | 0.025 | 1 | 0.500 | 0.125 | 8 | 2 | 4 | 5 |

**Totals.**
* Predicates vertical WA = **28** (G2), and predicates vertical WS = 9.
* NL vertical WA = 18, NL vertical WS = 18.
* Horizontal-optimal WA: predicates 21, NL 28.

**Other descriptives.**
* Mean output tokens: NL 359–396; predicates 458–526.
* Mean input tokens: 304–333.
* Truncations: 11 of 320, of which 10 are predicates.

## 3. Why G1 failed

* **Truncation drives it.** Predicates has 13 parse failures: 10 are truncations at 1,024 tokens and 3 are
  other `no_exact_final_line`. NL has 2 parse failures in total.
* The failing cell is over the limit by **one sample** (5/40 vs ≤ 4/40). With 40 samples per cell, the binomial
  uncertainty is about ±0.10, so the cell-level G1 is a coarse rule at this pilot size.
* The overshoot is real under the rule, however, and it is **format-dependent**:
  * predicates parse failures are 0.025–0.125; NL 0.000–0.025;
  * predicates outputs are about 30% longer.

  That is exactly the "parse failures are not cell-dependent" concern the pilot exists to check (§5 purpose).
* **Why it matters for the main analysis.** Parse failures count as neither WA nor WS, with all samples as the
  denominator.
  * Extra truncation in *bare* predicates would mechanically lower WA(bare).
  * That would bias H1 towards the null.

## 4. Descriptive mechanism analysis (frozen `mechanism_analysis/v1` on 8 states; NOT a test)

Run only to confirm the analysis code works on real data. With 4 vertical states, these numbers have no
evidential value. Under spec §5 they may not be used to change the main design, and they were not used for the
go decision.
* "H1" estimate 0.000 [−0.15, 0.15]; "H2" +0.013; "H3" +0.05.
* Horizontal control −0.025.

**Exploratory observations; to be confirmed or refuted only by a frozen run.**
* WA is common on fresh states in *both* formats, not only predicates.
  * Pooled vertical WA is 0.35 in predicates (28/80), against 0.10 in NL y-up (4/40).
  * NL y-down reaches 0.35 (14/40).
* In NL, the y-down convention co-occurs with more WA on both axes and a lower optimal rate:
  * NL y-up 0.68–0.70 optimal;
  * NL y-down 0.35–0.50 optimal.

## 5. Is the main experiment justified?

**Not as frozen.** The pre-registered go rule returns NO-GO, and that rule is not overridden here.

What the pilot does establish:
* The decoding path works on all 8 serializers.
* Runtime is about 6.4 s per generation, so the 1,920-generation main run would take about **3.4 h**, inside
  the 2.5–4.4 h estimate.
* WA is frequent on fresh states (G2: 28 against a threshold of 1), so the main experiment would not "measure
  zeros". The reason for the G2 clause is satisfied.

**Options for the user. None was taken; each needs approval.**
1. **Stop the mechanism line.** Report the pilot as a feasibility result.
2. **Dated pre-data amendment, then the main run.** No main-experiment data exists, so a dated amendment would
   still be pre-data.
   * Example: raise `max_tokens` to 1,536 for *all* 8 cells (the cause), and keep G1 for the main data as a
     reported diagnostic.
   * Re-pilot on a fresh pilot bank before running.
   * Cost: the interface then differs from POC v2's frozen 1,024-token budget. Cross-experiment comparisons of
     absolute rates would need a caveat. H1–H3 are within-experiment, so they are unaffected.
3. **Run as frozen anyway**, accepting about 10% truncation in bare predicates and the conservative H1 bias
   (§3).
   * This contradicts the frozen go rule, so it is **not recommended** without an explicit, documented decision.

**Recommendation: option 2 or option 1.**
* Option 2 if the mechanism question is still wanted for the paper.
* Option 1 if the GPU budget should go to the workflow re-pilot first. The mechanism result would be
  Qwen-specific, and Phi-4 shows no comparable effect.
