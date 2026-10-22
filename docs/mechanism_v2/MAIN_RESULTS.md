# Mechanism v2 MAIN study (Qwen2.5-14B): axis labelling, coordinate convention and format. RESULTS

**Frozen design:** `EXPERIMENT_SPEC.md` (commit `d39125e`, before any v2 output).
**Pilot GO:** `PILOT_RESULTS.md`.
**Manifest:** `reports/mechanism_v2_design/launch_manifest_main.json`.
**Analysis:** the unchanged `analysis/mechanism.py` (`mechanism_analysis/v1`) and the pre-specified
`supplementary.py`.

**Pre-registered verdict:**
* **H1 (primary) SUPPORTED**, and it meets the reading rule (S1 has the same sign; no S2 parse-failure confound).
* **H3 (secondary) supported.**
* **H2 (secondary) NOT supported.**

**These are effects of controlled input interventions.** They do not show how the model represents or processes
coordinates internally.

## 1. Provenance and integrity

| item | value |
|---|---|
| run | `results/state_interface/mechanism_v2/si_mech_v2_qwen14b-hf-3b109d8eb9` (expected id ✔) |
| launch | standalone tmux job `reports/mechanism_v2_design/launch_main.sh`. Only the wait lines were fixed (operational; commit `dfd93dd`). Preflight ok: config sha `44cc95c2…` and bank sha `ed2f4a01…` match the manifest; clean tree; run directory absent. Commit `e1a25be`; 2026-10-21 16:27–19:14 PDT (**2.8 h**; cap 4 h; the early-batch projection was 3.5 h) |
| design | the `mechanism_v1` bank (48 unique-optimal states: 24 vertical-optimal, 24 horizontal-optimal; never evaluated before) × 8 cells {NL, predicates} × {y-up, y-down} × {bare `(1, 3)`, labelled `(x=1, y=3)`} × 5 = **1,920 generations**. Frozen POC v2 path, 1,536 tokens, seed 20261023 |
| verification | `reports/phi4_replication/verify_run.py` → `reports/mechanism_v2_main/verification.json`: **PASS**. 1,920/1,920 `ok`; one fingerprint `a30504cf…`; seeds; exit 0 |
| stop reasons | 1,899 EOS, **21 truncations** (all parse failures). By cell: predicates y-down bare 7, y-down labelled 6, y-up labelled 4, y-up bare 2; NL 1 + 1. Maximum 7/240 = 0.029 |
| raw data | read-only; `reports/mechanism_v2_main/raw_results.SHA256SUMS` (+ `.archive`); `~/pilot_archive/si_mech_v2_qwen14b-hf-3b109d8eb9_raw.tar.gz` + log |

## 2. Outcome definitions (per state and cell; denominator = all 5 samples)

* **wrong axis (WA):** the choice is on the other axis than the unique optimal move.
* **wrong sign (WS):** the choice is the opposite direction on the optimal axis.
* **parse failure:** no valid `FINAL` line, including truncation. It is neither WA nor WS.
* **illegal:** a parsed move into a wall or off the grid. It **overlaps** with WA and WS: it is a property of the
  chosen move, not a separate error type.

So optimal + WA + WS + parse failure = 1, and illegal is reported alongside.

## 3. Pre-specified tests (`reports/mechanism_v2_main/mechanism_analysis.json`)

Per-state paired differences; percentile state bootstrap (B = 2000); one-sided sign-flip permutation (10,000).

| test | estimate | 95% CI | p (one-sided) | result |
|---|---|---|---|---|
| **H1 PRIMARY**: predicates, vertical-optimal, WA(bare) − WA(labelled), averaged over conventions | **+0.163** | [0.054, 0.267] | **0.006** | **supported** |
| H2: vertical-optimal, WS(y-down) − WS(y-up), averaged over format and labelling | +0.040 | [−0.058, 0.140] | 0.23 | **not supported** |
| H3: labelling effect in predicates − labelling effect in NL | **+0.183** | [0.100, 0.263] | 0.0001 | supported |
| control: the same H1 contrast on horizontal-optimal states | −0.046 | [−0.121, 0.029] | 0.90 | no effect (sign reversed) |

**Supplementary (pre-specified; `supplementary.json`):**

| id | result |
|---|---|
| S1 parsed-only | H1 +0.158 [0.043, 0.266], p = 0.008 (**same sign** → the reading rule is met); H2 +0.046 (p = 0.20); H3 +0.176 (p = 0.0005); horizontal control −0.052 |
| S2 parse-failure confound, predicates vertical, bare − labelled | total −0.004 [−0.038, 0.029]; truncation +0.008 [−0.021, 0.033]; format failure −0.013 [−0.038, 0.008]. **No confound** |
| S3 H1 at the 1,024-token counterfactual | +0.163 [0.054, 0.263], p = 0.005. **Unaffected by the budget** |
| S4 output tokens, predicates bare − labelled | +9.8 [−19.7, 43.7]; n.s. Input tokens: labels add about 13 (predicates) or 19 (NL) tokens |

## 4. Descriptive cell means, vertical-optimal states (24 states × 5 samples = 120 per cell)

| cell | optimal | WA | WS | parse failure | illegal (overlapping) |
|---|---|---|---|---|---|
| NL y-up bare | 0.725 | 0.092 | 0.167 | 0.017 | 0.017 |
| NL y-up labelled | 0.775 | 0.150 | 0.075 | 0.000 | 0.025 |
| NL y-down bare | 0.700 | 0.175 | 0.117 | 0.008 | 0.025 |
| NL y-down labelled | 0.675 | 0.158 | 0.167 | 0.000 | 0.033 |
| predicates y-up bare | 0.408 | **0.442** | 0.142 | 0.008 | 0.192 |
| predicates y-up labelled | 0.517 | **0.275** | 0.175 | 0.033 | 0.150 |
| predicates y-down bare | 0.325 | **0.442** | 0.167 | 0.067 | 0.275 |
| predicates y-down labelled | 0.400 | **0.283** | 0.267 | 0.050 | 0.217 |

**Horizontal-optimal states:** predicates WA was 0.150 / 0.183 bare vs 0.208 / 0.217 labelled. NL WA was 0.06–0.11
throughout. Per-direction rates (S5) are in `supplementary.json`.

## 5. Exploratory (post hoc; `reports/mechanism_v2_main/exploratory.py`)

**X1. Is the H1 effect better axis binding, or a general shift towards vertical moves?**
* A uniform shift towards vertical choices would lower WA on vertical states *and* raise it on horizontal states
  by the same amount.
* The horizontal control was −0.046: labels slightly raised horizontal-state WA.
* Estimated shift component: +0.046 [−0.025, +0.121]. Remaining "binding" component (H1 + control): **+0.117
  [−0.012, +0.246]**.
* The data therefore do **not** cleanly separate the two explanations. Most of the point estimate is
  vertical-specific, but a shift-only account cannot be excluded at 95%.

**X2. Residual format gap.**
* Wrong-axis rate, predicates − NL, vertical-optimal states: 0.308 [0.242, 0.375] with bare coordinates; **0.125
  [0.058, 0.192]** with labelled coordinates.
* Labels close about **59%** of the predicates–NL wrong-axis gap, and a significant gap remains.

## 6. Interpretation

1. **The predicates wrong-axis excess is partly caused by the unlabelled tuple notation.**
   * Adding explicit `x=`/`y=` labels, which carry no extra information, lowers the vertical wrong-axis rate in
     predicates from 0.44 to about 0.28. Optimal rates rise from 0.41 to 0.52 (y-up) and from 0.33 to 0.40
     (y-down).
   * Labels have essentially no such effect in NL (H3).
   * This confirms the mechanism hypothesis that motivated the study, **at the level of an input intervention**.
2. **It is not the whole story.**
   * Labelled predicates still produce about 2× NL's wrong-axis rate (X2). Illegal moves remain at 0.15–0.22, vs
     ≤ 0.03 in NL.
   * The format gap therefore has components beyond coordinate labelling.
   * X1 cannot rule out that part of the label effect is a general vertical shift.
3. **No evidence that the y-down convention increases wrong-sign errors (H2).**
   * The CI [−0.058, 0.140] is wider than the design assumption (powered for about 0.06–0.07). So H2 is
     **inconclusive**: there is no evidence of an effect, and an effect of up to about 0.14 is not excluded.
   * Descriptively, y-down predicates had the lowest optimal rate (0.325 bare) and the most illegal moves (0.275).
4. **Robustness.**
   * The result does not depend on parse failures (S1, S2) or the token budget (S3).
   * Truncation was ≤ 0.03 in every cell. This fixes the v1 confound that motivated v2.
5. **Limits.**
   * One model (Qwen2.5-14B) and 24 vertical-optimal states.
   * The states were never seen before, but they come from one generator.
   * The labelled variant also adds 13–19 input tokens.
   * Nothing here identifies an internal mechanism.
