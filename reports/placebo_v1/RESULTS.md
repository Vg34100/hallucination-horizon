# Placebo v1 results (gridworld negative control for POC v2), 2026-12-27

Spec: `docs/placebo_v1/SPEC.md` (written and committed before any placebo data). Numbers: `analysis_frozen.json`.

**Runs.**
* Step 1, repro check: PASS. 100/100 rows token-identical to frozen POC v2, same load fingerprint
  (`repro_check.json`).
* Step 2a: `json_keyorder@v2` on 200 states × 5 samples, 1,000/1,000 ok, single load fingerprint
  `cb0f3a0f482636fb`. One interruption (CUDA unknown error at row 125), then resumed with the identical command;
  rows are seeded independently, so the resume is identical to an uninterrupted run.
  Paired with the frozen POC v2 `json@v2` rows (`--json-source frozen`).

**Pre-registered outcomes (exact action).**

| quantity | estimate | 95% CI | one-sided p |
|---|---|---|---|
| reference 4-format excess (POC v2) | +0.061 | [0.045, 0.077] | 0.001 |
| NC1-G: placebo pair excess (json vs json_keyorder) | **+0.071** | [0.048, 0.097] | 0.001 |
| NC2-G: mean format-pair excess − placebo excess | −0.010 | [−0.040, 0.020] | 0.75 |
| NC2-J: JSON-anchored pairs − placebo excess | −0.013 | [−0.045, 0.019] | 0.79 |

On the quality outcome the results match: NC1 +0.061 [0.039, 0.087]; NC2-G −0.003 [−0.029, 0.024].

**Reading (SPEC interpretation table, row "NC2 no / NC1 yes").** As in the workflow domain, the gridworld
headline is **not shown to be format-specific**. Reordering the keys of the same JSON, with every value byte-identical,
changes Qwen2.5-14B's actions as much as switching between JSON, key-value, natural language and predicates. The
placebo excess is 117% of the 4-format excess.

**Descriptive (not a pre-registered test).** The key reordering also lowers decision quality. The optimal-action
rate drops from 0.696 [0.651, 0.741] with `json` to 0.551 [0.497, 0.601] with `json_keyorder`, and valid-suboptimal
moves rise from 0.262 to 0.369. The effect is not only "more disagreement": key order alone moves accuracy by about
as much as the gap between the best and worst primary formats (NL 0.834 vs predicates 0.602).

**What this does and does not say.**
* The measured sensitivity is real and above sampling noise. It is just as large for a surface change that carries no
  information, so it cannot be attributed to the *kind* of representation.
* Plausible explanation, untested: field order matters, e.g. reading `walls`/`goal` before `agent`/`grid`.
  The placebo moved several keys at once, so it cannot tell which one matters.
* Qwen2.5-14B only.
