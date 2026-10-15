# Paste-ready update (2026-10-15)

## Results & Evidence Register: new rows

| date | experiment | status | result | evidence class | source |
|---|---|---|---|---|---|
| 2026-10-15 | Exp 3: Phi-4 replication of POC v2 (200 states × 4 formats × 5; 4,000 gens) | complete, verified | **NOT REPLICATED.** Exact excess +0.004 [−0.002, 0.011], p = 0.10 (Qwen +0.061, p = 0.001). Decision-quality excess +0.003. Phi-4 − Qwen excess −0.057 [−0.073, −0.040]. Phi-4 optimal 0.842 (Qwen 0.708); detour 0.681 (0.529). H-axis +0.026, equal to the horizontal control (not vertical-specific) | paper evidence (pre-registered, full run) | `docs/phi4_replication/RESULTS_REPORT.md` |
| 2026-10-15 | Exp 4: workflow `wf2` feasibility pilot (24 calib states × 4 × 5; 480 gens, Qwen) | complete, verified | **FAIL.** P1 parse failures 0.108–0.192 (all formats > 0.10); P4 truncation 6.5%. P2 pass: optimal 0.556 vs random-legal 0.286, +0.271 [0.182, 0.351]. P3 pass | calibration only | `docs/workflow_v1/PILOT_RESULTS.md` |
| 2026-10-15 | Exp 5: mechanism v1 pilot (8 states × 8 serializers × 5; 320 gens, Qwen) | complete, verified | **NO-GO.** G1 fails in 1/8 cells (predicates y-up bare 0.125; mostly truncation). G2 passes: 28 predicates vertical wrong-axis; wrong-sign 9 | calibration only | `docs/mechanism_v1/PILOT_RESULTS.md` |
| 2026-10-15 | Exploratory: agreement–optimality correlation in Phi-4 | done | Spearman 0.70 with about zero excess, so the correlation is mechanical, not a finding | exploratory | `reports/phase3_offline/mitigation_phi4_poc_v2.json` |

**Standing claims.**
* The matched-state excess is large in Qwen2.5-14B, replicated on fresh states (same model).
* It is near zero in Phi-4.
* Interface sensitivity is model-dependent.
* There is no cross-domain or mechanism evidence yet.

## Experiment Roadmap: status changes

* **Exp 3 Phi-4 replication.** DONE. Not replicated. Reframe the contribution as protocol plus model-dependent
  sensitivity.
* **Exp 4 workflow domain.** Pilot FAILED on output interface (P1/P4), not on competence. NEXT, needs approval:
  1. versioned prompt v3 (FINAL line only, nothing after it, no formatting);
  2. a 2,048-token budget;
  3. the strict parser kept;
  4. re-pilot on a fresh calibration bank (about 1–2 h GPU).

  Main workflow evaluation: NOT launched.
* **Exp 5 mechanism.** Pilot NO-GO (G1, one cell). DECISION NEEDED:
  1. stop; or
  2. dated pre-data amendment (e.g. 1,536 tokens for all cells), then a re-pilot, then the main run (about
     3.4 h); or
  3. run as frozen (not recommended).

  Main mechanism experiment (1,920 gens): NOT launched.
* **New candidate.** A third model family, to tell whether Qwen or Phi-4 is typical.
