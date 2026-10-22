# Google Drive update, 2026-10-21 (paste-ready)

## Research Hub: status line

Phase 4 (10-16 → 10-21): three approved GPU jobs completed and verified:
* workflow evaluation, 5,000 generations;
* Gemma 4 competence gate;
* mechanism v2 main study, 1,920 generations.

The Gemma replication is **not run**: projected 9.8 GPU-h exceeds the 8-h limit; awaiting approval. All work is
local on `phase3-replication`.

**Headline.** For Qwen2.5-14B, information-equivalent formats change decision quality in both the gridworld and the
workflow domains (NL best, predicates worst). But the matched-state disagreement estimator also responds to a
semantically null JSON key reordering, so "format changes the action distribution" needs a placebo-calibrated
statement.

## Results & Evidence Register: new rows

| date | study | n | result | status |
|---|---|---|---|---|
| 10-21 | Workflow eval v1, H-W1 exact excess (Qwen, wf3) | 200 states × 4 × 5 | +0.028 [0.018, 0.039], p = 0.001 | confirmatory: supported |
| 10-21 | Workflow eval v1, NC1 placebo (JSON key order) | 200 × 2 × 5 | +0.017 [0.004, 0.031], p = 0.007 | confirmatory negative control: **positive** |
| 10-21 | Workflow eval v1, NC2 formats − placebo | 200 | +0.011 [−0.005, 0.026], p = 0.09 | confirmatory: **not supported** |
| 10-21 | Workflow eval v1, optimal NL − predicates | 200 | +0.117 [0.079, 0.156] (placebo +0.013 [−0.020, 0.048]) | exploratory |
| 10-21 | Gemma 4 12B gate (sequential / batched) | 2 × 200 | PASS 6/6; optimal 0.975 / 0.985 | calibration |
| 10-21 | Gemma sampler check A | 8 cases | 0/8 token-identical; logits bit-identical (RNG stream) | calibration; decision pending |
| 10-21 | Mechanism v2 H1: axis labels reduce predicates vertical wrong-axis | 24 states | +0.163 [0.054, 0.267], p = 0.006 | confirmatory: supported |
| 10-21 | Mechanism v2 H3: label effect predicates > NL | 24 | +0.183 [0.100, 0.263], p = 0.0001 | confirmatory (secondary): supported |
| 10-21 | Mechanism v2 H2: y-down increases wrong-sign | 24 | +0.040 [−0.058, 0.140], p = 0.23 | not supported |
| 10-21 | Mechanism v2 X1/X2: binding vs vertical shift; residual gap | 24 + 24 | binding +0.117 [−0.012, 0.246]; residual WA gap 0.125 [0.058, 0.192] | exploratory |

## Experiment Roadmap

* **Done:** wf3 pilot; workflow eval v1; mechanism v2 pilot and main; Gemma gate.
* **Awaiting approval:**
  1. Gridworld placebo arm on POC v2 (about 1.5–2 GPU-h; highest value).
  2. Gemma POC v2 replication (9.8 GPU-h; check-A decision).
  3. Workflow episode component (4–6 GPU-h).
* **Later:** confirmatory placebo-floored format-quality test on fresh states; Qwen2.5-7B scale pair; τ²-bench
  matched decision points.
