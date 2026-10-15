### Table 1. Primary result: same- vs cross-serializer disagreement (Qwen2.5-14B-Instruct, 200 states × 4 serializers × 5 samples)

Point estimates with 95% percentile bootstrap CIs resampling the 200 states (B = 2000). p: one-sided state-stratified permutation test (1000 permutations; minimum attainable p ≈ 0.001). Pre-specified primary estimand: exact-action excess (parse failure = its own outcome).

| Outcome | Same serializer | Cross serializer | Excess (cross − same) | p |
|---|---|---|---|---|
| Exact action (primary) | 0.356 [0.329, 0.383] | 0.417 [0.388, 0.447] | +0.061 [+0.046, +0.077] | < 0.001 |
| Decision quality | 0.284 [0.257, 0.312] | 0.341 [0.309, 0.373] | +0.058 [+0.043, +0.075] | < 0.001 |

### Table 2. Pre-specified secondary metrics

Point estimates with 95% percentile bootstrap CIs resampling the 200 states (B = 2000). p: one-sided state-stratified permutation test (1000 permutations; minimum attainable p ≈ 0.001).

| Metric | Estimate [95% CI] |
|---|---|
| Optimal-action retention, same serializer | 0.831 [0.808, 0.851] |
| Optimal-action retention, cross serializer | 0.791 [0.762, 0.816] |
| Per-state optimality spread (max − min across serializers) | 0.393 [0.353, 0.432] |
| Mean pairwise Jensen–Shannon divergence (base 2) | 0.206 [0.186, 0.226] |
|   JS permutation-null mean / p | 0.149 / < 0.001 |
| Overall optimal-action rate | 0.708 [0.669, 0.746] |
| Overall illegal-action rate | 0.060 [0.048, 0.072] |
| Overall parse-failure rate | 0.027 [0.021, 0.034] |

### Table 3. Rates by serializer (pre-specified) with token statistics (supplementary)

Point estimates with 95% percentile bootstrap CIs resampling the 200 states (B = 2000). p: one-sided state-stratified permutation test (1000 permutations; minimum attainable p ≈ 0.001). Truncations: generations that reached the 1024-token cap (of 1000 per serializer).

| Serializer | Optimal | Illegal | Parse failure | Truncations | Input tokens (mean) | Output tokens (mean) |
|---|---|---|---|---|---|---|
| Natural language | 0.834 [0.797, 0.871] | 0.021 [0.010, 0.034] | 0.010 [0.004, 0.017] | 5 | 302 | 307 |
| JSON | 0.696 [0.647, 0.743] | 0.021 [0.012, 0.031] | 0.021 [0.012, 0.031] | 15 | 340 | 368 |
| Key-value | 0.699 [0.653, 0.745] | 0.046 [0.030, 0.064] | 0.041 [0.028, 0.055] | 38 | 287 | 409 |
| Predicates | 0.602 [0.554, 0.648] | 0.150 [0.120, 0.179] | 0.037 [0.026, 0.049] | 28 | 294 | 393 |

### Table 4. Pre-specified subsets

Point estimates with 95% percentile bootstrap CIs resampling the 200 states (B = 2000). p: one-sided state-stratified permutation test (1000 permutations; minimum attainable p ≈ 0.001).

| Subset | States | Same-serializer disagreement | Exact excess | Quality excess | Optimal rate | Optimal rate NL / JSON / KV / Pred |
|---|---|---|---|---|---|---|
| All | 200 | 0.356 [0.329, 0.383] | +0.061 [+0.046, +0.077] | +0.058 [+0.043, +0.075] | 0.708 [0.669, 0.746] | 0.83 / 0.70 / 0.70 / 0.60 |
| Unique-optimal | 149 | 0.339 [0.307, 0.372] | +0.069 [+0.050, +0.090] | +0.071 [+0.052, +0.092] | 0.653 [0.610, 0.697] | 0.80 / 0.63 / 0.64 / 0.54 |
| Tied-optimal | 51 | 0.405 [0.361, 0.448] | +0.037 [+0.016, +0.057] | +0.019 [+0.005, +0.036] | 0.867 [0.808, 0.913] | 0.92 / 0.89 / 0.87 / 0.78 |
| Direct | 130 | 0.296 [0.266, 0.328] | +0.064 [+0.044, +0.086] | +0.061 [+0.041, +0.083] | 0.804 [0.769, 0.837] | 0.95 / 0.76 / 0.81 / 0.70 |
| Detour | 70 | 0.468 [0.431, 0.504] | +0.055 [+0.034, +0.080] | +0.053 [+0.031, +0.077] | 0.529 [0.464, 0.596] | 0.63 / 0.58 / 0.49 / 0.43 |

### Table 5. Pairwise disagreement matrices (diagonal = same serializer)

Mean over states. Left block: exact action; right block: decision quality.

|  | Exact: Natural language | Exact: JSON | Exact: Key-value | Exact: Predicates | Quality: Natural language | Quality: JSON | Quality: Key-value | Quality: Predicates |
|---|---|---|---|---|---|---|---|---|
| Natural language | 0.234 | 0.369 | 0.372 | 0.449 | 0.177 | 0.292 | 0.298 | 0.374 |
| JSON | 0.369 | 0.339 | 0.392 | 0.465 | 0.292 | 0.262 | 0.314 | 0.391 |
| Key-value | 0.372 | 0.392 | 0.381 | 0.455 | 0.298 | 0.314 | 0.300 | 0.381 |
| Predicates | 0.449 | 0.465 | 0.455 | 0.470 | 0.374 | 0.391 | 0.381 | 0.395 |

### Table 6. Supplementary diagnostics (specified before results; not the primary estimand)

Point estimates with 95% percentile bootstrap CIs resampling the 200 states (B = 2000). p: one-sided state-stratified permutation test (1000 permutations; minimum attainable p ≈ 0.001).

| Diagnostic | Value |
|---|---|
| Well-formed outputs only: same / cross | 0.326 [0.300, 0.352] / 0.390 [0.360, 0.419] |
| Well-formed outputs only: excess | +0.064 [+0.048, +0.080] |
| Mean fraction of outputs well-formed | 0.973 |
| State-level exact action excess: median [IQR] | 0.015 [-0.000, 0.095] |
| State-level exact action excess: share positive / zero / negative | 0.605 / 0.085 / 0.310 |
| State-level exact action excess: range | -0.113 to 0.500 |
| State-level decision quality excess: median [IQR] | 0.005 [-0.000, 0.090] |
| State-level decision quality excess: share positive / zero / negative | 0.530 / 0.145 / 0.325 |
| State-level decision quality excess: range | -0.113 to 0.500 |

### Table 7. EXPLORATORY analyses (not pre-specified; interpret with caution)

Paired state-clustered bootstrap CIs (B = 2000, seed 20261008). Rows 1–6: paired difference in optimal rate | illegal rate.

| Contrast | Estimate | Second estimate |
|---|---|---|
| NL - JSON | +0.138 [+0.098, +0.183] | +0.000 [-0.014, +0.014] |
| NL - KV | +0.135 [+0.097, +0.173] | -0.025 [-0.044, -0.007] |
| NL - Pred | +0.232 [+0.191, +0.274] | -0.129 [-0.159, -0.103] |
| JSON - KV | -0.003 [-0.042, +0.036] | -0.025 [-0.043, -0.008] |
| JSON - Pred | +0.094 [+0.054, +0.135] | -0.129 [-0.156, -0.102] |
| KV - Pred | +0.097 [+0.058, +0.135] | -0.104 [-0.130, -0.076] |
| Excess, three structured serializers only (NL removed) | +0.041 [+0.027, +0.056] | +0.043 [+0.029, +0.059] (quality) |
| Excess without JSON | +0.064 [+0.046, +0.083] | +0.060 [+0.042, +0.079] (quality) |
| Excess without Key-value | +0.080 [+0.060, +0.102] | +0.074 [+0.054, +0.094] (quality) |
| Excess without Predicates | +0.059 [+0.040, +0.083] | +0.055 [+0.036, +0.074] (quality) |
| Unique-optimal N: optimal rate NL / JSON / KV / Pred | 0.87 / 0.71 / 0.58 / 0.45 |  |
| Unique-optimal S: optimal rate NL / JSON / KV / Pred | 0.73 / 0.42 / 0.50 / 0.34 |  |
| Unique-optimal E: optimal rate NL / JSON / KV / Pred | 0.82 / 0.72 / 0.69 / 0.68 |  |
| Unique-optimal W: optimal rate NL / JSON / KV / Pred | 0.80 / 0.66 / 0.79 / 0.69 |  |
| Wrong-axis choices, Natural language (N/S-optimal → E/W; E/W-optimal → N/S) | 0.101 | 0.094 |
| Wrong-axis choices, JSON (N/S-optimal → E/W; E/W-optimal → N/S) | 0.315 | 0.184 |
| Wrong-axis choices, Key-value (N/S-optimal → E/W; E/W-optimal → N/S) | 0.339 | 0.148 |
| Wrong-axis choices, Predicates (N/S-optimal → E/W; E/W-optimal → N/S) | 0.507 | 0.185 |
