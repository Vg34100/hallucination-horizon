### Table 3. Rates by serializer (pre-specified) with token statistics (supplementary)

Point estimates with 95% percentile bootstrap CIs resampling the 200 states (B = 2000). p: one-sided state-stratified permutation test (1000 permutations; minimum attainable p ≈ 0.001). Truncations: generations that reached the 1024-token cap (of 1000 per serializer).

| Serializer | Optimal | Illegal | Parse failure | Truncations | Input tokens (mean) | Output tokens (mean) |
|---|---|---|---|---|---|---|
| Natural language | 0.834 [0.797, 0.871] | 0.021 [0.010, 0.034] | 0.010 [0.004, 0.017] | 5 | 302 | 307 |
| JSON | 0.696 [0.647, 0.743] | 0.021 [0.012, 0.031] | 0.021 [0.012, 0.031] | 15 | 340 | 368 |
| Key-value | 0.699 [0.653, 0.745] | 0.046 [0.030, 0.064] | 0.041 [0.028, 0.055] | 38 | 287 | 409 |
| Predicates | 0.602 [0.554, 0.648] | 0.150 [0.120, 0.179] | 0.037 [0.026, 0.049] | 28 | 294 | 393 |
