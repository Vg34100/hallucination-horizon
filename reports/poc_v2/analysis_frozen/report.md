# Matched-state analysis: `si_poc_v2_qwen14b-hf-db1b8c434b`

Analysis `poc_analysis/v4`, generated 2026-10-08T17:18:33+00:00. Intervals are 95% percentile bootstrap CIs resampling **states** (B=2000).

Records: 4000 total, 4000 used, 0 transport-error records, 0 cells with only errors, 0 duplicates ignored.

## Model `qwen2.5-14b-instruct`

200 states, 4000 generations (1.000 of planned).

### Competence check: state-blind baselines

Criterion (pre-specified): competent iff model-minus-baseline optimal-rate CI lower bound > 0 for every state-blind baseline AND some action has P(choose|optimal) > P(choose|invalid).

| policy | optimal rate | invalid rate | model − policy (optimal) |
|---|---|---|---|
| **model** | 0.708 [0.669, 0.746] | 0.060 [0.048, 0.072] | |
| constant_N | 0.300 [0.240, 0.360] | 0.425 [0.355, 0.495] | 0.408 [0.337, 0.475] |
| constant_S | 0.320 [0.255, 0.385] | 0.345 [0.280, 0.415] | 0.388 [0.304, 0.471] |
| constant_E | 0.315 [0.250, 0.385] | 0.440 [0.375, 0.515] | 0.393 [0.324, 0.461] |
| constant_W | 0.330 [0.270, 0.395] | 0.355 [0.290, 0.420] | 0.378 [0.312, 0.443] |
| uniform_valid | 0.530 [0.504, 0.557] | 0.000 [0.000, 0.000] | 0.178 [0.141, 0.212] |
| uniform_label | 0.316 [0.300, 0.333] | 0.391 [0.375, 0.409] | 0.391 [0.355, 0.425] |
| marginal_matched | 0.309 [0.292, 0.327] | 0.383 [0.365, 0.401] | 0.399 [0.366, 0.433] |

| action | P(choose \| optimal) | P(choose \| valid-suboptimal) | P(choose \| invalid) |
|---|---|---|---|
| N | 0.528 (n=60) | 0.167 (n=55) | 0.036 (n=85) |
| S | 0.378 (n=64) | 0.089 (n=67) | 0.019 (n=69) |
| E | 0.650 (n=63) | 0.194 (n=49) | 0.056 (n=88) |
| W | 0.677 (n=66) | 0.261 (n=63) | 0.036 (n=71) |

- calibration criterion: parse failure 0.027; model − best constant (W) 0.378 [0.312, 0.443]; model − marginal-matched 0.399 [0.366, 0.433]; tracking index T 0.522 [0.489, 0.556] -> **calibration-competent: True** ({'parse_failure_rate_le_0.10': True, 'beats_best_constant': True, 'beats_marginal_matched': True, 'tracking_index_positive': True})

- beats all state-blind baselines: **True**; choice tracks state: **True**; state-dependent competence: **True**
- action distribution: {"<parse_failure>": 109, "E": 1108, "N": 880, "S": 629, "W": 1274}

### Accuracy by (unique) optimal action

| optimal action | states | optimal rate | invalid | parse failure | choices |
|---|---|---|---|---|---|
| N | 37 | 0.653 [0.588, 0.719] | 0.088 [0.054, 0.128] | 0.043 [0.027, 0.062] | {"<parse_failure>": 32, "E": 132, "N": 483, "S": 29, "W": 64} |
| S | 37 | 0.495 [0.430, 0.561] | 0.088 [0.062, 0.116] | 0.036 [0.022, 0.054] | {"<parse_failure>": 27, "E": 70, "N": 98, "S": 366, "W": 179} |
| E | 38 | 0.728 [0.616, 0.824] | 0.043 [0.024, 0.065] | 0.021 [0.012, 0.032] | {"<parse_failure>": 16, "E": 553, "N": 48, "S": 56, "W": 87} |
| W | 37 | 0.736 [0.655, 0.811] | 0.043 [0.028, 0.062] | 0.016 [0.007, 0.027] | {"<parse_failure>": 12, "E": 63, "N": 73, "S": 47, "W": 545} |

### Action-quality rates

| serializer | parse failure | invalid | optimal |
|---|---|---|---|
| all | 0.027 [0.021, 0.034] | 0.060 [0.048, 0.072] | 0.708 [0.669, 0.746] |
| natural_language | 0.010 [0.004, 0.017] | 0.021 [0.010, 0.034] | 0.834 [0.797, 0.871] |
| json | 0.021 [0.012, 0.031] | 0.021 [0.012, 0.031] | 0.696 [0.647, 0.743] |
| key_value | 0.041 [0.028, 0.055] | 0.046 [0.030, 0.064] | 0.699 [0.653, 0.745] |
| predicates | 0.037 [0.026, 0.049] | 0.150 [0.120, 0.179] | 0.602 [0.554, 0.648] |

### Representation sensitivity

| quantity | same-serializer | cross-serializer | excess (cross - same) | permutation p |
|---|---|---|---|---|
| exact action disagreement | 0.356 [0.329, 0.383] | 0.417 [0.388, 0.447] | 0.061 [0.046, 0.077] | 0.0010 |
| action quality disagreement | 0.284 [0.257, 0.312] | 0.341 [0.309, 0.373] | 0.058 [0.043, 0.075] | 0.0010 |

- Optimal-action retention: same-serializer 0.831 [0.808, 0.851], cross-serializer 0.791 [0.762, 0.816]
- Per-state optimality spread (max - min optimal rate across serializers): 0.393 [0.353, 0.432]
- Mean pairwise Jensen-Shannon (n >= 5 per serializer): 0.206 [0.186, 0.226]; permutation-null mean 0.149; p = 0.0010

### Pairwise exact-action disagreement (diagonal = same-serializer)

| | natural_language | json | key_value | predicates |
|---|---|---|---|---|
| natural_language | 0.234 | 0.369 | 0.372 | 0.449 |
| json | 0.369 | 0.339 | 0.392 | 0.465 |
| key_value | 0.372 | 0.392 | 0.381 | 0.455 |
| predicates | 0.449 | 0.465 | 0.455 | 0.470 |

### Pairwise action-quality disagreement (diagonal = same-serializer)

| | natural_language | json | key_value | predicates |
|---|---|---|---|---|
| natural_language | 0.177 | 0.292 | 0.298 | 0.374 |
| json | 0.292 | 0.262 | 0.314 | 0.391 |
| key_value | 0.298 | 0.314 | 0.300 | 0.381 |
| predicates | 0.374 | 0.391 | 0.381 | 0.395 |

### Pairwise optimal-action retention P(col optimal | row optimal)

| | natural_language | json | key_value | predicates |
|---|---|---|---|---|
| natural_language | - | 0.753 | 0.759 | 0.662 |
| json | 0.903 | - | 0.807 | 0.701 |
| key_value | 0.906 | 0.803 | - | 0.711 |
| predicates | 0.918 | 0.810 | 0.826 | - |

### Subgroup: unique_optimal (149 states)

| quantity | same-serializer | cross-serializer | excess | permutation p |
|---|---|---|---|---|
| exact action disagreement | 0.339 [0.307, 0.372] | 0.409 [0.374, 0.445] | 0.069 [0.050, 0.090] | 0.0010 |
| action quality disagreement | 0.324 [0.293, 0.355] | 0.396 [0.359, 0.429] | 0.071 [0.052, 0.092] | 0.0010 |

- optimal rate 0.653 [0.610, 0.697]; invalid 0.065 [0.052, 0.079]; parse failure 0.029 [0.022, 0.037]
- optimal rate by serializer: natural_language 0.804 [0.756, 0.850], json 0.628 [0.572, 0.682], key_value 0.640 [0.585, 0.693], predicates 0.541 [0.485, 0.597]
- retention same 0.795 [0.768, 0.821], cross 0.742 [0.706, 0.776]; JS 0.213 [0.190, 0.238] (null 0.149, p 0.0010)

### Subgroup: tied_optimal (51 states)

| quantity | same-serializer | cross-serializer | excess | permutation p |
|---|---|---|---|---|
| exact action disagreement | 0.405 [0.361, 0.448] | 0.442 [0.392, 0.486] | 0.037 [0.016, 0.057] | 0.0010 |
| action quality disagreement | 0.164 [0.124, 0.208] | 0.184 [0.134, 0.236] | 0.019 [0.005, 0.036] | 0.0020 |

- optimal rate 0.867 [0.808, 0.913]; invalid 0.042 [0.021, 0.069]; parse failure 0.022 [0.012, 0.034]
- optimal rate by serializer: natural_language 0.922 [0.882, 0.957], json 0.894 [0.827, 0.945], key_value 0.871 [0.796, 0.933], predicates 0.780 [0.706, 0.851]
- retention same 0.910 [0.880, 0.934], cross 0.899 [0.866, 0.927]; JS 0.185 [0.159, 0.212] (null 0.150, p 0.0010)

### Subgroup: detour (70 states)

| quantity | same-serializer | cross-serializer | excess | permutation p |
|---|---|---|---|---|
| exact action disagreement | 0.468 [0.431, 0.504] | 0.523 [0.484, 0.562] | 0.055 [0.034, 0.080] | 0.0010 |
| action quality disagreement | 0.407 [0.367, 0.447] | 0.459 [0.414, 0.505] | 0.053 [0.031, 0.077] | 0.0010 |

- optimal rate 0.529 [0.464, 0.596]; invalid 0.095 [0.070, 0.123]; parse failure 0.042 [0.030, 0.055]
- optimal rate by serializer: natural_language 0.626 [0.554, 0.700], json 0.577 [0.491, 0.654], key_value 0.486 [0.403, 0.566], predicates 0.426 [0.346, 0.506]
- retention same 0.701 [0.647, 0.749], cross 0.661 [0.594, 0.712]; JS 0.253 [0.225, 0.284] (null 0.193, p 0.0010)

### Subgroup: direct (130 states)

| quantity | same-serializer | cross-serializer | excess | permutation p |
|---|---|---|---|---|
| exact action disagreement | 0.296 [0.266, 0.328] | 0.360 [0.322, 0.396] | 0.064 [0.044, 0.086] | 0.0010 |
| action quality disagreement | 0.217 [0.190, 0.246] | 0.278 [0.242, 0.315] | 0.061 [0.041, 0.083] | 0.0010 |

- optimal rate 0.804 [0.769, 0.837]; invalid 0.040 [0.030, 0.052]; parse failure 0.019 [0.013, 0.025]
- optimal rate by serializer: natural_language 0.946 [0.917, 0.971], json 0.760 [0.703, 0.812], key_value 0.814 [0.768, 0.855], predicates 0.697 [0.646, 0.746]
- retention same 0.877 [0.856, 0.896], cross 0.838 [0.810, 0.862]; JS 0.181 [0.156, 0.206] (null 0.125, p 0.0010)

### Subgroup: greedy_misleading_EXPLORATORY (50 states)

| quantity | same-serializer | cross-serializer | excess | permutation p |
|---|---|---|---|---|
| exact action disagreement | 0.478 [0.435, 0.523] | 0.521 [0.470, 0.569] | 0.043 [0.018, 0.070] | 0.0010 |
| action quality disagreement | 0.440 [0.398, 0.484] | 0.485 [0.434, 0.535] | 0.045 [0.018, 0.074] | 0.0010 |

- optimal rate 0.497 [0.415, 0.576]; invalid 0.118 [0.088, 0.151]; parse failure 0.041 [0.028, 0.055]
- optimal rate by serializer: natural_language 0.588 [0.492, 0.676], json 0.560 [0.464, 0.656], key_value 0.452 [0.356, 0.548], predicates 0.388 [0.304, 0.472]
- retention same 0.664 [0.608, 0.714], cross 0.633 [0.567, 0.691]; JS 0.251 [0.215, 0.289] (null 0.202, p 0.0010)

### Supplementary diagnostics (pre-specified before POC v2 results; not the primary estimand)

- well-formed outputs only: same 0.326 [0.300, 0.352], cross 0.390 [0.360, 0.419], excess 0.064 [0.048, 0.080] (mean fraction well-formed 0.973)
- state-level exact_action excess: median 0.015 (IQR -0.000 to 0.095, range -0.113 to 0.500); positive 0.605, zero 0.085, negative 0.310; aggregate mean 0.061
- state-level decision_quality excess: median 0.005 (IQR -0.000 to 0.090, range -0.113 to 0.500); positive 0.530, zero 0.145, negative 0.325; aggregate mean 0.058
- state-level wellformed_exact_action excess: median 0.015 (IQR -0.007 to 0.095, range -0.121 to 0.500); positive 0.565, zero 0.115, negative 0.320; aggregate mean 0.064

| serializer | n | parse failures (lenient-recoverable) | token-limit truncations | input tokens mean | output tokens mean / max |
|---|---|---|---|---|---|
| json | 1000 | 21 (6) | 15 | 340.4 | 367.9 / 1024 |
| key_value | 1000 | 41 (3) | 38 | 287.4 | 408.8 / 1024 |
| natural_language | 1000 | 10 (5) | 5 | 302.0 | 307.3 / 1024 |
| predicates | 1000 | 37 (9) | 28 | 294.2 | 392.9 / 1024 |

### Exploratory breakdowns (not pre-registered)

- by_tied_optimal = tied (n=51): exact excess 0.037 [0.016, 0.059], quality excess 0.019 [0.005, 0.037], optimal rate 0.867 [0.813, 0.915]
- by_tied_optimal = unique (n=149): exact excess 0.069 [0.051, 0.091], quality excess 0.071 [0.052, 0.091], optimal rate 0.653 [0.611, 0.698]
- by_difficulty_class = detour (n=70): exact excess 0.055 [0.033, 0.079], quality excess 0.053 [0.030, 0.077], optimal rate 0.529 [0.465, 0.594]
- by_difficulty_class = direct (n=130): exact excess 0.064 [0.043, 0.087], quality excess 0.061 [0.041, 0.082], optimal rate 0.804 [0.770, 0.837]
- by_greedy_misleading = aligned (n=150): exact excess 0.067 [0.049, 0.087], quality excess 0.062 [0.045, 0.083], optimal rate 0.778 [0.742, 0.811]
- by_greedy_misleading = misleading (n=50): exact excess 0.043 [0.017, 0.071], quality excess 0.045 [0.020, 0.074], optimal rate 0.497 [0.419, 0.575]
- by_branching_factor = 2 (n=113): exact excess 0.038 [0.023, 0.055], quality excess 0.038 [0.022, 0.055], optimal rate 0.725 [0.675, 0.772]
- by_branching_factor = 3 (n=87): exact excess 0.091 [0.064, 0.120], quality excess 0.084 [0.056, 0.113], optimal rate 0.686 [0.626, 0.742]
- by_distance_bin = 02-03 (n=80): exact excess 0.089 [0.059, 0.122], quality excess 0.089 [0.061, 0.120], optimal rate 0.781 [0.734, 0.825]
- by_distance_bin = 04-06 (n=120): exact excess 0.043 [0.027, 0.059], quality excess 0.037 [0.022, 0.054], optimal rate 0.659 [0.606, 0.707]

