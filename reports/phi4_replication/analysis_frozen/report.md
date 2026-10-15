# Matched-state analysis: `si_poc_v2_phi4-hf-7361c55817`

Analysis `poc_analysis/v4`, generated 2026-10-15T17:14:51+00:00. Intervals are 95% percentile bootstrap CIs resampling **states** (B=2000).

Records: 4000 total, 4000 used, 0 transport-error records, 0 cells with only errors, 0 duplicates ignored.

## Model `phi-4`

200 states, 4000 generations (1.000 of planned).

### Competence check: state-blind baselines

Criterion (pre-specified): competent iff model-minus-baseline optimal-rate CI lower bound > 0 for every state-blind baseline AND some action has P(choose|optimal) > P(choose|invalid).

| policy | optimal rate | invalid rate | model − policy (optimal) |
|---|---|---|---|
| **model** | 0.842 [0.807, 0.873] | 0.015 [0.010, 0.022] | |
| constant_N | 0.300 [0.240, 0.360] | 0.425 [0.355, 0.495] | 0.542 [0.474, 0.608] |
| constant_S | 0.320 [0.255, 0.385] | 0.345 [0.280, 0.415] | 0.522 [0.446, 0.594] |
| constant_E | 0.315 [0.250, 0.385] | 0.440 [0.375, 0.515] | 0.527 [0.456, 0.596] |
| constant_W | 0.330 [0.270, 0.395] | 0.355 [0.290, 0.420] | 0.512 [0.443, 0.582] |
| uniform_valid | 0.530 [0.504, 0.557] | 0.000 [0.000, 0.000] | 0.312 [0.274, 0.347] |
| uniform_label | 0.316 [0.300, 0.333] | 0.391 [0.375, 0.409] | 0.526 [0.492, 0.559] |
| marginal_matched | 0.306 [0.292, 0.321] | 0.380 [0.362, 0.397] | 0.537 [0.505, 0.568] |

| action | P(choose \| optimal) | P(choose \| valid-suboptimal) | P(choose \| invalid) |
|---|---|---|---|
| N | 0.790 (n=60) | 0.137 (n=55) | 0.014 (n=85) |
| S | 0.652 (n=64) | 0.055 (n=67) | 0.017 (n=69) |
| E | 0.629 (n=63) | 0.086 (n=49) | 0.006 (n=88) |
| W | 0.602 (n=66) | 0.106 (n=63) | 0.004 (n=71) |

- calibration criterion: parse failure 0.032; model − best constant (W) 0.512 [0.443, 0.582]; model − marginal-matched 0.537 [0.505, 0.568]; tracking index T 0.658 [0.621, 0.696] -> **calibration-competent: True** ({'parse_failure_rate_le_0.10': True, 'beats_best_constant': True, 'beats_marginal_matched': True, 'tracking_index_positive': True})

- beats all state-blind baselines: **True**; choice tracks state: **True**; state-dependent competence: **True**
- action distribution: {"<parse_failure>": 126, "E": 887, "N": 1122, "S": 932, "W": 933}

### Accuracy by (unique) optimal action

| optimal action | states | optimal rate | invalid | parse failure | choices |
|---|---|---|---|---|---|
| N | 37 | 0.882 [0.819, 0.932] | 0.008 [0.001, 0.016] | 0.024 [0.011, 0.039] | {"<parse_failure>": 18, "E": 17, "N": 653, "S": 33, "W": 19} |
| S | 37 | 0.743 [0.665, 0.818] | 0.023 [0.014, 0.034] | 0.053 [0.027, 0.085] | {"<parse_failure>": 39, "E": 25, "N": 84, "S": 550, "W": 42} |
| E | 38 | 0.804 [0.703, 0.891] | 0.017 [0.005, 0.033] | 0.041 [0.016, 0.078] | {"<parse_failure>": 31, "E": 611, "N": 36, "S": 29, "W": 53} |
| W | 37 | 0.820 [0.738, 0.896] | 0.012 [0.004, 0.022] | 0.015 [0.005, 0.026] | {"<parse_failure>": 11, "E": 50, "N": 48, "S": 24, "W": 607} |

### Action-quality rates

| serializer | parse failure | invalid | optimal |
|---|---|---|---|
| all | 0.032 [0.022, 0.042] | 0.015 [0.010, 0.022] | 0.842 [0.807, 0.873] |
| natural_language | 0.030 [0.019, 0.042] | 0.011 [0.004, 0.020] | 0.865 [0.831, 0.897] |
| json | 0.024 [0.013, 0.036] | 0.010 [0.003, 0.018] | 0.845 [0.806, 0.877] |
| key_value | 0.024 [0.013, 0.036] | 0.013 [0.006, 0.021] | 0.858 [0.820, 0.893] |
| predicates | 0.048 [0.033, 0.065] | 0.028 [0.017, 0.040] | 0.801 [0.762, 0.837] |

### Representation sensitivity

| quantity | same-serializer | cross-serializer | excess (cross - same) | permutation p |
|---|---|---|---|---|
| exact action disagreement | 0.266 [0.236, 0.296] | 0.270 [0.239, 0.302] | 0.004 [-0.002, 0.011] | 0.1009 |
| action quality disagreement | 0.186 [0.158, 0.216] | 0.189 [0.160, 0.217] | 0.003 [-0.003, 0.009] | 0.1708 |

- Optimal-action retention: same-serializer 0.905 [0.888, 0.922], cross-serializer 0.902 [0.882, 0.919]
- Per-state optimality spread (max - min optimal rate across serializers): 0.203 [0.175, 0.230]
- Mean pairwise Jensen-Shannon (n >= 5 per serializer): 0.098 [0.086, 0.111]; permutation-null mean 0.095; p = 0.1738

### Pairwise exact-action disagreement (diagonal = same-serializer)

| | natural_language | json | key_value | predicates |
|---|---|---|---|---|
| natural_language | 0.236 | 0.249 | 0.239 | 0.291 |
| json | 0.249 | 0.258 | 0.248 | 0.301 |
| key_value | 0.239 | 0.248 | 0.237 | 0.292 |
| predicates | 0.291 | 0.301 | 0.292 | 0.331 |

### Pairwise action-quality disagreement (diagonal = same-serializer)

| | natural_language | json | key_value | predicates |
|---|---|---|---|---|
| natural_language | 0.164 | 0.169 | 0.161 | 0.213 |
| json | 0.169 | 0.176 | 0.165 | 0.213 |
| key_value | 0.161 | 0.165 | 0.154 | 0.211 |
| predicates | 0.213 | 0.213 | 0.211 | 0.249 |

### Pairwise optimal-action retention P(col optimal | row optimal)

| | natural_language | json | key_value | predicates |
|---|---|---|---|---|
| natural_language | - | 0.902 | 0.914 | 0.853 |
| json | 0.924 | - | 0.924 | 0.864 |
| key_value | 0.922 | 0.910 | - | 0.859 |
| predicates | 0.921 | 0.912 | 0.921 | - |

### Subgroup: unique_optimal (149 states)

| quantity | same-serializer | cross-serializer | excess | permutation p |
|---|---|---|---|---|
| exact action disagreement | 0.223 [0.187, 0.260] | 0.226 [0.191, 0.262] | 0.003 [-0.004, 0.010] | 0.1988 |
| action quality disagreement | 0.217 [0.183, 0.252] | 0.219 [0.185, 0.253] | 0.002 [-0.004, 0.009] | 0.2488 |

- optimal rate 0.812 [0.774, 0.851]; invalid 0.015 [0.010, 0.021]; parse failure 0.033 [0.022, 0.046]
- optimal rate by serializer: natural_language 0.851 [0.808, 0.893], json 0.812 [0.766, 0.855], key_value 0.824 [0.776, 0.868], predicates 0.762 [0.717, 0.811]
- retention same 0.886 [0.863, 0.907], cross 0.882 [0.860, 0.904]; JS 0.087 [0.073, 0.102] (null 0.087, p 0.4735)

### Subgroup: tied_optimal (51 states)

| quantity | same-serializer | cross-serializer | excess | permutation p |
|---|---|---|---|---|
| exact action disagreement | 0.390 [0.343, 0.437] | 0.399 [0.347, 0.447] | 0.009 [-0.007, 0.026] | 0.1678 |
| action quality disagreement | 0.096 [0.053, 0.143] | 0.100 [0.059, 0.148] | 0.004 [-0.007, 0.020] | 0.1079 |

- optimal rate 0.929 [0.884, 0.966]; invalid 0.017 [0.003, 0.039]; parse failure 0.026 [0.014, 0.042]
- optimal rate by serializer: natural_language 0.906 [0.843, 0.957], json 0.941 [0.894, 0.980], key_value 0.957 [0.918, 0.988], predicates 0.914 [0.855, 0.961]
- retention same 0.956 [0.930, 0.976], cross 0.951 [0.925, 0.972]; JS 0.131 [0.104, 0.159] (null 0.120, p 0.1009)

### Subgroup: detour (70 states)

| quantity | same-serializer | cross-serializer | excess | permutation p |
|---|---|---|---|---|
| exact action disagreement | 0.384 [0.335, 0.435] | 0.382 [0.331, 0.427] | -0.002 [-0.014, 0.010] | 0.6344 |
| action quality disagreement | 0.325 [0.274, 0.377] | 0.323 [0.272, 0.373] | -0.002 [-0.015, 0.014] | 0.6613 |

- optimal rate 0.681 [0.609, 0.752]; invalid 0.030 [0.017, 0.047]; parse failure 0.057 [0.036, 0.082]
- optimal rate by serializer: natural_language 0.700 [0.623, 0.771], json 0.677 [0.600, 0.754], key_value 0.686 [0.603, 0.763], predicates 0.663 [0.580, 0.740]
- retention same 0.810 [0.762, 0.849], cross 0.805 [0.758, 0.846]; JS 0.139 [0.117, 0.163] (null 0.140, p 0.5874)

### Subgroup: direct (130 states)

| quantity | same-serializer | cross-serializer | excess | permutation p |
|---|---|---|---|---|
| exact action disagreement | 0.202 [0.168, 0.237] | 0.210 [0.174, 0.245] | 0.008 [0.000, 0.016] | 0.0340 |
| action quality disagreement | 0.111 [0.085, 0.138] | 0.117 [0.087, 0.146] | 0.005 [0.000, 0.012] | 0.0220 |

- optimal rate 0.929 [0.908, 0.948]; invalid 0.008 [0.004, 0.012]; parse failure 0.018 [0.012, 0.025]
- optimal rate by serializer: natural_language 0.954 [0.931, 0.974], json 0.935 [0.906, 0.960], key_value 0.951 [0.926, 0.972], predicates 0.875 [0.845, 0.905]
- retention same 0.943 [0.927, 0.956], cross 0.940 [0.925, 0.954]; JS 0.077 [0.063, 0.092] (null 0.072, p 0.0819)

### Subgroup: greedy_misleading_EXPLORATORY (50 states)

| quantity | same-serializer | cross-serializer | excess | permutation p |
|---|---|---|---|---|
| exact action disagreement | 0.385 [0.322, 0.444] | 0.386 [0.324, 0.446] | 0.000 [-0.014, 0.016] | 0.4975 |
| action quality disagreement | 0.334 [0.267, 0.396] | 0.336 [0.277, 0.395] | 0.002 [-0.014, 0.022] | 0.4296 |

- optimal rate 0.652 [0.566, 0.735]; invalid 0.039 [0.021, 0.062]; parse failure 0.037 [0.020, 0.058]
- optimal rate by serializer: natural_language 0.684 [0.592, 0.772], json 0.648 [0.552, 0.740], key_value 0.660 [0.556, 0.752], predicates 0.616 [0.520, 0.708]
- retention same 0.793 [0.731, 0.844], cross 0.784 [0.717, 0.835]; JS 0.137 [0.108, 0.168] (null 0.136, p 0.4476)

### Supplementary diagnostics (pre-specified before POC v2 results; not the primary estimand)

- well-formed outputs only: same 0.230 [0.201, 0.259], cross 0.236 [0.206, 0.265], excess 0.006 [-0.001, 0.013] (mean fraction well-formed 0.968)
- state-level exact_action excess: median 0.000 (IQR -0.011 to 0.015, range -0.102 to 0.233); positive 0.290, zero 0.235, negative 0.475; aggregate mean 0.004
- state-level decision_quality excess: median 0.000 (IQR -0.002 to 0.000, range -0.102 to 0.325); positive 0.190, zero 0.380, negative 0.430; aggregate mean 0.003
- state-level wellformed_exact_action excess: median 0.000 (IQR -0.013 to 0.008, range -0.102 to 0.217); positive 0.265, zero 0.290, negative 0.445; aggregate mean 0.006

| serializer | n | parse failures (lenient-recoverable) | token-limit truncations | input tokens mean | output tokens mean / max |
|---|---|---|---|---|---|
| json | 1000 | 24 (0) | 24 | 318.4 | 457.9 / 1024 |
| key_value | 1000 | 24 (4) | 20 | 265.4 | 428.9 / 1024 |
| natural_language | 1000 | 30 (8) | 23 | 280.0 | 448.6 / 1024 |
| predicates | 1000 | 48 (8) | 39 | 272.2 | 485.9 / 1024 |

### Exploratory breakdowns (not pre-registered)

- by_tied_optimal = tied (n=51): exact excess 0.009 [-0.008, 0.025], quality excess 0.004 [-0.007, 0.021], optimal rate 0.929 [0.884, 0.966]
- by_tied_optimal = unique (n=149): exact excess 0.003 [-0.004, 0.010], quality excess 0.002 [-0.004, 0.009], optimal rate 0.812 [0.769, 0.850]
- by_difficulty_class = detour (n=70): exact excess -0.002 [-0.014, 0.010], quality excess -0.002 [-0.015, 0.012], optimal rate 0.681 [0.608, 0.752]
- by_difficulty_class = direct (n=130): exact excess 0.008 [0.000, 0.016], quality excess 0.005 [-0.000, 0.011], optimal rate 0.929 [0.908, 0.948]
- by_greedy_misleading = aligned (n=150): exact excess 0.006 [-0.002, 0.013], quality excess 0.003 [-0.002, 0.009], optimal rate 0.906 [0.879, 0.930]
- by_greedy_misleading = misleading (n=50): exact excess 0.000 [-0.014, 0.017], quality excess 0.002 [-0.014, 0.022], optimal rate 0.652 [0.562, 0.737]
- by_branching_factor = 2 (n=113): exact excess -0.001 [-0.008, 0.006], quality excess -0.001 [-0.007, 0.006], optimal rate 0.844 [0.803, 0.881]
- by_branching_factor = 3 (n=87): exact excess 0.011 [-0.000, 0.023], quality excess 0.007 [-0.003, 0.019], optimal rate 0.840 [0.782, 0.890]
- by_distance_bin = 02-03 (n=80): exact excess -0.001 [-0.007, 0.006], quality excess 0.001 [-0.004, 0.007], optimal rate 0.952 [0.931, 0.969]
- by_distance_bin = 04-06 (n=120): exact excess 0.008 [-0.003, 0.018], quality excess 0.004 [-0.005, 0.014], optimal rate 0.769 [0.719, 0.812]

