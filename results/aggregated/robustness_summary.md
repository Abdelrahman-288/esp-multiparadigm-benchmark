# Robustness summary: every setting outside S1-P2/P3 (tuned, tabular, imbalance none, M=50)

+/- is the standard deviation, not a confidence interval. 'better'/'worse' only when Holm p < 0.05. 'Never predicts' lists classes present in the pooled test set that the method never outputs.

## P1: random 5-fold (LEAKY reference only)

Rows of the same pump are in train and test; compare with P2/P3 to see the inflation.

| # | Method | Fidelity | Macro-F1 | Misalign. recall | Rubbing recall | Forgetting | runs |
|--:|:--|:--|--:|--:|--:|--:|--:|
| 1 | joint | FAITHFUL | 0.819 +/- 0.026 | 0.540 +/- 0.139 | 0.648 +/- 0.129 | 0.000 | 25 |
| 2 | dyn_expand | ADAPTED | 0.701 +/- 0.083 | 0.386 +/- 0.235 | 0.828 +/- 0.108 | 0.073 | 25 |
| 3 | icarl | FAITHFUL | 0.637 +/- 0.031 | 0.817 +/- 0.093 | 0.539 +/- 0.143 | 0.085 | 25 |
| 4 | gdumb | FAITHFUL | 0.615 +/- 0.038 | 0.920 +/- 0.079 | 0.788 +/- 0.091 | 0.041 | 25 |
| 5 | memo | ADAPTED | 0.598 +/- 0.048 | 0.000 +/- 0.000 | 0.323 +/- 0.158 | 0.047 | 25 |
| 6 | expert_gate | ADAPTED | 0.542 +/- 0.045 | 0.331 +/- 0.219 | 0.550 +/- 0.273 | 0.083 | 25 |
| 7 | dggn_fscfd | INSPIRED-BY | 0.525 +/- 0.070 | 0.220 +/- 0.251 | 0.877 +/- 0.098 | 0.122 | 25 |
| 8 | er | FAITHFUL | 0.499 +/- 0.081 | 0.254 +/- 0.265 | 0.618 +/- 0.241 | 0.260 | 25 |
| 9 | lucir | FAITHFUL | 0.460 +/- 0.048 | 1.000 +/- 0.000 | 0.719 +/- 0.164 | 0.250 | 25 |
| 10 | balanced_er | FAITHFUL | 0.438 +/- 0.056 | 0.000 +/- 0.000 | 0.963 +/- 0.051 | 0.144 | 25 |
| 11 | scil | INSPIRED-BY | 0.429 +/- 0.033 | 0.000 +/- 0.000 | 0.010 +/- 0.019 | 0.078 | 25 |
| 12 | der_plus | FAITHFUL | 0.428 +/- 0.040 | 0.000 +/- 0.000 | 0.268 +/- 0.220 | 0.095 | 25 |
| 13 | foster | ADAPTED | 0.417 +/- 0.071 | 1.000 +/- 0.000 | 0.452 +/- 0.268 | 0.420 | 25 |
| 14 | finetune | FAITHFUL | 0.400 +/- 0.033 | 0.000 +/- 0.000 | 0.001 +/- 0.003 | 0.113 | 25 |
| 15 | asbr_cl | ADAPTED | 0.374 +/- 0.065 | 0.000 +/- 0.000 | 0.204 +/- 0.196 | 0.166 | 25 |

No significance tests: 5 folds < 6 blocks -> LOW POWER.

## P4: leave-3-pumps-out x 5

S1, 5 repeats of 3 held-out pumps.

| # | Method | Fidelity | Macro-F1 | Misalign. recall | Rubbing recall | Forgetting | runs |
|--:|:--|:--|--:|--:|--:|--:|--:|
| 1 | joint | FAITHFUL | 0.732 +/- 0.162 | 0.593 +/- 0.409 | 0.453 +/- 0.189 | 0.000 | 25 |
| 2 | dyn_expand | ADAPTED | 0.679 +/- 0.157 | 0.555 +/- 0.327 | 0.758 +/- 0.171 | 0.091 | 25 |
| 3 | icarl | FAITHFUL | 0.648 +/- 0.143 | 0.759 +/- 0.243 | 0.450 +/- 0.285 | 0.087 | 25 |
| 4 | memo | ADAPTED | 0.633 +/- 0.174 | 0.007 +/- 0.019 | 0.387 +/- 0.320 | 0.034 | 25 |
| 5 | gdumb | FAITHFUL | 0.608 +/- 0.149 | 0.884 +/- 0.159 | 0.539 +/- 0.306 | 0.090 | 25 |
| 6 | expert_gate | ADAPTED | 0.578 +/- 0.168 | 0.431 +/- 0.323 | 0.450 +/- 0.370 | 0.096 | 25 |
| 7 | lucir | FAITHFUL | 0.557 +/- 0.159 | 0.849 +/- 0.200 | 0.512 +/- 0.266 | 0.251 | 25 |
| 8 | balanced_er | FAITHFUL | 0.554 +/- 0.159 | 0.000 +/- 0.000 | 0.797 +/- 0.233 | 0.118 | 25 |
| 9 | asbr_cl | ADAPTED | 0.540 +/- 0.219 | 0.000 +/- 0.000 | 0.235 +/- 0.322 | 0.094 | 25 |
| 10 | er | FAITHFUL | 0.534 +/- 0.142 | 0.294 +/- 0.325 | 0.556 +/- 0.290 | 0.247 | 25 |
| 11 | scil | INSPIRED-BY | 0.496 +/- 0.191 | 0.004 +/- 0.014 | 0.085 +/- 0.251 | 0.106 | 25 |
| 12 | dggn_fscfd | INSPIRED-BY | 0.481 +/- 0.116 | 0.368 +/- 0.290 | 0.527 +/- 0.365 | 0.325 | 25 |
| 13 | der_plus | FAITHFUL | 0.479 +/- 0.179 | 0.000 +/- 0.000 | 0.091 +/- 0.147 | 0.094 | 25 |
| 14 | finetune | FAITHFUL | 0.417 +/- 0.098 | 0.000 +/- 0.000 | 0.026 +/- 0.093 | 0.112 | 25 |
| 15 | foster | ADAPTED | 0.407 +/- 0.114 | 0.985 +/- 0.040 | 0.429 +/- 0.376 | 0.419 | 25 |

No significance tests: 5 folds < 6 blocks -> LOW POWER.

## P5: 25 % of training data

S1, P2 folds with 25 % of the training samples.

| # | Method | Fidelity | Macro-F1 | Misalign. recall | Rubbing recall | Forgetting | runs |
|--:|:--|:--|--:|--:|--:|--:|--:|
| 1 | joint | FAITHFUL | 0.672 +/- 0.096 | 0.407 +/- 0.365 | 0.353 +/- 0.198 | 0.000 | 20 |
| 2 | dyn_expand | ADAPTED | 0.648 +/- 0.097 | 0.659 +/- 0.305 | 0.325 +/- 0.250 | 0.074 | 20 |
| 3 | icarl | FAITHFUL | 0.570 +/- 0.123 | 0.748 +/- 0.286 | 0.387 +/- 0.182 | 0.098 | 20 |
| 4 | gdumb | FAITHFUL | 0.567 +/- 0.097 | 0.779 +/- 0.237 | 0.642 +/- 0.274 | 0.061 | 20 |
| 5 | memo | ADAPTED | 0.561 +/- 0.094 | 0.085 +/- 0.111 | 0.012 +/- 0.039 | 0.013 | 20 |
| 6 | expert_gate | ADAPTED | 0.519 +/- 0.081 | 0.439 +/- 0.330 | 0.167 +/- 0.197 | 0.106 | 20 |
| 7 | er | FAITHFUL | 0.510 +/- 0.138 | 0.650 +/- 0.342 | 0.467 +/- 0.251 | 0.199 | 20 |
| 8 | lucir | FAITHFUL | 0.483 +/- 0.139 | 0.776 +/- 0.195 | 0.711 +/- 0.274 | 0.215 | 20 |
| 9 | balanced_er | FAITHFUL | 0.446 +/- 0.105 | 0.000 +/- 0.000 | 0.010 +/- 0.032 | 0.114 | 20 |
| 10 | scil | INSPIRED-BY | 0.393 +/- 0.090 | 0.000 +/- 0.000 | 0.000 +/- 0.002 | 0.082 | 20 |
| 11 | dggn_fscfd | INSPIRED-BY | 0.369 +/- 0.122 | 0.434 +/- 0.198 | 0.756 +/- 0.158 | 0.207 | 20 |
| 12 | der_plus | FAITHFUL | 0.365 +/- 0.090 | 0.000 +/- 0.000 | 0.002 +/- 0.005 | 0.097 | 20 |
| 13 | foster | ADAPTED | 0.361 +/- 0.150 | 0.983 +/- 0.032 | 0.284 +/- 0.323 | 0.449 | 20 |
| 14 | asbr_cl | ADAPTED | 0.350 +/- 0.073 | 0.000 +/- 0.000 | 0.001 +/- 0.003 | 0.111 | 20 |
| 15 | finetune | FAITHFUL | 0.309 +/- 0.122 | 0.000 +/- 0.000 | 0.062 +/- 0.169 | 0.136 | 20 |

No significance tests: 4 folds < 6 blocks -> LOW POWER.

## S2: class-order robustness (P2, mean +/- std over 4 folds x 5 seeds per order)

| # | Method | misalignment_first | single_class_5stages | rubbing_first | unbalance_first | inverted | Mean over orders | runs |
|--:|:--|--:|--:|--:|--:|--:|--:|--:|
| 1 | joint | 0.620 +/- 0.100 | 0.625 +/- 0.088 | 0.631 +/- 0.094 | 0.676 +/- 0.089 | 0.650 +/- 0.099 | 0.640 | 100 |
| 2 | gdumb | 0.531 +/- 0.109 | 0.549 +/- 0.116 | 0.533 +/- 0.121 | 0.559 +/- 0.094 | 0.576 +/- 0.096 | 0.550 | 100 |
| 3 | icarl | 0.456 +/- 0.105 | 0.510 +/- 0.115 | 0.515 +/- 0.121 | 0.603 +/- 0.102 | 0.650 +/- 0.108 | 0.547 | 100 |
| 4 | lucir | 0.521 +/- 0.088 | 0.407 +/- 0.203 | 0.559 +/- 0.074 | 0.470 +/- 0.112 | 0.685 +/- 0.083 | 0.528 | 100 |
| 5 | memo | 0.520 +/- 0.120 | 0.495 +/- 0.113 | 0.566 +/- 0.113 | 0.485 +/- 0.131 | 0.522 +/- 0.119 | 0.518 | 100 |
| 6 | dyn_expand | 0.524 +/- 0.068 | 0.467 +/- 0.104 | 0.549 +/- 0.078 | 0.545 +/- 0.107 | 0.491 +/- 0.097 | 0.515 | 100 |
| 7 | asbr_cl | 0.413 +/- 0.120 | 0.457 +/- 0.109 | 0.432 +/- 0.088 | 0.436 +/- 0.105 | 0.618 +/- 0.104 | 0.471 | 100 |
| 8 | balanced_er | 0.407 +/- 0.080 | 0.401 +/- 0.160 | 0.393 +/- 0.095 | 0.470 +/- 0.167 | 0.660 +/- 0.129 | 0.466 | 100 |
| 9 | er | 0.452 +/- 0.085 | 0.415 +/- 0.137 | 0.438 +/- 0.080 | 0.463 +/- 0.113 | 0.504 +/- 0.088 | 0.455 | 100 |
| 10 | scil | 0.392 +/- 0.073 | 0.444 +/- 0.087 | 0.427 +/- 0.079 | 0.389 +/- 0.091 | 0.581 +/- 0.096 | 0.447 | 100 |
| 11 | foster | 0.511 +/- 0.082 | 0.365 +/- 0.114 | 0.507 +/- 0.058 | 0.381 +/- 0.107 | 0.469 +/- 0.101 | 0.447 | 100 |
| 12 | dggn_fscfd | 0.420 +/- 0.091 | 0.340 +/- 0.110 | 0.410 +/- 0.124 | 0.348 +/- 0.109 | 0.617 +/- 0.103 | 0.427 | 100 |
| 13 | expert_gate | 0.410 +/- 0.116 | 0.352 +/- 0.153 | 0.447 +/- 0.092 | 0.447 +/- 0.141 | 0.474 +/- 0.113 | 0.426 | 100 |
| 14 | der_plus | 0.235 +/- 0.065 | 0.263 +/- 0.079 | 0.246 +/- 0.075 | 0.323 +/- 0.117 | 0.448 +/- 0.093 | 0.303 | 100 |
| 15 | finetune | 0.197 +/- 0.032 | 0.202 +/- 0.038 | 0.199 +/- 0.032 | 0.226 +/- 0.070 | 0.399 +/- 0.051 | 0.245 | 100 |

No significance tests: 4 folds < 6 blocks -> LOW POWER.

## S3: domain-incremental, P2

Pump groups arrive one after another; every stage has all classes present in that group.

| # | Method | Fidelity | Macro-F1 | Misalign. recall | Rubbing recall | Forgetting | runs |
|--:|:--|:--|--:|--:|--:|--:|--:|
| 1 | joint | FAITHFUL | 0.655 +/- 0.084 | 0.401 +/- 0.263 | 0.333 +/- 0.150 | 0.000 | 20 |
| 2 | dggn_fscfd | INSPIRED-BY | 0.610 +/- 0.102 | 0.747 +/- 0.236 | 0.416 +/- 0.196 | 0.052 | 20 |
| 3 | expert_gate | ADAPTED | 0.601 +/- 0.118 | 0.353 +/- 0.367 | 0.269 +/- 0.155 | 0.044 | 20 |
| 4 | balanced_er | FAITHFUL | 0.600 +/- 0.107 | 0.794 +/- 0.207 | 0.472 +/- 0.248 | 0.073 | 20 |
| 5 | lucir | FAITHFUL | 0.586 +/- 0.077 | 0.846 +/- 0.168 | 0.428 +/- 0.231 | 0.098 | 20 |
| 6 | icarl | FAITHFUL | 0.575 +/- 0.105 | 0.900 +/- 0.109 | 0.582 +/- 0.282 | 0.077 | 20 |
| 7 | dyn_expand | ADAPTED | 0.562 +/- 0.124 | 0.288 +/- 0.334 | 0.425 +/- 0.232 | 0.106 | 20 |
| 8 | er | FAITHFUL | 0.556 +/- 0.131 | 0.356 +/- 0.301 | 0.350 +/- 0.157 | 0.104 | 20 |
| 9 | scil | INSPIRED-BY | 0.556 +/- 0.078 | 0.762 +/- 0.250 | 0.334 +/- 0.250 | 0.090 | 20 |
| 10 | asbr_cl | ADAPTED | 0.544 +/- 0.100 | 0.750 +/- 0.258 | 0.366 +/- 0.235 | 0.071 | 20 |
| 11 | foster | ADAPTED | 0.537 +/- 0.130 | 0.022 +/- 0.037 | 0.399 +/- 0.228 | 0.109 | 20 |
| 12 | der_plus | FAITHFUL | 0.534 +/- 0.121 | 0.206 +/- 0.190 | 0.280 +/- 0.206 | 0.050 | 20 |
| 13 | memo | ADAPTED | 0.533 +/- 0.114 | 0.272 +/- 0.300 | 0.403 +/- 0.209 | 0.122 | 20 |
| 14 | gdumb | FAITHFUL | 0.474 +/- 0.093 | 0.831 +/- 0.171 | 0.416 +/- 0.218 | 0.079 | 20 |
| 15 | finetune | FAITHFUL | 0.448 +/- 0.083 | 0.125 +/- 0.195 | 0.138 +/- 0.158 | 0.069 | 20 |

No significance tests: 4 folds < 6 blocks -> LOW POWER.

## S3: domain-incremental, P3 pooled

Same as above on the 11 LOPO folds.

Friedman over 11 pump blocks x 15 methods: chi2 = 57.03, p = 3.87e-07.

| # | Method | Fidelity | Pooled Macro-F1 | Misalign. recall | Rubbing recall | Forgetting | vs ER | Never predicts | seeds |
|--:|:--|:--|--:|--:|--:|--:|:--|:--|--:|
| 1 | joint | FAITHFUL | 0.678 +/- 0.031 | 0.257 +/- 0.072 | 0.458 +/- 0.031 | 0.000 | better | - | 5 |
| 2 | lucir | FAITHFUL | 0.657 +/- 0.022 | 0.771 +/- 0.039 | 0.503 +/- 0.049 | 0.083 | not distinguishable | - | 5 |
| 3 | expert_gate | ADAPTED | 0.640 +/- 0.056 | 0.246 +/- 0.056 | 0.451 +/- 0.172 | 0.033 | not distinguishable | - | 5 |
| 4 | dggn_fscfd | INSPIRED-BY | 0.639 +/- 0.011 | 0.649 +/- 0.053 | 0.510 +/- 0.044 | 0.072 | not distinguishable | - | 5 |
| 5 | balanced_er | FAITHFUL | 0.614 +/- 0.036 | 0.649 +/- 0.021 | 0.481 +/- 0.046 | 0.089 | not distinguishable | - | 5 |
| 6 | dyn_expand | ADAPTED | 0.609 +/- 0.037 | 0.354 +/- 0.142 | 0.396 +/- 0.052 | 0.086 | not distinguishable | - | 5 |
| 7 | scil | INSPIRED-BY | 0.588 +/- 0.021 | 0.649 +/- 0.076 | 0.441 +/- 0.056 | 0.101 | not distinguishable | - | 5 |
| 8 | memo | ADAPTED | 0.579 +/- 0.033 | 0.280 +/- 0.051 | 0.440 +/- 0.058 | 0.080 | not distinguishable | - | 5 |
| 9 | asbr_cl | ADAPTED | 0.573 +/- 0.030 | 0.620 +/- 0.056 | 0.447 +/- 0.034 | 0.111 | not distinguishable | - | 5 |
| 10 | icarl | FAITHFUL | 0.569 +/- 0.027 | 0.763 +/- 0.096 | 0.560 +/- 0.043 | 0.043 | not distinguishable | - | 5 |
| 11 | er | FAITHFUL | 0.557 +/- 0.028 | 0.291 +/- 0.088 | 0.394 +/- 0.108 | 0.106 | reference | - | 5 |
| 12 | foster | ADAPTED | 0.550 +/- 0.042 | 0.069 +/- 0.065 | 0.450 +/- 0.069 | 0.095 | not distinguishable | - | 5 |
| 13 | der_plus | FAITHFUL | 0.519 +/- 0.025 | 0.114 +/- 0.069 | 0.341 +/- 0.059 | 0.079 | not distinguishable | - | 5 |
| 14 | gdumb | FAITHFUL | 0.502 +/- 0.039 | 0.749 +/- 0.137 | 0.549 +/- 0.066 | 0.083 | not distinguishable | - | 5 |
| 15 | finetune | FAITHFUL | 0.450 +/- 0.018 | 0.026 +/- 0.045 | 0.137 +/- 0.033 | 0.100 | not distinguishable | Misalignment | 5 |

## S5: online stream with blurry boundaries, P3 pooled

One pass, batch size 10 (joint offline; GDumb trains on its memory with tuned epochs).

Friedman over 11 pump blocks x 15 methods: chi2 = 109.67, p = 6.47e-17.

| # | Method | Fidelity | Pooled Macro-F1 | Misalign. recall | Rubbing recall | Forgetting | vs ER | Never predicts | seeds |
|--:|:--|:--|--:|--:|--:|--:|:--|:--|--:|
| 1 | joint | FAITHFUL | 0.685 +/- 0.017 | 0.274 +/- 0.051 | 0.436 +/- 0.034 | 0.000 | better | - | 5 |
| 2 | gdumb | FAITHFUL | 0.569 +/- 0.034 | 0.734 +/- 0.114 | 0.599 +/- 0.110 | 0.041 | not distinguishable | - | 5 |
| 3 | icarl | FAITHFUL | 0.565 +/- 0.034 | 0.840 +/- 0.060 | 0.397 +/- 0.043 | 0.038 | not distinguishable | - | 5 |
| 4 | dyn_expand | ADAPTED | 0.510 +/- 0.016 | 0.057 +/- 0.071 | 0.670 +/- 0.085 | 0.033 | better | - | 5 |
| 5 | memo | ADAPTED | 0.472 +/- 0.031 | 0.000 +/- 0.000 | 0.043 +/- 0.036 | 0.009 | not distinguishable | Misalignment | 5 |
| 6 | balanced_er | FAITHFUL | 0.464 +/- 0.031 | 0.003 +/- 0.006 | 0.891 +/- 0.041 | 0.153 | not distinguishable | Misalignment | 5 |
| 7 | scil | INSPIRED-BY | 0.450 +/- 0.021 | 0.000 +/- 0.000 | 0.108 +/- 0.085 | 0.051 | not distinguishable | Misalignment | 5 |
| 8 | er | FAITHFUL | 0.390 +/- 0.028 | 0.000 +/- 0.000 | 0.700 +/- 0.100 | 0.111 | reference | Misalignment | 5 |
| 9 | lucir | FAITHFUL | 0.368 +/- 0.039 | 0.251 +/- 0.011 | 0.969 +/- 0.008 | 0.289 | not distinguishable | - | 5 |
| 10 | finetune | FAITHFUL | 0.361 +/- 0.024 | 0.000 +/- 0.000 | 0.004 +/- 0.008 | 0.092 | not distinguishable | Misalignment, Rubbing | 5 |
| 11 | expert_gate | ADAPTED | 0.341 +/- 0.040 | 0.191 +/- 0.171 | 0.128 +/- 0.093 | 0.093 | not distinguishable | - | 5 |
| 12 | der_plus | FAITHFUL | 0.341 +/- 0.029 | 0.000 +/- 0.000 | 0.000 +/- 0.000 | 0.097 | not distinguishable | Misalignment, Rubbing | 5 |
| 13 | dggn_fscfd | INSPIRED-BY | 0.314 +/- 0.036 | 0.129 +/- 0.099 | 0.971 +/- 0.008 | 0.361 | not distinguishable | - | 5 |
| 14 | asbr_cl | ADAPTED | 0.301 +/- 0.025 | 0.000 +/- 0.000 | 0.000 +/- 0.000 | 0.130 | not distinguishable | Misalignment, Rubbing | 5 |
| 15 | foster | ADAPTED | 0.299 +/- 0.019 | 0.323 +/- 0.215 | 0.079 +/- 0.075 | 0.214 | worse | - | 5 |

## P7: few-shot adaptation on the held-out pump, pooled

Pooled score is after adaptation. Pre-adapt F1 and gain are per-run means on the same test samples. expert_gate is not run on P7.

Friedman over 11 pump blocks x 14 methods: chi2 = 82.11, p = 4.42e-12.

| # | Method | Fidelity | Pooled Macro-F1 | Misalign. recall | Rubbing recall | Forgetting | Pre-adapt F1 (per run) | Gain (per run) | vs ER | Never predicts | seeds |
|--:|:--|:--|--:|--:|--:|--:|--:|--:|:--|:--|--:|
| 1 | joint | FAITHFUL | 0.764 +/- 0.013 | 0.650 +/- 0.103 | 0.835 +/- 0.016 | 0.000 | 0.731 +/- 0.215 | +0.054 | better | - | 5 |
| 2 | dyn_expand | ADAPTED | 0.745 +/- 0.007 | 0.877 +/- 0.031 | 0.816 +/- 0.039 | 0.096 | 0.691 +/- 0.186 | +0.093 | better | - | 5 |
| 3 | memo | ADAPTED | 0.736 +/- 0.006 | 0.840 +/- 0.043 | 0.806 +/- 0.015 | 0.038 | 0.675 +/- 0.203 | +0.091 | better | - | 5 |
| 4 | der_plus | FAITHFUL | 0.693 +/- 0.021 | 0.720 +/- 0.105 | 0.685 +/- 0.045 | 0.157 | 0.473 +/- 0.199 | +0.248 | not distinguishable | - | 5 |
| 5 | asbr_cl | ADAPTED | 0.665 +/- 0.012 | 0.540 +/- 0.078 | 0.777 +/- 0.037 | 0.168 | 0.509 +/- 0.226 | +0.198 | not distinguishable | - | 5 |
| 6 | scil | INSPIRED-BY | 0.659 +/- 0.023 | 0.577 +/- 0.079 | 0.699 +/- 0.074 | 0.135 | 0.483 +/- 0.200 | +0.211 | not distinguishable | - | 5 |
| 7 | finetune | FAITHFUL | 0.650 +/- 0.012 | 0.463 +/- 0.060 | 0.621 +/- 0.102 | 0.229 | 0.342 +/- 0.179 | +0.344 | not distinguishable | - | 5 |
| 8 | lucir | FAITHFUL | 0.638 +/- 0.015 | 0.663 +/- 0.088 | 0.809 +/- 0.048 | 0.269 | 0.572 +/- 0.237 | +0.145 | better | - | 5 |
| 9 | gdumb | FAITHFUL | 0.627 +/- 0.028 | 0.797 +/- 0.095 | 0.773 +/- 0.072 | 0.057 | 0.624 +/- 0.199 | +0.068 | not distinguishable | - | 5 |
| 10 | icarl | FAITHFUL | 0.615 +/- 0.007 | 0.683 +/- 0.097 | 0.627 +/- 0.098 | 0.085 | 0.635 +/- 0.186 | +0.030 | not distinguishable | - | 5 |
| 11 | foster | ADAPTED | 0.603 +/- 0.025 | 0.887 +/- 0.084 | 0.706 +/- 0.044 | 0.389 | 0.478 +/- 0.196 | +0.168 | not distinguishable | - | 5 |
| 12 | balanced_er | FAITHFUL | 0.578 +/- 0.020 | 0.147 +/- 0.149 | 0.799 +/- 0.053 | 0.186 | 0.569 +/- 0.221 | +0.130 | not distinguishable | - | 5 |
| 13 | er | FAITHFUL | 0.569 +/- 0.022 | 0.650 +/- 0.244 | 0.730 +/- 0.058 | 0.279 | 0.550 +/- 0.221 | +0.112 | reference | - | 5 |
| 14 | dggn_fscfd | INSPIRED-BY | 0.542 +/- 0.038 | 0.397 +/- 0.239 | 0.749 +/- 0.069 | 0.439 | 0.363 +/- 0.154 | +0.295 | not distinguishable | - | 5 |

