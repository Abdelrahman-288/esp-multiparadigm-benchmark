# Replay-memory size sweep (Step 5C): S1, P3 pooled, tuned, tabular, imbalance none

Tuned HPs were chosen at M=50 and reused for every M (not re-tuned). +/- is the standard deviation over seeds, not a CI. 'better'/'worse' vs M=50 only when Holm p < 0.05 on the 11 P3 pump blocks.

## er

Friedman over 11 pump blocks x 5 memory sizes: chi2 = 29.31, p = 6.76e-06.

| M | P3 pooled Macro-F1 | Misalign. recall | Rubbing recall | Forgetting | Train time/run (s) | vs M=50 | Never predicts | seeds |
|--:|--:|--:|--:|--:|--:|:--|:--|--:|
| 20 | 0.350 +/- 0.039 | 0.049 +/- 0.049 | 0.196 +/- 0.048 | 0.415 | 24.9 | worse | - | 5 |
| 50 | 0.464 +/- 0.031 | 0.280 +/- 0.183 | 0.316 +/- 0.110 | 0.289 | 22.7 | reference | - | 5 |
| 100 | 0.416 +/- 0.058 | 0.229 +/- 0.150 | 0.245 +/- 0.061 | 0.325 | 24.3 | not distinguishable | - | 5 |
| 200 | 0.498 +/- 0.043 | 0.211 +/- 0.047 | 0.301 +/- 0.083 | 0.225 | 24.9 | better | - | 5 |
| 500 | 0.506 +/- 0.049 | 0.231 +/- 0.158 | 0.363 +/- 0.040 | 0.222 | 22.9 | better | - | 5 |

## balanced_er

Friedman over 11 pump blocks x 5 memory sizes: chi2 = 22.76, p = 1.41e-04.

| M | P3 pooled Macro-F1 | Misalign. recall | Rubbing recall | Forgetting | Train time/run (s) | vs M=50 | Never predicts | seeds |
|--:|--:|--:|--:|--:|--:|:--|:--|--:|
| 20 | 0.397 +/- 0.027 | 0.000 +/- 0.000 | 0.789 +/- 0.130 | 0.248 | 6.9 | worse | Misalignment | 5 |
| 50 | 0.434 +/- 0.032 | 0.000 +/- 0.000 | 0.709 +/- 0.076 | 0.191 | 7.5 | reference | Misalignment | 5 |
| 100 | 0.457 +/- 0.035 | 0.000 +/- 0.000 | 0.937 +/- 0.048 | 0.137 | 7.5 | not distinguishable | Misalignment | 5 |
| 200 | 0.475 +/- 0.031 | 0.000 +/- 0.000 | 0.786 +/- 0.121 | 0.163 | 8.0 | not distinguishable | Misalignment | 5 |
| 500 | 0.465 +/- 0.031 | 0.000 +/- 0.000 | 0.823 +/- 0.093 | 0.146 | 9.6 | not distinguishable | Misalignment | 5 |

## icarl

Friedman over 11 pump blocks x 5 memory sizes: chi2 = 4.29, p = 3.68e-01.

| M | P3 pooled Macro-F1 | Misalign. recall | Rubbing recall | Forgetting | Train time/run (s) | vs M=50 | Never predicts | seeds |
|--:|--:|--:|--:|--:|--:|:--|:--|--:|
| 20 | 0.548 +/- 0.026 | 0.634 +/- 0.134 | 0.566 +/- 0.055 | 0.104 | 11.2 | not distinguishable | - | 5 |
| 50 | 0.567 +/- 0.024 | 0.671 +/- 0.119 | 0.483 +/- 0.101 | 0.099 | 11.8 | reference | - | 5 |
| 100 | 0.566 +/- 0.016 | 0.657 +/- 0.130 | 0.509 +/- 0.117 | 0.102 | 11.2 | not distinguishable | - | 5 |
| 200 | 0.567 +/- 0.013 | 0.697 +/- 0.084 | 0.510 +/- 0.106 | 0.106 | 12.3 | not distinguishable | - | 5 |
| 500 | 0.586 +/- 0.014 | 0.669 +/- 0.099 | 0.501 +/- 0.117 | 0.097 | 12.6 | not distinguishable | - | 5 |

## gdumb

Friedman over 11 pump blocks x 5 memory sizes: chi2 = 35.49, p = 3.68e-07.

| M | P3 pooled Macro-F1 | Misalign. recall | Rubbing recall | Forgetting | Train time/run (s) | vs M=50 | Never predicts | seeds |
|--:|--:|--:|--:|--:|--:|:--|:--|--:|
| 20 | 0.450 +/- 0.019 | 0.840 +/- 0.100 | 0.403 +/- 0.100 | 0.076 | 0.5 | worse | - | 5 |
| 50 | 0.548 +/- 0.025 | 0.763 +/- 0.098 | 0.541 +/- 0.145 | 0.065 | 0.8 | reference | - | 5 |
| 100 | 0.580 +/- 0.019 | 0.817 +/- 0.057 | 0.699 +/- 0.112 | 0.075 | 1.5 | not distinguishable | - | 5 |
| 200 | 0.622 +/- 0.032 | 0.731 +/- 0.085 | 0.710 +/- 0.075 | 0.070 | 2.5 | better | - | 5 |
| 500 | 0.649 +/- 0.023 | 0.554 +/- 0.114 | 0.754 +/- 0.073 | 0.050 | 5.4 | better | - | 5 |

## dggn_fscfd

Friedman over 11 pump blocks x 5 memory sizes: chi2 = 13.89, p = 7.65e-03.

| M | P3 pooled Macro-F1 | Misalign. recall | Rubbing recall | Forgetting | Train time/run (s) | vs M=50 | Never predicts | seeds |
|--:|--:|--:|--:|--:|--:|:--|:--|--:|
| 20 | 0.218 +/- 0.032 | 0.086 +/- 0.082 | 0.220 +/- 0.095 | 0.555 | 8.7 | worse | - | 5 |
| 50 | 0.351 +/- 0.027 | 0.291 +/- 0.172 | 0.383 +/- 0.056 | 0.443 | 9.4 | reference | - | 5 |
| 100 | 0.300 +/- 0.023 | 0.377 +/- 0.223 | 0.321 +/- 0.087 | 0.449 | 9.3 | not distinguishable | - | 5 |
| 200 | 0.349 +/- 0.026 | 0.280 +/- 0.185 | 0.368 +/- 0.244 | 0.443 | 10.0 | not distinguishable | - | 5 |
| 500 | 0.360 +/- 0.035 | 0.374 +/- 0.113 | 0.359 +/- 0.148 | 0.441 | 11.9 | not distinguishable | - | 5 |

