# Input representation (Step 6): S1, P3 pooled, tuned, imbalance none, M=50

HPs were tuned on tabular features only and reused for spectrum_band (Conv1DNet) and patches (PatchTransformer): the non-tabular rows are 'tabular-tuned', not tuned for their own input. dyn_expand/memo/foster are not run (their branch split is implemented for the tabular MLP only). +/- is the standard deviation over seeds. 'better'/'worse' vs tabular only when Holm p < 0.05 on the 11 P3 pump blocks.

## joint

Friedman over 11 pump blocks x 3 modalities: chi2 = 14.36, p = 7.60e-04.

| Modality | P3 pooled Macro-F1 | Misalign. recall | Rubbing recall | Forgetting | Train time/run (s) | Latency (ms/sample) | vs tabular | Never predicts | seeds |
|:--|--:|--:|--:|--:|--:|--:|:--|:--|--:|
| tabular | 0.671 +/- 0.026 | 0.237 +/- 0.019 | 0.463 +/- 0.010 | 0.000 | 7.6 | 0.049 | reference | - | 5 |
| spectrum_band | 0.398 +/- 0.024 | 0.034 +/- 0.025 | 0.023 +/- 0.021 | 0.000 | 23.7 | 0.279 | worse | - | 5 |
| patches | 0.361 +/- 0.020 | 0.000 +/- 0.000 | 0.028 +/- 0.009 | 0.000 | 84.2 | 0.855 | worse | Misalignment | 5 |

## finetune

Friedman over 11 pump blocks x 3 modalities: chi2 = 4.33, p = 1.15e-01.

| Modality | P3 pooled Macro-F1 | Misalign. recall | Rubbing recall | Forgetting | Train time/run (s) | Latency (ms/sample) | vs tabular | Never predicts | seeds |
|:--|--:|--:|--:|--:|--:|--:|:--|:--|--:|
| tabular | 0.253 +/- 0.032 | 0.000 +/- 0.000 | 0.000 +/- 0.000 | 0.242 | 5.4 | 0.051 | reference | Misalignment, Rubbing | 5 |
| spectrum_band | 0.197 +/- 0.013 | 0.000 +/- 0.000 | 0.002 +/- 0.004 | 0.138 | 35.8 | 0.639 | not distinguishable | Misalignment, Rubbing | 5 |
| patches | 0.260 +/- 0.036 | 0.000 +/- 0.000 | 0.005 +/- 0.010 | 0.191 | 26.4 | 0.299 | not distinguishable | Misalignment, Rubbing | 5 |

## er

Friedman over 11 pump blocks x 3 modalities: chi2 = 17.64, p = 1.48e-04.

| Modality | P3 pooled Macro-F1 | Misalign. recall | Rubbing recall | Forgetting | Train time/run (s) | Latency (ms/sample) | vs tabular | Never predicts | seeds |
|:--|--:|--:|--:|--:|--:|--:|:--|:--|--:|
| tabular | 0.464 +/- 0.031 | 0.280 +/- 0.183 | 0.316 +/- 0.110 | 0.289 | 22.7 | 0.048 | reference | - | 5 |
| spectrum_band | 0.259 +/- 0.018 | 0.306 +/- 0.212 | 0.014 +/- 0.017 | 0.434 | 29.6 | 0.113 | worse | - | 5 |
| patches | 0.219 +/- 0.028 | 0.829 +/- 0.089 | 0.004 +/- 0.007 | 0.544 | 37.0 | 0.128 | worse | - | 5 |

## gdumb

Friedman over 11 pump blocks x 3 modalities: chi2 = 16.55, p = 2.55e-04.

| Modality | P3 pooled Macro-F1 | Misalign. recall | Rubbing recall | Forgetting | Train time/run (s) | Latency (ms/sample) | vs tabular | Never predicts | seeds |
|:--|--:|--:|--:|--:|--:|--:|:--|:--|--:|
| tabular | 0.548 +/- 0.025 | 0.763 +/- 0.098 | 0.541 +/- 0.145 | 0.065 | 0.8 | 0.051 | reference | - | 5 |
| spectrum_band | 0.256 +/- 0.012 | 0.334 +/- 0.099 | 0.164 +/- 0.077 | 0.123 | 1.1 | 0.107 | worse | - | 5 |
| patches | 0.231 +/- 0.021 | 0.163 +/- 0.154 | 0.341 +/- 0.079 | 0.120 | 2.0 | 0.142 | worse | - | 5 |

## icarl

Friedman over 11 pump blocks x 3 modalities: chi2 = 11.09, p = 3.91e-03.

| Modality | P3 pooled Macro-F1 | Misalign. recall | Rubbing recall | Forgetting | Train time/run (s) | Latency (ms/sample) | vs tabular | Never predicts | seeds |
|:--|--:|--:|--:|--:|--:|--:|:--|:--|--:|
| tabular | 0.567 +/- 0.024 | 0.671 +/- 0.119 | 0.483 +/- 0.101 | 0.099 | 11.8 | 0.045 | reference | - | 5 |
| spectrum_band | 0.325 +/- 0.007 | 0.286 +/- 0.043 | 0.112 +/- 0.014 | 0.117 | 17.4 | 0.103 | worse | - | 5 |
| patches | 0.387 +/- 0.024 | 0.234 +/- 0.135 | 0.494 +/- 0.083 | 0.135 | 32.2 | 0.147 | worse | - | 5 |

## dggn_fscfd

Friedman over 11 pump blocks x 3 modalities: chi2 = 21.53, p = 2.11e-05.

| Modality | P3 pooled Macro-F1 | Misalign. recall | Rubbing recall | Forgetting | Train time/run (s) | Latency (ms/sample) | vs tabular | Never predicts | seeds |
|:--|--:|--:|--:|--:|--:|--:|:--|:--|--:|
| tabular | 0.351 +/- 0.027 | 0.291 +/- 0.172 | 0.383 +/- 0.056 | 0.443 | 9.4 | 0.044 | reference | - | 5 |
| spectrum_band | 0.160 +/- 0.010 | 0.151 +/- 0.149 | 0.027 +/- 0.032 | 0.623 | 13.2 | 0.098 | worse | - | 5 |
| patches | 0.080 +/- 0.017 | 0.503 +/- 0.213 | 0.005 +/- 0.004 | 0.748 | 21.1 | 0.140 | worse | Unbalance | 5 |

