# ESPset continual-learning benchmark: final results (second pass)

Built by `python scripts/final_report.py` from `results/runs/` only. Every number below comes from saved run files.

Rules applied everywhere: test pumps are never used for tuning, early stopping, scaling or model selection; scalers
are fitted on stage-0 training data; absent classes are NaN (never 0 or 1); 'better'/'worse' only with a
Holm-corrected paired Wilcoxon p < 0.05 on the 11 P3 pump blocks, otherwise 'not distinguishable'; fewer than 6
non-tied blocks is LOW POWER. Smoke runs (epochs <= 2) are excluded.

Known limitation of tuning: HPs were chosen on P2 fold-0 validation pumps (training pumps only). That validation set
contains 0 Misalignment samples (644 Normal, 34 Unbalance, 23 FaultySensor, 46 Rubbing), so tuning cannot reward
learning the last S1 stage. Methods whose tuned setting gives few updates on that 70-sample stage never predict
Misalignment (e.g. balanced_er: 12 epochs x 2 batches; with 21 or 60 epochs it fits all 70 training samples, checked
with scripts/diagnose_balanced_er.py on training data only). Tuned settings are kept as primary, as pre-registered.


---

# Results so far: tuned S1 benchmark (tabular, imbalance none, M=50)

Friedman over 11 P3 pump blocks x 26 methods: chi2 = 214.82, p = 4.18e-32.

P3 columns pool the predictions of the 11 held-out pumps per seed (6,032 test samples, 70 Misalignment), then mean +/- std over seeds. P2 = mean +/- std over folds x seeds. Forgetting/BWT, time and memory are per-run means on P3. Tests: paired Wilcoxon on the 11 P3 pump blocks, Holm-corrected within each column.

| # | Method | Fidelity | P3 pooled Macro-F1 | P2 Macro-F1 | Misalign. recall | Rubbing recall | Forgetting | BWT | Time/run (s) | Peak mem (MB) | Latency (ms/sample) | vs ER | vs DER++ | seeds |
|--:|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|:--|:--|--:|
| 1 | joint | FAITHFUL | 0.671 +/- 0.026 | 0.660 +/- 0.078 | 0.237 +/- 0.019 | 0.463 +/- 0.010 | 0.000 | +0.000 | 7.6 | 18 | 0.05 | better | better | 5 |
| 2 | cumulative | FAITHFUL | 0.667 +/- 0.018 | 0.687 +/- 0.084 | 0.297 +/- 0.095 | 0.396 +/- 0.028 | 0.042 | -0.017 | 22.3 | 18 | 0.05 | better | better | 5 |
| 3 | icarl | FAITHFUL | 0.567 +/- 0.024 | 0.576 +/- 0.100 | 0.671 +/- 0.119 | 0.483 +/- 0.101 | 0.099 | -0.075 | 11.8 | 18 | 0.05 | not distinguishable | better | 5 |
| 4 | dyn_expand | ADAPTED | 0.560 +/- 0.024 | 0.606 +/- 0.087 | 0.260 +/- 0.059 | 0.700 +/- 0.085 | 0.098 | -0.097 | 18.2 | 18 | 0.16 | better | not distinguishable | 5 |
| 5 | gdumb | FAITHFUL | 0.548 +/- 0.025 | 0.551 +/- 0.112 | 0.763 +/- 0.098 | 0.541 +/- 0.145 | 0.065 | -0.043 | 0.8 | 17 | 0.05 | not distinguishable | better | 5 |
| 6 | memo | ADAPTED | 0.540 +/- 0.030 | 0.560 +/- 0.091 | 0.000 +/- 0.000 | 0.312 +/- 0.080 | 0.038 | -0.005 | 21.1 | 18 | 0.11 | better | better | 5 |
| 7 | expert_gate | ADAPTED | 0.488 +/- 0.049 | 0.525 +/- 0.113 | 0.357 +/- 0.255 | 0.422 +/- 0.218 | 0.102 | -0.102 | 13.7 | 17 | 0.30 | not distinguishable | not distinguishable | 5 |
| 8 | lucir | FAITHFUL | 0.471 +/- 0.045 | 0.484 +/- 0.164 | 0.711 +/- 0.047 | 0.505 +/- 0.095 | 0.268 | -0.264 | 13.0 | 18 | 0.07 | not distinguishable | not distinguishable | 5 |
| 9 | er | FAITHFUL | 0.464 +/- 0.031 | 0.438 +/- 0.137 | 0.280 +/- 0.183 | 0.316 +/- 0.110 | 0.289 | -0.276 | 22.7 | 18 | 0.05 | reference | not distinguishable | 5 |
| 10 | balanced_er | FAITHFUL | 0.434 +/- 0.032 | 0.465 +/- 0.158 | 0.000 +/- 0.000 | 0.709 +/- 0.076 | 0.191 | -0.168 | 7.5 | 18 | 0.04 | not distinguishable | not distinguishable | 5 |
| 11 | foster | ADAPTED | 0.408 +/- 0.029 | 0.401 +/- 0.158 | 0.949 +/- 0.069 | 0.291 +/- 0.144 | 0.391 | -0.385 | 38.7 | 18 | 0.06 | not distinguishable | not distinguishable | 5 |
| 12 | der_plus | FAITHFUL | 0.395 +/- 0.045 | 0.373 +/- 0.098 | 0.000 +/- 0.000 | 0.196 +/- 0.124 | 0.167 | -0.093 | 21.1 | 18 | 0.05 | not distinguishable | reference | 5 |
| 13 | asbr_cl | ADAPTED | 0.378 +/- 0.008 | 0.440 +/- 0.089 | 0.000 +/- 0.000 | 0.257 +/- 0.095 | 0.184 | -0.084 | 16.1 | 18 | 0.04 | not distinguishable | not distinguishable | 5 |
| 14 | scil | INSPIRED-BY | 0.374 +/- 0.049 | 0.375 +/- 0.069 | 0.000 +/- 0.000 | 0.034 +/- 0.066 | 0.144 | -0.117 | 25.7 | 18 | 0.05 | not distinguishable | not distinguishable | 5 |
| 15 | dggn_fscfd | INSPIRED-BY | 0.351 +/- 0.027 | 0.340 +/- 0.104 | 0.291 +/- 0.172 | 0.383 +/- 0.056 | 0.443 | -0.439 | 9.4 | 18 | 0.04 | not distinguishable | not distinguishable | 5 |
| 16 | uciln | INSPIRED-BY | 0.301 +/- 0.023 | 0.313 +/- 0.065 | 0.000 +/- 0.000 | 0.001 +/- 0.003 | 0.192 | -0.184 | 35.0 | 18 | 0.04 | not distinguishable | not distinguishable | 5 |
| 17 | agem | FAITHFUL | 0.282 +/- 0.029 | 0.336 +/- 0.093 | 0.000 +/- 0.000 | 0.347 +/- 0.113 | 0.280 | -0.181 | 48.0 | 18 | 0.05 | worse | worse | 5 |
| 18 | lwf | FAITHFUL | 0.257 +/- 0.011 | 0.278 +/- 0.076 | 0.000 +/- 0.000 | 0.000 +/- 0.000 | 0.282 | -0.281 | 10.0 | 18 | 0.04 | worse | not distinguishable | 5 |
| 19 | si | FAITHFUL | 0.254 +/- 0.037 | 0.303 +/- 0.114 | 0.000 +/- 0.000 | 0.000 +/- 0.000 | 0.242 | -0.241 | 7.6 | 18 | 0.04 | worse | worse | 5 |
| 20 | finetune | FAITHFUL | 0.253 +/- 0.032 | 0.303 +/- 0.114 | 0.000 +/- 0.000 | 0.000 +/- 0.000 | 0.242 | -0.241 | 5.4 | 18 | 0.05 | worse | worse | 5 |
| 21 | online_ewc | FAITHFUL | 0.253 +/- 0.038 | 0.300 +/- 0.110 | 0.000 +/- 0.000 | 0.000 +/- 0.000 | 0.248 | -0.246 | 6.2 | 18 | 0.05 | worse | worse | 5 |
| 22 | der | FAITHFUL | 0.250 +/- 0.028 | 0.242 +/- 0.086 | 0.223 +/- 0.108 | 0.006 +/- 0.008 | 0.425 | -0.423 | 38.9 | 18 | 0.05 | worse | not distinguishable | 5 |
| 23 | risca_replay | INSPIRED-BY | 0.235 +/- 0.031 | 0.237 +/- 0.146 | 0.214 +/- 0.231 | 0.056 +/- 0.018 | 0.651 | -0.643 | 19.2 | 18 | 0.04 | not distinguishable | not distinguishable | 5 |
| 24 | cir_buffer | ADAPTED | 0.174 +/- 0.043 | 0.217 +/- 0.154 | 0.000 +/- 0.000 | 0.002 +/- 0.004 | 0.408 | -0.403 | 11.2 | 18 | 0.04 | worse | worse | 5 |
| 25 | mas | FAITHFUL | 0.091 +/- 0.038 | 0.087 +/- 0.082 | 0.406 +/- 0.151 | 0.052 +/- 0.091 | 0.788 | -0.788 | 11.0 | 18 | 0.05 | worse | worse | 5 |
| 26 | ewc | FAITHFUL | 0.007 +/- 0.001 | 0.004 +/- 0.006 | 0.034 +/- 0.069 | 0.088 +/- 0.019 | 0.824 | -0.824 | 7.4 | 18 | 0.04 | worse | worse | 5 |

+/- is the standard deviation, not a confidence interval. 'better'/'worse' only when Holm p < 0.05.

## Does the method learn every class?

Tuned settings are the primary result (pre-registered: chosen on training-pump validation only). The tuning score rewards keeping the 3 Stage-0 classes and never learning the single-class stages, so a method is flagged when a class never appears in its predictions over all 11 held-out pumps and all seeds. Flagged with tuned settings: 8 of 26 methods. Default-HP results (lr 0.003, 15 epochs) are shown as a secondary reference only.

| # | Method | Tuned: learns all classes? | Tuned P3 pooled Macro-F1 | Default P3 pooled Macro-F1 | Default: learns all classes? |
|--:|:--|:--|--:|--:|:--|
| 1 | joint | yes | 0.671 +/- 0.026 | 0.675 +/- 0.027 | yes |
| 2 | cumulative | yes | 0.667 +/- 0.018 | 0.669 +/- 0.012 | yes |
| 3 | icarl | yes | 0.567 +/- 0.024 | 0.522 +/- 0.029 | yes |
| 4 | dyn_expand | yes | 0.560 +/- 0.024 | n/a | n/a |
| 5 | gdumb | yes | 0.548 +/- 0.025 | 0.541 +/- 0.028 | yes |
| 6 | memo | yes | 0.540 +/- 0.030 | n/a | n/a |
| 7 | expert_gate | yes | 0.488 +/- 0.049 | n/a | n/a |
| 8 | lucir | yes | 0.471 +/- 0.045 | 0.482 +/- 0.034 | yes |
| 9 | er | yes | 0.464 +/- 0.031 | 0.429 +/- 0.015 | yes |
| 10 | balanced_er | yes | 0.434 +/- 0.032 | 0.388 +/- 0.045 | yes |
| 11 | foster | yes | 0.408 +/- 0.029 | n/a | n/a |
| 12 | der_plus | yes | 0.395 +/- 0.045 | 0.339 +/- 0.017 | yes |
| 13 | asbr_cl | NO: never predicts Misalignment | 0.378 +/- 0.008 | 0.258 +/- 0.018 | yes |
| 14 | scil | NO: never predicts Misalignment | 0.374 +/- 0.049 | 0.191 +/- 0.034 | yes |
| 15 | dggn_fscfd | yes | 0.351 +/- 0.027 | 0.383 +/- 0.031 | yes |
| 16 | uciln | NO: never predicts Misalignment | 0.301 +/- 0.023 | 0.143 +/- 0.032 | yes |
| 17 | agem | NO: never predicts Misalignment | 0.282 +/- 0.029 | 0.019 +/- 0.012 | NO: never predicts Normal |
| 18 | lwf | yes | 0.257 +/- 0.011 | 0.100 +/- 0.032 | yes |
| 19 | si | NO: never predicts Misalignment | 0.254 +/- 0.037 | 0.013 +/- 0.010 | NO: never predicts Normal |
| 20 | finetune | NO: never predicts Misalignment | 0.253 +/- 0.032 | 0.008 +/- 0.000 | NO: never predicts Normal, Unbalance, FaultySensor |
| 21 | online_ewc | NO: never predicts Misalignment | 0.253 +/- 0.038 | 0.008 +/- 0.001 | NO: never predicts Normal, Unbalance, FaultySensor |
| 22 | der | yes | 0.250 +/- 0.028 | n/a | n/a |
| 23 | risca_replay | yes | 0.235 +/- 0.031 | 0.218 +/- 0.054 | yes |
| 24 | cir_buffer | yes | 0.174 +/- 0.043 | 0.008 +/- 0.001 | NO: never predicts Normal, Unbalance, FaultySensor |
| 25 | mas | yes | 0.091 +/- 0.038 | 0.109 +/- 0.020 | yes |
| 26 | ewc | NO: never predicts Normal, Unbalance, FaultySensor | 0.007 +/- 0.001 | 0.008 +/- 0.001 | NO: never predicts Normal, Unbalance, FaultySensor |


---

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



---

# Imbalance strategies (Step 5B): S1, tuned, tabular, M=50, seeds 42 and 6546

Tuned HPs were chosen with imbalance 'none'; the other strategies reuse them (not re-tuned). +/- is the standard deviation over 2 seeds (P3) or folds x seeds (P2), not a CI. 'better'/'worse' vs 'none' only when Holm p < 0.05 on the 11 P3 pump blocks. ER: class counts for weights/margins include the replay memory (it trains on stage + memory). GDumb: loss re-weighting is not applicable (it trains only on its class-balanced memory, after the last single-class stage, so weights are all 1); balanced_ce/effective_number equal 'none' by design. The balanced sampler acts on stage data only, so for ER/GDumb it only changes stage 0.

## er

Friedman over 11 pump blocks x 7 strategies: chi2 = 17.53, p = 7.51e-03.

| # | Strategy | P3 pooled Macro-F1 | Misalign. recall | Rubbing recall | P2 Macro-F1 | vs none | Never predicts | seeds | P2 runs |
|--:|:--|--:|--:|--:|--:|:--|:--|--:|--:|
| 1 | balanced_both | 0.586 +/- 0.025 | 0.764 +/- 0.050 | 0.355 +/- 0.034 | 0.596 +/- 0.088 | not distinguishable | - | 2 | 8 |
| 2 | balanced_ce | 0.499 +/- 0.033 | 0.643 +/- 0.071 | 0.484 +/- 0.009 | 0.534 +/- 0.121 | not distinguishable | - | 2 | 8 |
| 3 | effective_number | 0.494 +/- 0.018 | 0.679 +/- 0.007 | 0.393 +/- 0.003 | 0.532 +/- 0.108 | not distinguishable | - | 2 | 8 |
| 4 | balanced_sampler | 0.487 +/- 0.008 | 0.414 +/- 0.057 | 0.200 +/- 0.097 | 0.557 +/- 0.085 | not distinguishable | - | 2 | 8 |
| 5 | focal | 0.460 +/- 0.050 | 0.736 +/- 0.121 | 0.162 +/- 0.121 | 0.439 +/- 0.106 | not distinguishable | - | 2 | 8 |
| 6 | none | 0.446 +/- 0.036 | 0.429 +/- 0.171 | 0.216 +/- 0.098 | 0.445 +/- 0.124 | reference | - | 2 | 8 |
| 7 | ldam | 0.438 +/- 0.045 | 0.964 +/- 0.007 | 0.033 +/- 0.033 | 0.419 +/- 0.128 | not distinguishable | - | 2 | 8 |

## gdumb

Friedman over 11 pump blocks x 7 strategies: chi2 = 20.40, p = 2.35e-03.

| # | Strategy | P3 pooled Macro-F1 | Misalign. recall | Rubbing recall | P2 Macro-F1 | vs none | Never predicts | seeds | P2 runs |
|--:|:--|--:|--:|--:|--:|:--|:--|--:|--:|
| 1 | focal | 0.590 +/- 0.025 | 0.814 +/- 0.000 | 0.593 +/- 0.066 | 0.512 +/- 0.113 | better | - | 2 | 8 |
| 2 | balanced_both | 0.575 +/- 0.003 | 0.800 +/- 0.057 | 0.669 +/- 0.117 | 0.568 +/- 0.065 | not distinguishable | - | 2 | 8 |
| 3 | balanced_sampler | 0.575 +/- 0.003 | 0.800 +/- 0.057 | 0.669 +/- 0.117 | 0.568 +/- 0.065 | not distinguishable | - | 2 | 8 |
| 4 | ldam | 0.569 +/- 0.026 | 0.757 +/- 0.014 | 0.471 +/- 0.053 | 0.543 +/- 0.117 | not distinguishable | - | 2 | 8 |
| 5 | balanced_ce | 0.562 +/- 0.021 | 0.779 +/- 0.021 | 0.519 +/- 0.074 | 0.532 +/- 0.109 | identical | - | 2 | 8 |
| 6 | effective_number | 0.562 +/- 0.021 | 0.779 +/- 0.021 | 0.519 +/- 0.074 | 0.532 +/- 0.109 | identical | - | 2 | 8 |
| 7 | none | 0.562 +/- 0.021 | 0.779 +/- 0.021 | 0.519 +/- 0.074 | 0.532 +/- 0.109 | reference | - | 2 | 8 |

## cumulative

Friedman over 11 pump blocks x 7 strategies: chi2 = 23.92, p = 5.40e-04.

| # | Strategy | P3 pooled Macro-F1 | Misalign. recall | Rubbing recall | P2 Macro-F1 | vs none | Never predicts | seeds | P2 runs |
|--:|:--|--:|--:|--:|--:|:--|:--|--:|--:|
| 1 | effective_number | 0.689 +/- 0.006 | 0.614 +/- 0.029 | 0.545 +/- 0.017 | 0.704 +/- 0.070 | not distinguishable | - | 2 | 8 |
| 2 | ldam | 0.666 +/- 0.048 | 0.386 +/- 0.214 | 0.421 +/- 0.052 | 0.685 +/- 0.043 | not distinguishable | - | 2 | 8 |
| 3 | none | 0.661 +/- 0.027 | 0.329 +/- 0.100 | 0.407 +/- 0.038 | 0.682 +/- 0.062 | reference | - | 2 | 8 |
| 4 | balanced_ce | 0.647 +/- 0.011 | 0.650 +/- 0.036 | 0.641 +/- 0.014 | 0.692 +/- 0.100 | not distinguishable | - | 2 | 8 |
| 5 | focal | 0.644 +/- 0.030 | 0.271 +/- 0.086 | 0.360 +/- 0.050 | 0.681 +/- 0.058 | not distinguishable | - | 2 | 8 |
| 6 | balanced_sampler | 0.641 +/- 0.003 | 0.571 +/- 0.000 | 0.609 +/- 0.040 | 0.708 +/- 0.104 | not distinguishable | - | 2 | 8 |
| 7 | balanced_both | 0.560 +/- 0.007 | 0.693 +/- 0.036 | 0.734 +/- 0.017 | 0.643 +/- 0.106 | worse | - | 2 | 8 |



---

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



---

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

