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
