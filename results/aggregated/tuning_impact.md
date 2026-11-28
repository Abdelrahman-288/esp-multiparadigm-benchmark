# Step 3: Default vs Tuned Hyperparameters (test set)

S1, tabular, imbalance none, M=50. Default = Step 1 runs (lr 0.003, 15 epochs); tuned = best config from `results/tuning/<method>.json` (20-trial search on P2 fold-0 training-pump validation).

Paired two-sided Wilcoxon over the 11 P3 pump blocks (per-block mean over 5 seeds), Holm-corrected across methods.

Blocks where tuned and default give the same score are dropped by Wilcoxon; 'Blocks differ' counts the rest. Fewer than 6 -> LOW POWER, no p-value.

| Method | P2 default | P2 tuned | P3 pooled default | P3 pooled tuned | Δ P3 block | Blocks differ | Holm p | Conclusion |
|:--|--:|--:|--:|--:|--:|--:|--:|:--|
| joint | 0.6762 ± 0.0855 | 0.6596 ± 0.0778 | 0.6751 ± 0.0266 | 0.6714 ± 0.0262 | -0.0062 | 11/11 | 1.0000 | not distinguishable |
| cumulative | 0.6952 ± 0.0911 | 0.6867 ± 0.0839 | 0.6690 ± 0.0118 | 0.6669 ± 0.0182 | +0.0006 | 11/11 | 1.0000 | not distinguishable |
| icarl | 0.5394 ± 0.1178 | 0.5760 ± 0.1001 | 0.5217 ± 0.0290 | 0.5673 ± 0.0240 | +0.0150 | 11/11 | 1.0000 | not distinguishable |
| gdumb | 0.5185 ± 0.1133 | 0.5515 ± 0.1117 | 0.5409 ± 0.0276 | 0.5477 ± 0.0254 | +0.0040 | 11/11 | 1.0000 | not distinguishable |
| lucir | 0.4232 ± 0.1534 | 0.4836 ± 0.1639 | 0.4817 ± 0.0344 | 0.4710 ± 0.0445 | +0.0117 | 11/11 | 1.0000 | not distinguishable |
| er | 0.4099 ± 0.1097 | 0.4384 ± 0.1370 | 0.4287 ± 0.0146 | 0.4642 ± 0.0307 | +0.0607 | 11/11 | 0.6064 | not distinguishable |
| balanced_er | 0.4523 ± 0.1331 | 0.4648 ± 0.1583 | 0.3879 ± 0.0454 | 0.4339 ± 0.0319 | +0.1340 | 11/11 | 0.0635 | not distinguishable |
| der_plus | 0.2651 ± 0.0684 | 0.3732 ± 0.0985 | 0.3388 ± 0.0171 | 0.3948 ± 0.0448 | +0.0661 | 11/11 | 0.1367 | not distinguishable |
| asbr_cl | 0.2935 ± 0.1559 | 0.4396 ± 0.0892 | 0.2582 ± 0.0180 | 0.3785 ± 0.0080 | +0.2220 | 11/11 | 0.0635 | not distinguishable |
| scil | 0.2272 ± 0.1170 | 0.3752 ± 0.0694 | 0.1909 ± 0.0344 | 0.3739 ± 0.0491 | +0.2810 | 11/11 | 0.0195 | tuned better |
| dggn_fscfd | 0.4358 ± 0.0968 | 0.3400 ± 0.1044 | 0.3830 ± 0.0314 | 0.3509 ± 0.0272 | -0.0400 | 11/11 | 1.0000 | not distinguishable |
| uciln | 0.1655 ± 0.1006 | 0.3127 ± 0.0651 | 0.1430 ± 0.0315 | 0.3009 ± 0.0233 | +0.2968 | 11/11 | 0.0195 | tuned better |
| agem | 0.0315 ± 0.0464 | 0.3363 ± 0.0934 | 0.0186 ± 0.0121 | 0.2819 ± 0.0288 | +0.3582 | 11/11 | 0.0195 | tuned better |
| lwf | 0.1247 ± 0.0875 | 0.2776 ± 0.0764 | 0.1002 ± 0.0322 | 0.2566 ± 0.0113 | +0.2360 | 11/11 | 0.0195 | tuned better |
| si | 0.0097 ± 0.0209 | 0.3027 ± 0.1143 | 0.0128 ± 0.0102 | 0.2537 ± 0.0367 | +0.3343 | 11/11 | 0.0195 | tuned better |
| finetune | 0.0032 ± 0.0044 | 0.3030 ± 0.1139 | 0.0078 ± 0.0001 | 0.2533 ± 0.0324 | +0.3382 | 11/11 | 0.0195 | tuned better |
| online_ewc | 0.0051 ± 0.0106 | 0.2996 ± 0.1104 | 0.0082 ± 0.0007 | 0.2526 ± 0.0376 | +0.3326 | 11/11 | 0.0195 | tuned better |
| der | n/a | 0.2421 ± 0.0861 | n/a | 0.2497 ± 0.0277 | n/a | 0/11 | n/a | incomplete |
| risca_replay | 0.2298 ± 0.1358 | 0.2371 ± 0.1464 | 0.2176 ± 0.0540 | 0.2348 ± 0.0310 | +0.0062 | 10/11 | 1.0000 | not distinguishable |
| cir_buffer | 0.0070 ± 0.0144 | 0.2169 ± 0.1539 | 0.0082 ± 0.0005 | 0.1738 ± 0.0434 | +0.1775 | 10/11 | 0.0635 | not distinguishable |
| mas | 0.1117 ± 0.0897 | 0.0867 ± 0.0817 | 0.1089 ± 0.0203 | 0.0910 ± 0.0380 | -0.0126 | 11/11 | 1.0000 | not distinguishable |
| ewc | 0.0029 ± 0.0032 | 0.0040 ± 0.0059 | 0.0082 ± 0.0007 | 0.0073 ± 0.0013 | +0.0004 | 2/11 | n/a | not distinguishable (LOW POWER: 2/11 blocks differ) |

± is the standard deviation (P2: over folds x seeds; P3 pooled: over seeds), not a confidence interval.
