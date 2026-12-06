# Step 3: HP Tuning Summary

> [!IMPORTANT]
> Validation is from TRAINING pumps only. Test pumps were never used for tuning.
> Protocol: P2 Fold 0 | Trials: 20 per method | Random search

| Method | Best Val Macro-F1 | Trials | Best LR | Best Epochs | Method HPs |
|:--|--:|--:|--:|--:|:--|
| cumulative | 0.8836 | 20 | 5.25e-03 | 16 | — |
| joint | 0.8647 | 20 | 5.25e-03 | 16 | — |
| memo | 0.8247 | 20 | 7.08e-04 | 19 | aux_weight=1.535 |
| dyn_expand | 0.8198 | 20 | 4.62e-03 | 15 | aux_weight=1.943 |
| dggn_fscfd | 0.7047 | 20 | 3.80e-03 | 14 | alpha_coarse=0.279, beta_fine=0.7402 |
| lucir | 0.6992 | 20 | 1.66e-03 | 17 | lamb_lf=5.579, margin=0.7149 |
| gdumb | 0.6790 | 20 | 4.14e-03 | 18 | — |
| balanced_er | 0.6788 | 20 | 1.07e-03 | 12 | — |
| er | 0.6700 | 20 | 1.72e-03 | 21 | — |
| expert_gate | 0.6453 | 20 | 4.14e-03 | 18 | — |
| icarl | 0.6429 | 20 | 1.06e-04 | 23 | — |
| foster | 0.5964 | 20 | 2.91e-03 | 30 | aux_weight=0.8116, kd_weight=1.906 |
| der_plus | 0.4901 | 20 | 2.61e-04 | 13 | alpha=1.535, beta=0.9078 |
| risca_replay | 0.4788 | 20 | 4.62e-03 | 15 | beta_mmd=8.123 |
| agem | 0.4656 | 20 | 2.05e-04 | 28 | — |
| asbr_cl | 0.4635 | 20 | 2.05e-04 | 28 | — |
| lwf | 0.4444 | 20 | 3.86e-04 | 20 | lamb=2.405, temp=2.58 |
| finetune | 0.4209 | 20 | 1.08e-04 | 11 | — |
| scil | 0.3991 | 20 | 1.16e-04 | 27 | entropy_thresh=1.635 |
| online_ewc | 0.3746 | 20 | 1.10e-04 | 11 | ewc_lambda=101.3, gamma=0.847 |
| si | 0.3697 | 20 | 1.10e-04 | 11 | c_param=0.2538, xi=0.1331 |
| der | 0.3430 | 20 | 8.86e-03 | 24 | alpha=0.1887 |
| uciln | 0.2925 | 20 | 1.16e-04 | 27 | lamb_contrast=0.3406 |
| cir_buffer | 0.1715 | 20 | 1.08e-04 | 11 | — |
| mas | 0.1461 | 20 | 7.97e-03 | 20 | mas_lambda=0.1767 |
| ewc | 0.0855 | 20 | 7.57e-03 | 13 | ewc_lambda=751 |

## Notes
- Methods that score near 0 after tuning are genuinely limited on ESPset (not untuned).
- Use `--tuned` flag in grid_runner to hash tuned runs separately from default runs.