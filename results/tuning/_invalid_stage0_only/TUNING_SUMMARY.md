# Step 3: HP Tuning Summary

> [!IMPORTANT]
> Validation is from TRAINING pumps only. Test pumps were never used for tuning.
> Protocol: P2 Fold 0 | Trials: 20 per method | Random search

| Method | Best Val Macro-F1 | Trials | Best LR | Best Epochs | Method HPs |
|:--|--:|--:|--:|--:|:--|
| ewc | 0.5974 | 20 | 7.90e-03 | 23 | ewc_lambda=0.2115 |
| online_ewc | 0.5959 | 20 | 2.91e-03 | 30 | ewc_lambda=7.459, gamma=0.9659 |
| si | 0.5959 | 20 | 2.91e-03 | 30 | c_param=0.03149, xi=0.7114 |

## Notes
- Methods that score near 0 after tuning are genuinely limited on ESPset (not untuned).
- Use `--tuned` flag in grid_runner to hash tuned runs separately from default runs.