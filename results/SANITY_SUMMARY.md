# Continual Learning Sanity Checks Summary (Full Mode)

| Method | Fidelity | Macro-F1 | BWT | Forgetting | Misalignment Recall | Rubbing Recall | Total Time (s) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| JOINT | FAITHFUL | 0.5166 | 0.0000 | 0.0000 | 0.0385 | 0.2857 | 20.08s |
| CUMULATIVE | FAITHFUL | 0.5975 | -0.0134 | 0.0220 | 0.3077 | 0.2857 | 19.02s |
| FINETUNE | FAITHFUL | 0.0188 | -0.3918 | 0.3918 | 1.0000 | 0.0000 | 6.71s |
| ER | FAITHFUL | 0.3665 | -0.1717 | 0.1717 | 0.7885 | 0.1429 | 15.59s |

## Sanity Criteria Verification
1. **Joint > Fine-Tuning:** PASSED
2. **Fine-Tuning Catastrophic Forgetting on S1:** PASSED
3. **ER (M=50) Retention Advantage:** PASSED