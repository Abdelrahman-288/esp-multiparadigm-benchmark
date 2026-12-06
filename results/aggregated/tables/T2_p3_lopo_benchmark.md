# T2: P3 LOPO Pooled Benchmark — S1, Tabular, No Imbalance, M=50

> Pooled across all 11 LOPO folds × 5 seeds (n_runs = 55 per method max).
> † Misalignment recall uses only 2 blocks (Pump 4=52 samples, Pump 9=18 samples); LOW POWER.

| Method | Fidelity | n_runs | Pooled Macro-F1 mean±std | BWT | Forgetting | Misal Rec (n≤2) | Rub Rec |
|:--|:--|--:|--:|--:|--:|--:|--:|
| JOINT | FAITHFUL | 55 | 0.7504±0.2013 | 0.0000 | 0.0000 | 0.4917† | 0.4529 |
| CUMULATIVE | FAITHFUL | 55 | 0.7479±0.1997 | -0.0072 | 0.0292 | 0.4400† | 0.4457 |
| FINETUNE | FAITHFUL | 55 | 0.0026±0.0072 | -0.8159 | 0.8159 | 0.0019† | 0.2816 |
| ER | FAITHFUL | 55 | 0.5009±0.1798 | -0.3506 | 0.3655 | 0.3015† | 0.3370 |
| BALANCED_ER | FAITHFUL | 55 | 0.4430±0.2250 | -0.2794 | 0.2991 | 0.1167† | 0.8324 |
| DER_PLUS | FAITHFUL | 55 | 0.4028±0.2025 | -0.3192 | 0.3202 | 0.4036† | 0.0037 |
| GDUMB | FAITHFUL | 55 | 0.6188±0.1709 | -0.0474 | 0.0720 | 0.8481† | 0.6211 |
| AGEM | FAITHFUL | 55 | 0.0131±0.0339 | -0.8196 | 0.8196 | 0.3442† | 0.2126 |
| ICARL | FAITHFUL | 55 | 0.6251±0.1956 | -0.0883 | 0.1185 | 0.7429† | 0.5905 |
| EWC | FAITHFUL | 55 | 0.0030±0.0078 | -0.8195 | 0.8195 | 0.0192† | 0.2653 |
| ONLINE_EWC | FAITHFUL | 55 | 0.0030±0.0079 | -0.8195 | 0.8195 | 0.0212† | 0.2653 |
| SI | FAITHFUL | 55 | 0.0067±0.0222 | -0.8395 | 0.8395 | 0.2669† | 0.1805 |
| MAS | FAITHFUL | 55 | 0.1051±0.1011 | -0.5131 | 0.5212 | 0.0000† | 0.0457 |
| LWF | FAITHFUL | 55 | 0.0987±0.1274 | -0.5184 | 0.5350 | 0.0135† | 0.0418 |
| LUCIR | FAITHFUL | 55 | 0.5658±0.2414 | -0.2443 | 0.2477 | 0.8538† | 0.5904 |
| ASBR_CL | ADAPTED | 55 | 0.2879±0.2007 | -0.5818 | 0.5861 | 0.4660† | 0.1386 |
| DGGN_FSCFD | ADAPTED | 55 | 0.4142±0.1676 | -0.3616 | 0.3703 | 0.1703† | 0.6079 |
| RISCA_REPLAY | ADAPTED | 55 | 0.1873±0.1660 | -0.6838 | 0.6850 | 0.8066† | 0.0703 |
| SCIL | ADAPTED | 55 | 0.1951±0.1631 | -0.6833 | 0.6842 | 0.8731† | 0.0351 |
| UCILN | ADAPTED | 55 | 0.1160±0.1194 | -0.7453 | 0.7491 | 0.8769† | 0.0332 |
| CIR_BUFFER | ADAPTED | 55 | 0.0056±0.0192 | -0.8297 | 0.8297 | 0.0765† | 0.2867 |