# T6: HP Tuning Impact — Default vs Tuned Configurations

> Val F1 from P2 Fold 0, training pumps only. Test pumps never used in tuning.
> Tuned runs require re-running grid with tuned=True configs (Step 3 follow-up).

| Method | Default Macro-F1 | Tuned Macro-F1 | Δ | Val F1 (best trial) |
|:--|--:|--:|--:|--:|
| JOINT | 0.6686 | — | — | — |
| CUMULATIVE | 0.6905 | — | — | — |
| FINETUNE | 0.0039 | — | — | — |
| ER | 0.3919 | — | — | — |
| BALANCED_ER | 0.4370 | — | — | — |
| DER_PLUS | 0.2651 | — | — | — |
| GDUMB | 0.5049 | — | — | — |
| AGEM | 0.0315 | — | — | — |
| ICARL | 0.5142 | — | — | — |
| EWC | 0.0029 | — | — | 0.5974 |
| ONLINE_EWC | 0.0051 | — | — | — |
| SI | 0.0097 | — | — | — |
| MAS | 0.1117 | — | — | — |
| LWF | 0.1247 | — | — | — |
| LUCIR | 0.4232 | — | — | — |
| ASBR_CL | 0.2935 | — | — | — |
| DGGN_FSCFD | 0.4240 | — | — | — |
| RISCA_REPLAY | 0.2298 | — | — | — |
| SCIL | 0.2272 | — | — | — |
| UCILN | 0.1655 | — | — | — |
| CIR_BUFFER | 0.0070 | — | — | — |