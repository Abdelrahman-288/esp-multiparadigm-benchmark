# Library ER cross-check (SMOKE)

S1, P3 LOPO, tabular, M=50, tuned ER settings lr=0.00172, epochs=2 (ours: epochs=21). Pre-registered rule: PASS if |delta pooled Macro-F1| <= 0.05.

| Implementation | Seeds | Pumps/seed | Pooled Macro-F1 | Misalign. recall | Rubbing recall |
|:--|--:|--:|--:|--:|--:|
| ours (src ER) | 1 | 1 | 0.860 +/- 0.000 | n/a | n/a |
| Avalanche 0.6.0 ER | 1 | 1 | 0.746 +/- 0.000 | n/a | n/a |

- Delta pooled Macro-F1 (Avalanche - ours): **-0.114** (tolerance +/- 0.05)
- Paired Wilcoxon over pump blocks: n/a (1/1 blocks differ; LOW POWER)
- Avalanche buffer at the end, mean samples per class [Normal, Unbalance, Faulty sensor, Rubbing, Misalignment]: [38.0, 4.0, 3.0, 4.0, 1.0]
- **Verdict: SMOKE ONLY (2 epochs vs tuned run): no verdict**

+/- is the standard deviation over seeds. Known design difference: Avalanche updates its buffer at the end of each experience, ours online within each stage.
