# Library ER cross-check

S1, P3 LOPO, tabular, M=50, tuned ER settings lr=0.00172, epochs=21 (ours: epochs=21). Pre-registered rule: PASS if |delta pooled Macro-F1| <= 0.05.

| Implementation | Seeds | Pumps/seed | Pooled Macro-F1 | Misalign. recall | Rubbing recall |
|:--|--:|--:|--:|--:|--:|
| ours (src ER) | 5 | 11 | 0.464 +/- 0.031 | 0.280 | 0.316 |
| Avalanche 0.6.0 ER | 5 | 11 | 0.464 +/- 0.031 | 0.131 | 0.323 |

- Delta pooled Macro-F1 (Avalanche - ours): **-0.001** (tolerance +/- 0.05)
- Paired Wilcoxon over pump blocks: p = 0.0537 (11/11 blocks differ)
- Avalanche buffer at the end, mean samples per class [Normal, Unbalance, Faulty sensor, Rubbing, Misalignment]: [38.9, 5.4, 2.5, 2.4, 0.9]
- **Verdict: PASS**

+/- is the standard deviation over seeds. Known design difference: Avalanche updates its buffer at the end of each experience, ours online within each stage.
