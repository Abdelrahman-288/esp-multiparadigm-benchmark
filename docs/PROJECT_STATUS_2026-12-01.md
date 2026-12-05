# ESPset Continual-Learning Benchmark: Project Status

*Status as of 2026-12-01. Branch `second-pass-benchmark` (latest commit `99a75fe`).*

## 1. What the project is

A benchmark of **continual-learning (CL) methods for fault diagnosis of electrical submersible pumps (ESPs)**, using only the public **ESPset** dataset (Pellegrini et al., 2024).

A fault classifier in the field learns new fault types over time. When it is trained on a new fault, it tends to forget the old ones ("catastrophic forgetting"). The benchmark measures how well 22 methods learn new faults without forgetting old ones, under the conditions that make ESPset hard:

| Property | Value |
|:--|:--|
| Samples | 6,032 vibration measurements |
| Physical pumps | 11 (`esp_id` 0-10) |
| Classes | Normal 4,801 · Unbalance 576 · Faulty sensor 295 · Rubbing 290 · Misalignment 70 |
| Imbalance | Normal : Misalignment ≈ 68 : 1 |
| Input used so far | 7 tabular vibration features (3-layer MLP) |

### Main scenario (S1, class-incremental)

| Stage | Classes learned |
|:--|:--|
| 0 | Normal, Unbalance, Faulty sensor |
| 1 | Rubbing |
| 2 | Misalignment |

Replay memory is M = 50 samples.

### Train/test splits (protocols)

| Protocol | What it tests |
|:--|:--|
| P1 | Random 5-fold. Leaks rows of the same pump into train and test; reference only |
| P2 | Grouped k-fold by pump: no pump is in both train and test |
| **P3** | **Leave-one-pump-out (11 folds): the main protocol** |
| P4 | Leave-3-pumps-out, 5 repeats |
| P5 | Low data: 25 % of the training data |
| P7 | Few-shot adaptation: a few labelled samples from the new pump |

### Metrics

| Metric | Role | Definition |
|:--|:--|:--|
| Macro-F1 at the final stage | Primary, pre-registered | F1 averaged over classes, so Misalignment counts as much as Normal |
| Misalignment recall, Rubbing recall | Secondary | Share of these rare faults the model catches |
| Forgetting, backward transfer (BWT) | CL dynamics | How much performance on earlier stages drops |
| Training time, peak memory | Cost | |

For P3, the predictions for the 11 held-out pumps are pooled into one test set per seed. Significance is tested with a Friedman test, then paired Wilcoxon tests over the 11 pumps, Holm-corrected.

### Methods (22)

| Group | Methods |
|:--|:--|
| Upper bounds | joint (all data at once), cumulative (retrain on all data so far) |
| Lower bound | finetune (no protection against forgetting) |
| Replay | er, balanced_er, der, der_plus, agem, gdumb, icarl |
| Regularization | ewc, online_ewc, si, mas, lwf, lucir |
| Published fault-diagnosis papers (labelled ADAPTED) | asbr_cl, scil, dggn_fscfd, uciln, risca_replay, cir_buffer |

## 2. What has been done

| Step | Work | Status |
|:--|:--|:--|
| 1 | Multi-seed baselines on P1/P2/P3, default settings (lr 0.003, 15 epochs) | Done |
| 2 | Balanced bounds (600 runs, 0 failed) | Done |
| 3 | Hyperparameter tuning: 20 trials per method, validation on training pumps only. Tuned grid: 1,650 runs (1,434 completed, 216 skipped, 0 failed) | Done |
| — | Sanity checks: joint > finetune, finetune forgets, our ER matches a library ER | All 3 pass |
| 5 | Robustness: S2 class order, S3 domain shift, P4, P5 (2,420 runs prepared) | Smoke tests passed; full runs not yet reported |
| 5 (P7) | Few-shot pump adaptation implemented and tested; 605-run grid launched 2026-11-30 | Running; results not yet seen |
| 5B | Imbalance-strategy screening | Grid prepared, not run |
| 6 | Final aggregation, figures and paper update | Not started |

### Bugs found and fixed along the way

| Bug | Effect | Fix |
|:--|:--|:--|
| Tuning skipped single-class stages | Only Stage 0 was trained during tuning, so tuned settings were chosen on the wrong task | Fixed; all 22 methods re-tuned and the invalid results archived |
| Statistics mixed tuned and default runs; a wrong argument made the tests skip silently | Significance results were wrong or missing | Fixed; results are now filtered by tuned/default, M = 50 and smoke runs |
| 44 old runs without an imbalance setting, 18 of them duplicates | Would have double-counted runs | Excluded in aggregation |
| BatchNorm crashed on a final training batch of 1 sample | joint failed on P5 | That batch is now dropped |
| P7 never trained on the target-pump samples | A P7 run was really P3 on a smaller test set | Fixed: score before adaptation, adapt, score again |
| P7 samples reveal which faults the target pump has | Inflated gains after adaptation; ER beat the joint upper bound in a smoke test | Fixed: adaptation also uses 5 training-pump samples of every class (an "anchor") |

## 3. Results reached (Step 3, tuned settings, S1, P3)

Overall ranking test: Friedman χ² = 176.7, p = 1.3 × 10⁻²⁶, so methods clearly differ. ± is the standard deviation over 5 seeds.

| # | Method | Type | P3 pooled Macro-F1 | Misalign. recall | Rubbing recall | Forgetting | vs ER |
|--:|:--|:--|--:|--:|--:|--:|:--|
| 1 | joint | upper bound | 0.671 ± 0.026 | 0.237 | 0.463 | 0.000 | better |
| 2 | cumulative | upper bound | 0.667 ± 0.018 | 0.297 | 0.396 | 0.042 | better |
| 3 | icarl | replay | 0.567 ± 0.024 | 0.671 | 0.483 | 0.099 | not distinguishable |
| 4 | gdumb | replay | 0.548 ± 0.025 | 0.763 | 0.541 | 0.065 | not distinguishable |
| 5 | lucir | regularization | 0.471 ± 0.045 | 0.711 | 0.505 | 0.268 | not distinguishable |
| 6 | er | replay | 0.464 ± 0.031 | 0.280 | 0.316 | 0.289 | reference |
| 7 | balanced_er | replay | 0.434 ± 0.032 | 0.000 | 0.709 | 0.191 | not distinguishable |
| 8 | der_plus | replay | 0.395 ± 0.045 | 0.000 | 0.196 | 0.167 | not distinguishable |
| 9 | asbr_cl | paper | 0.378 ± 0.008 | 0.000 | 0.257 | 0.184 | not distinguishable |
| 10 | scil | paper | 0.374 ± 0.049 | 0.000 | 0.034 | 0.144 | not distinguishable |
| 11 | dggn_fscfd | paper | 0.351 ± 0.027 | 0.291 | 0.383 | 0.443 | not distinguishable |
| 12 | uciln | paper | 0.301 ± 0.023 | 0.000 | 0.001 | 0.192 | not distinguishable |
| 13 | agem | replay | 0.282 ± 0.029 | 0.000 | 0.347 | 0.280 | worse |
| 14 | lwf | regularization | 0.257 ± 0.011 | 0.000 | 0.000 | 0.282 | worse |
| 15 | si | regularization | 0.254 ± 0.037 | 0.000 | 0.000 | 0.242 | worse |
| 16 | finetune | lower bound | 0.253 ± 0.032 | 0.000 | 0.000 | 0.242 | worse |
| 17 | online_ewc | regularization | 0.253 ± 0.038 | 0.000 | 0.000 | 0.248 | worse |
| 18 | der | replay | 0.250 ± 0.028 | 0.223 | 0.006 | 0.425 | worse |
| 19 | risca_replay | paper | 0.235 ± 0.031 | 0.214 | 0.056 | 0.651 | worse |
| 20 | cir_buffer | paper | 0.174 ± 0.043 | 0.000 | 0.002 | 0.408 | worse |
| 21 | mas | regularization | 0.091 ± 0.038 | 0.406 | 0.052 | 0.788 | worse |
| 22 | ewc | regularization | 0.007 ± 0.001 | 0.034 | 0.088 | 0.824 | worse |

### Key findings

1. **Replay methods that keep exemplars of every class lead.** iCaRL (0.567) and GDumb (0.548) are the best CL methods and catch most Misalignment cases (recall 0.67-0.76). Even so, they stay about 0.10 below the joint upper bound.
2. **No CL method beats ER with statistical support.** iCaRL, GDumb and LUCIR score higher on average, but the difference from ER is not significant over 11 pumps.
3. **Regularization-only methods fail on this task.** EWC, MAS, SI, online EWC and LwF end at or below plain finetuning. One stage containing a single class (70 Misalignment samples) is not something a penalty term can protect.
4. **The published fault-diagnosis methods do not beat standard replay.** All six land in the middle or bottom of the table.
5. **Tuning has a known flaw (kept as pre-registered, flagged in the report).** The tuning score rewards keeping the 3 Stage-0 classes and hardly learning the later single-class stages. With tuned settings, 7 methods never predict Misalignment (asbr_cl, scil, uciln, agem, si, finetune, online_ewc), and ewc never predicts the Stage-0 classes. Default-setting results are reported alongside as a reference.

### Effect of tuning (default vs tuned, P3, Holm-corrected Wilcoxon)

| Outcome | Methods |
|:--|:--|
| Tuned better (p = 0.02) | scil, uciln, agem, lwf, si, finetune, online_ewc |
| Not distinguishable | the other 14 methods |
| Not comparable | der (no default runs) |

The biggest gains come from very low tuned learning rates. These are the same methods that stop predicting Misalignment, so the gains reflect the tuning flaw above more than better continual learning.

### Sanity checks

| Check | Result |
|:--|:--|
| Joint > finetune | 0.671 vs 0.253: passes |
| Finetune forgets on S1 | Forgetting 0.24: passes |
| Our ER vs Avalanche 0.6.0 ER | Pooled P3 Macro-F1 0.464 vs 0.464 (difference 0.001; pre-registered tolerance 0.05): passes. Misalignment recall differs (0.280 vs 0.131), which is within run-to-run variance for 70 samples |

### P7 few-shot adaptation (smoke test only, not results)

The smoke test used fold 0 (a pump with only Normal and Unbalance), 1 seed and 2 epochs. With the anchor in place, all 11 methods ran. Joint is top (0.969) and ER no longer beats it (0.947). The full 605-run grid was launched on 2026-11-30, and its results have not yet been reviewed.

## 4. What is still missing

| Missing piece | What's needed |
|:--|:--|
| Step 5 results (S2, S3, P4, P5, P7) | Finish the runs and review them |
| Step 5B | Imbalance-strategy screening |
| Step 6 | Final aggregation: exclude smoke runs and the 11 no-anchor P7 smoke runs, then produce figures and tables |
| Buffer-size sweep (M = 20-500) | Re-run with tuned settings (first-pass results only) |
| FFT-spectrum and harmonic-patch inputs | Re-run with tuned settings (first-pass results only) |
| P6 (time-ordered split) and S5 (streaming) | No second-pass results; run or declare out of scope |
| Inference latency | Recorded but not yet in the results table |
| Paper (`paper/`) | Still has first-pass numbers |
| Pull request into `main` | Not opened; the GitHub CLI isn't installed |
