# ESPset continual-learning benchmark: second-pass report

Date: 2026-12-05. Branch `second-pass-benchmark`. Every number below is copied from the tables that
`python scripts/final_report.py` builds from `results/runs/` (full tables: `results/aggregated/FINAL_RESULTS.md`).

## 1. Setting in one paragraph

ESPset vibration data (6,032 test samples over 11 pumps; class ratio up to 68:1; 70 Misalignment samples in all).
Main scenario S1 is class-incremental: stage 0 = Normal / Unbalance / FaultySensor, stage 1 = Rubbing,
stage 2 = Misalignment (stages 1 and 2 hold one class each). The primary protocol is P3, leave-one-pump-out
(11 folds); its predictions are pooled over the 11 held-out pumps per seed and the Macro-F1 is averaged over 5 seeds.
Test pumps are never used for tuning, early stopping, scaling or model selection. Statistics: Friedman across methods,
then paired Wilcoxon on the 11 pump blocks, Holm-corrected; "better"/"worse" only when Holm p < 0.05, otherwise
"not distinguishable"; fewer than 6 blocks = LOW POWER (P1, P2, P4, P5, S2 get no tests).

## 2. Main result: S1, P3 pooled, tuned (26 methods)

Friedman over 11 pump blocks x 26 methods: chi2 = 214.82, p = 4.18e-32.

| Method | Fidelity | P3 pooled Macro-F1 | Misalign. recall | Rubbing recall | Forgetting | vs ER |
|:--|:--|--:|--:|--:|--:|:--|
| joint (upper bound) | FAITHFUL | 0.671 +/- 0.026 | 0.237 | 0.463 | 0.000 | better |
| cumulative | FAITHFUL | 0.667 +/- 0.018 | 0.297 | 0.396 | 0.042 | better |
| icarl | FAITHFUL | 0.567 +/- 0.024 | 0.671 | 0.483 | 0.099 | not distinguishable |
| dyn_expand | ADAPTED | 0.560 +/- 0.024 | 0.260 | 0.700 | 0.098 | better |
| gdumb | FAITHFUL | 0.548 +/- 0.025 | 0.763 | 0.541 | 0.065 | not distinguishable |
| memo | ADAPTED | 0.540 +/- 0.030 | 0.000 | 0.312 | 0.038 | better |
| expert_gate | ADAPTED | 0.488 +/- 0.049 | 0.357 | 0.422 | 0.102 | not distinguishable |
| lucir | FAITHFUL | 0.471 +/- 0.045 | 0.711 | 0.505 | 0.268 | not distinguishable |
| er (reference) | FAITHFUL | 0.464 +/- 0.031 | 0.280 | 0.316 | 0.289 | reference |
| balanced_er | FAITHFUL | 0.434 +/- 0.032 | 0.000 | 0.709 | 0.191 | not distinguishable |
| foster | ADAPTED | 0.408 +/- 0.029 | 0.949 | 0.291 | 0.391 | not distinguishable |
| der_plus | FAITHFUL | 0.395 +/- 0.045 | 0.000 | 0.196 | 0.167 | not distinguishable |
| finetune (lower bound) | FAITHFUL | 0.253 +/- 0.032 | 0.000 | 0.000 | 0.242 | worse |
| ewc | FAITHFUL | 0.007 +/- 0.001 | 0.034 | 0.088 | 0.824 | worse |

(14 of 26 rows shown; the rest, with P2, BWT, time, peak memory and latency, are in `results_so_far.md`.)
Inference latency is 0.04 to 0.30 ms per sample for every method (expert_gate is the slowest at 0.30).

Reading: only the two upper bounds and two architecture methods (dyn_expand, memo) beat ER. iCaRL and GDumb rank
next to them but are not distinguishable from ER. Nine methods are worse than ER (agem, lwf, si, finetune,
online_ewc, der, cir_buffer, mas, ewc). None of the paper-derived methods beats ER, but this says little about
the papers: the PDF audit (`docs/papers/pdf_audit_2026-12-06.md`) found that dggn_fscfd, risca_replay, scil and
uciln (the last from its abstract) share only replay with their papers (relabelled INSPIRED-BY). asbr_cl and
cir_buffer stay ADAPTED, each with a documented gap (asbr_cl: an invented loss weight in place of a fixed 0.5 replay
ratio; cir_buffer: a different storage rule from the paper's ER-FA).

## 3. Known limitation: tuning cannot see Misalignment

HPs were tuned on P2 fold-0 validation pumps (training pumps only). That validation set holds 644 Normal, 34 Unbalance,
23 FaultySensor, 46 Rubbing and **0 Misalignment** samples. Tuning therefore cannot reward learning the last stage.
8 of 26 methods never predict Misalignment with their tuned settings.

Diagnosis of balanced_er (Misalignment recall 0.000 in every setting): `scripts/diagnose_balanced_er.py`, on fold 0
training data only. With the tuned setting (lr 1.07e-3, 12 epochs = 24 updates on the 70-sample stage) it labels all
70 Misalignment training samples as Rubbing (last-epoch loss 1.10). With 21 epochs (ER's tuned lr and epochs) or
60 epochs it labels all 70 correctly. So this is under-training of the single-class stage, not a code bug.
Re-choosing its epochs now would be test-informed, so the pre-registered tuned settings stay primary.

## 4. Robustness (tabular, tuned)

- **P1 (leaky random folds)** inflates every score: joint 0.819 vs 0.671 on P3. Reference only.
- **P4 (leave 3 pumps out) and P5 (25 % data)**: same top group (joint, dyn_expand, icarl, gdumb, memo). LOW POWER.
- **S2 class orders** (mean over 5 orders): joint 0.640, gdumb 0.550, icarl 0.547, lucir 0.528, ER 0.455. LOW POWER.
- **S3 domain-incremental, P3**: joint 0.678 better than ER; every other method not distinguishable from ER (0.557).
- **S5 online stream, P3**: joint 0.685 and dyn_expand 0.510 better than ER (0.390); foster 0.299 worse.
- **P7 5-shot head adaptation on the target pump (with 5 training-pump anchor samples per class)**: joint 0.764,
  dyn_expand 0.745, memo 0.736 and lucir 0.638 better than ER (0.569). Gains from adaptation are largest for
  finetune (+0.344), dggn_fscfd (+0.295) and der_plus (+0.248), and memo's Misalignment recall goes from 0.000
  (S1) to 0.840. Hypothesis: much of the forgetting sits in the classifier head, not the features.

## 5. Imbalance strategies (Step 5B; S1, M=50, seeds 42 and 6546)

| Method | Best strategy (P3 pooled F1) | none | Verdict |
|:--|:--|--:|:--|
| er | balanced_both 0.586 | 0.446 | not distinguishable (Friedman p = 7.5e-3; Holm per pair n.s.) |
| gdumb | focal 0.590 | 0.562 | better |
| cumulative | effective_number 0.689 | 0.661 | not distinguishable; balanced_both 0.560 is worse |

ER class weights count the replay memory too (it trains on stage + memory). For GDumb, loss re-weighting is a no-op
by design (it trains on its class-balanced memory), so balanced_ce / effective_number are identical to none.
LDAM on ER pushes Misalignment recall to 0.964 but drops Rubbing recall to 0.033.

## 6. Replay-memory size (Step 5C; S1, P3, 5 seeds; HPs tuned at M=50)

| Method | M=20 | M=50 | M=100 | M=200 | M=500 |
|:--|--:|--:|--:|--:|--:|
| gdumb | 0.450 (worse) | 0.548 | 0.580 | 0.622 (better) | 0.649 (better) |
| icarl | 0.548 | 0.567 | 0.566 | 0.567 | 0.586 |
| er | 0.350 (worse) | 0.464 | 0.416 | 0.498 (better) | 0.506 (better) |
| balanced_er | 0.397 (worse) | 0.434 | 0.457 | 0.475 | 0.465 |
| dggn_fscfd | 0.218 (worse) | 0.351 | 0.300 | 0.349 | 0.360 |

GDumb grows steadily (it trains only on its memory; time 0.5 to 5.4 s per run). iCaRL is flat (Friedman p = 0.37).
balanced_er never predicts Misalignment at any M (Section 3).

## 7. Input representation (Step 6)

S1, P3 pooled, 5 seeds, 6 methods x 3 inputs (990 runs). HPs were tuned on tabular features only and reused for
spectrum_band (Conv1DNet) and patches (PatchTransformer), so the non-tabular rows are "tabular-tuned".

| Method | tabular | spectrum_band | patches | Friedman p |
|:--|--:|--:|--:|--:|
| joint | 0.671 | 0.398 (worse) | 0.361 (worse) | 7.6e-4 |
| icarl | 0.567 | 0.325 (worse) | 0.387 (worse) | 3.9e-3 |
| gdumb | 0.548 | 0.256 (worse) | 0.231 (worse) | 2.6e-4 |
| er | 0.464 | 0.259 (worse) | 0.219 (worse) | 1.5e-4 |
| dggn_fscfd | 0.351 | 0.160 (worse) | 0.080 (worse) | 2.1e-5 |
| finetune | 0.253 | 0.197 (n.d.) | 0.260 (n.d.) | 0.12 |

The 7 tabular indicators beat both learned representations for every method that learns more than one stage;
even the joint upper bound drops from 0.671 to 0.398 / 0.361, so the gap is not a continual-learning effect.
Rubbing recall collapses with spectra (joint 0.023, er 0.014). The other inputs are also slower: joint inference
0.28 (spectrum) and 0.86 (patches) vs 0.05 ms/sample (tabular). Caveat: HPs were not tuned per input, so this shows
the tabular-tuned setting, not each representation's best.

## 8. What is not done

- PDF audit (2026-12-06): dggn_fscfd, risca_replay and scil are INSPIRED-BY (replay plus a term not in the paper);
  uciln is INSPIRED-BY from its abstract (PDF server unreachable). asbr_cl stays ADAPTED (the paper is a
  preprint, not a Sensors article). cir_buffer stays ADAPTED (same aim, different rule; a faithful ER-FA on S1
  equals class-balanced quotas). No paper method was reimplemented. 3 closed-access papers are not included.
- dyn_expand / memo / foster are implemented for the tabular MLP only.
- HPs were tuned once (tabular, M=50, imbalance none) and reused elsewhere; this is flagged in every table.
- P6 (temporal split) is out of scope: ESPset has no timestamps.
