# Continual Learning Benchmark Protocol on ESPset

**Document Version:** 1.0.0 (Frozen for Benchmarking)  
**Scope:** Continual Learning (CL) on ESPset for Electrical Submersible Pump Fault Diagnosis.

---

## 1. Benchmark Objectives & Primary Metrics

### 1.1 Declared Primary and Secondary Metrics (Pre-Registered)
To prevent metric cherry-picking under severe imbalance (Normal 4,801 vs. Misalignment 70):
1. **Primary Metric**: **Macro-Averaged F1-Score at Final Stage ($S_K$)** ($F1_{\text{macro}}^{(K)}$).
   - Equal weight to all encountered classes, preventing the 79.6% majority class from masking minority failure.
2. **Secondary Primary Metrics**:
   - **Misalignment Class Recall at Final Stage** ($R_{\text{mis}}^{(K)}$): Direct measurement of few-shot catastrophic forgetting on the most vulnerable class (70 samples total).
   - **Rubbing Class Recall at Final Stage** ($R_{\text{rub}}^{(K)}$).
3. **Continual Learning Dynamics**:
   - **Backward Transfer (BWT)**: $\text{BWT} = \frac{1}{K-1} \sum_{i=1}^{K-1} (R_{K, i} - R_{i, i})$ where $R_{i, j}$ is metric (Accuracy or F1) on task $j$ after training on task $i$.
   - **Forgetting ($F$)**: $\text{Forgetting} = \frac{1}{K-1} \sum_{j=1}^{K-1} \max_{l \in \{1,\dots,K-1\}} (R_{l, j} - R_{K, j})$.
   - **Average Accuracy / Macro-F1 across stages**: $\bar{A} = \frac{1}{K} \sum_{i=1}^K R_{K, i}$.
4. **Computational & Deployment Cost**:
   - Training wall-clock time per stage (seconds).
   - Peak GPU/RAM memory footprint (MB).
   - Inference latency per sample (milliseconds).
   - Replay buffer size ($M$ instances or bytes).

---

## 2. Dataset Definition: ESPset Only

- **Source**: Pellegrini et al., 2024 (Mendeley Data V3).
- **Physical System**: 11 distinct physical Electrical Submersible Pumps (`esp_id` $\in \{0, 1, \dots, 10\}$).
- **Total Samples**: 6,032 observations.
- **Classes**:
  - `Normal`: 4,801 (79.59%)
  - `Unbalance`: 576 (9.55%)
  - `Faulty sensor`: 295 (4.89%)
  - `Rubbing`: 290 (4.81%)
  - `Misalignment`: 70 (1.16%)
- **Data Modalities & Inputs**:
  - **Representation A (Tabular)**: 7 vibration indicators: `median(8,13)`, `rms(98,102)`, `median(98,102)`, `peak1x`, `peak2x`, `a`, `b`. Target backbone: 3-layer MLP.
  - **Representation B (FFT Spectrum)**: 12,103 order-normalized FFT bins (memory-mapped float32 `spectrum.npy`). 1X rotational harmonic = bin 3003; 2X harmonic = bin 6006. Band-reduced variant extracts local windows around 8-13 Hz, 98-102 Hz, 1X, and 2X. Target backbone: 1D-CNN.
  - **Representation C (Harmonic Patches)**: 5 tokenized patches around key physical frequencies (aligned with TEML transformer tokens). Target backbone: Small Patch-Transformer.

---

## 3. Method Fidelity Categorization

Every algorithm run and reported must carry one of three strict fidelity labels:
1. `FAITHFUL`: Identical algorithmic implementation and hyperparameters directly specified in the published paper.
2. `ADAPTED`: Identical algorithmic principles, but the neural network backbone, input representation, or optimization parameters are standardized to match the ESPset benchmark framework.
3. `INSPIRED-BY`: Concept derived from the paper's core hypothesis, with necessary modifications to accommodate tabular/spectral vibration data or extreme class imbalance.

*Architecture-based methods (added 2026-12-03):* `dyn_expand` (Dynamically Expandable Representation, Yan et al. 2021) and `memo` (Zhou et al. 2023), both `ADAPTED`: one new feature branch per stage, old branches frozen, M = 50 reservoir memory, auxiliary new-vs-old head; mask pruning and balanced classifier fine-tuning are left out. Added 2026-12-05: `foster` (Wang et al. 2022, `ADAPTED`): the same expansion plus distillation of the old model, then compression back to one branch by distillation into a fresh network (logit adjustment and class-balanced distillation weights left out); `expert_gate` (Aljundi et al. 2017, `ADAPTED`): one expert per stage, initialised from the most related earlier expert, and one sigmoid autoencoder gate per stage on the scaled inputs; a sample goes to the gate with the lowest reconstruction error; no replay memory. Expert Gate is not run on P7 because the head-only calibration needs a single head. Task-ID methods (PNN, PackNet, HAT) are not included because class-incremental testing gives no task ID.

---

## 4. Scenarios

- **S1 (Canonical Class-Incremental)**:
  - 3 Stages:
    - Stage 1: `[Normal, Unbalance, Faulty sensor]`
    - Stage 2: `[Rubbing]`
    - Stage 3: `[Misalignment]`
  - Standard Replay Buffer Budget: $M = 50$ (swept over $\{20, 50, 100, 200, 500\}$).
- **S2 (Class Order Robustness)**:
  - $\ge 5$ random class permutations, explicitly including:
    - Order A: Misalignment first `[Misalignment, Normal] -> [Unbalance] -> [Rubbing] -> [Faulty sensor]`.
    - Order B: Single class per step (5 sequential stages).
- **S3 (Domain-Incremental across Pumps)**:
  - Grouping the 11 physical pumps into sequential domain tasks to test cross-pump distribution shift without new classes.
- **S5 (Streaming)**:
  - Sequential arrival of individual batches with drift and unknown boundaries.
  - *Implementation (added 2026-12-03, before any S5 result was seen):* online class-incremental stream in S1 class order with blurry boundaries: 10 % of each later stage's training samples arrive early, mixed into the previous segment (new classes appear gradually). Each sample is seen once (one pass, batch size 10, stream order kept). The stream is cut into 3 consecutive segments and scored after each, so forgetting/BWT stay defined. Joint stays an offline upper bound. GDumb keeps its tuned epochs: it reads the stream once into memory and its epochs are passes over that memory (changed 2026-12-05 after the smoke run gave GDumb a single memory pass and Macro-F1 0.00). Methods still receive a call per segment, so "unknown boundaries" is approximated by the blurry class mix, not hidden entirely.

---

## 5. Split Protocols & Leakage Prevention

- **P1 (Stratified Random 5-Fold)**: *LEAKAGE-PRONE REFERENCE ONLY*. Random splitting mixes rows from identical pumps across train and test sets.
- **P2 (Stratified Group K-Fold by `esp_id`)**: Pumps are strictly partitioned into non-overlapping groups.
- **P3 (Leave-One-Pump-Out, LOPO)**: 11 folds, each leaving 1 pump out for evaluation. Absent classes in the test pump are masked as undefined (never imputed as 0 or 1).
- **P4 (Leave-K-Pumps-Out)**: Repeated random pump-group holds.
- **P5 (Low-Data Fractions)**: Data scarcity stress testing ({10%, 25%, 50%}).
- **P6 (Temporal Protocol)**: Conditioned on Phase 0 verification of genuine chronological ordering.
  - *Status: OUT OF SCOPE.* Phase 0 (`docs/audit_report.md` §5) found no timestamp column and a mean lag-1 autocorrelation of the vibration indicators of -0.005 within pumps, so row order is not time order. A time-ordered split would be a random split under another name; P6 is not run.
- **P7 (Per-Pump Few-Shot Calibration)**: Evaluating fast adaptation using few unlabeled/labeled exemplars from target pump.
  - *Implementation (fixed 2026-11-30, before any P7 result was seen):* folds are the 11 P3 LOPO folds. From the held-out pump, 5 labelled shots per class are drawn (half the samples, at least 1, for rarer classes); the rest of that pump is the test set. After continual training on the training pumps, the model is scored on the test set (`pre_adapt_*`), calibrated on the shots, and scored again on the same samples (`macro_f1`, `adapt_gain_macro_f1`). Calibration is identical for all methods and not tuned: frozen backbone (BatchNorm statistics and dropout fixed), head-only cross-entropy, Adam lr 1e-3, 100 full-batch steps, on the shots plus an anchor of 5 samples of every class from the training pumps (added 2026-11-30 after the smoke run: the shots always cover exactly the classes present on the target pump, so training on them alone would tell the head which classes are absent). iCaRL, which predicts with class means rather than its head, instead recomputes each class mean from its exemplars plus the shots. Shots are never used for validation.

*Strict Isolation Rule:* Scalers, normalizers, resampling, and hyperparameter tuning MUST be fitted exclusively on current training folds. Never compute global statistics over the whole dataset.

---

## 6. LOPO Pooling, Statistical Testing & Tuning Rules (Version 1.1.0 Update)

### 6.1 Frozen Primary Metric & Stage-0 Isolation
- The frozen primary metric is **Macro-F1 at the final stage ($S_K$)** evaluated across all classes present in the test set.
- `StageWiseScaler` is fitted strictly on Stage 0 training data only, with zero look-ahead to future stages or validation/test pumps.

### 6.2 P3 (LOPO) Pooling Rule
- Misalignment (70 samples total) exists **only** in Pump 4 (52 samples) and Pump 9 (18 samples).
- In P3 (11 Leave-One-Pump-Out folds):
  1. **Per-fold evaluation:** For the 9 folds where Misalignment is absent from the held-out pump, Misalignment recall is strictly `NaN` (masked, never `0.0` or `1.0`).
  2. **Pooled LOPO evaluation:** Because each of the 11 folds holds out a disjoint pump, pooling `predictions.npz` (`y_true`, `y_pred`) across all 11 folds yields an exact out-of-sample prediction for every one of the 6,032 ESPset samples, enabling per-class recall computation over **all 70 Misalignment samples** and **all 290 Rubbing samples** without double counting. Both per-fold and pooled values are reported.

### 6.3 Pump-Level Bootstrap & Non-Parametric Significance Testing
- Observations within a physical pump (`esp_id`) are correlated; therefore, **bootstrap 95% confidence intervals (2,000 resamples) resample over independent pump/fold blocks**, never over individual rows.
- Seeds within each fold are averaged first to form one independent block score per `(method, fold_id)`.
- Pairwise comparisons use **paired Wilcoxon signed-rank tests** with **Holm-Bonferroni** correction, alongside the **Friedman omnibus test** across all methods.
- Block counts ($N = 4$ for P2; $N = 11$ for P3) are always reported explicitly. When $N < 6$ (low power, e.g., P2's minimum two-sided Wilcoxon $p = 0.125$) or when CIs overlap / corrected $p \ge 0.05$, differences are reported as **"not distinguishable"**.

### 6.4 Fair Hyperparameter Tuning Budget
- Every method receives an equal budget of **20 random-search trials** tuned strictly on training-pump validation splits (`val_indices`).
- Objective: validation Macro-F1 over classes defined in validation, with a guard rejecting configurations that predict a single class. Tuned configurations are frozen to `results/tuning/<method>.json` prior to any test evaluation.

### 6.5 Imbalance Strategies in Class-Incremental Stages (Step 5B)
- Count-based strategies (`balanced_ce`, `effective_number`, `ldam`, `balanced_both`, `balanced_softmax`) derive class weights / margins from class counts, recomputed at every stage with no look-ahead.
- S1 stages 1 and 2 hold a single class, so counts from stage labels alone give all-ones weights (plain CE). Since 2026-12-05, for methods that train on stage data **plus** replay memory (`er`, `balanced_er`), the counts include the labels in the memory as it stands at the start of the stage. These runs carry `imbalance_counts: stage+memory` in their config; earlier ER runs of these strategies are superseded.
- GDumb trains only on its class-balanced memory after the last stage, so loss re-weighting is **not applicable** to it (weights are all 1; `balanced_ce` / `effective_number` equal `none` by design). Cumulative stages contain every class seen so far, so its counts were already correct.
- `class_weighted` is the same code as `balanced_ce` and is not run separately. The balanced batch sampler acts on stage data only, so for replay methods it changes stage 0 only.
