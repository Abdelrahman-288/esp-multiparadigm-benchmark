# Phase 0 Audit Report: ESPset Continual Learning Benchmark

**Date:** 2026-11-24

## 1. Dataset Integrity & Files

- **features.csv**: Found (0.64 MB)
- **spectrum.npy**: Found (278.49 MB)
- **spectrum.csv**: Found (1740.58 MB)

## 2. Class Distribution & Extreme Imbalance

| Class | Count | Percentage | Imbalance vs Normal |
| :--- | :--- | :--- | :--- |
| Normal | 4801 | 79.59% | 1.00 : 1 |
| Unbalance | 576 | 9.55% | 8.34 : 1 |
| Faulty sensor | 295 | 4.89% | 16.27 : 1 |
| Rubbing | 290 | 4.81% | 16.56 : 1 |
| Misalignment | 70 | 1.16% | 68.59 : 1 |

## 3. Class-by-Pump Coverage Matrix (Counts per Pump)

| label         |   0 |   1 |   2 |   3 |   4 |   5 |   6 |   7 |   8 |   9 |   10 |   Total |
|:--------------|----:|----:|----:|----:|----:|----:|----:|----:|----:|----:|-----:|--------:|
| Normal        | 201 | 644 | 277 | 347 | 578 | 614 | 272 | 612 | 309 | 308 |  639 |    4801 |
| Unbalance     |  51 |  34 |   1 |   6 | 103 |  58 | 102 |  72 |  69 |  73 |    7 |     576 |
| Faulty sensor |   0 |  23 |  10 |  11 |  60 |  79 |   4 |   0 | 108 |   0 |    0 |     295 |
| Rubbing       |   0 |  46 |  12 |  56 |   7 |  79 |   0 |   0 |   0 |  22 |   68 |     290 |
| Misalignment  |   0 |   0 |   0 |   0 |  52 |   0 |   0 |   0 |   0 |  18 |    0 |      70 |
| Total         | 252 | 747 | 300 | 420 | 800 | 830 | 378 | 684 | 486 | 421 |  714 |    6032 |


## 4. Minority Class Audit (Misalignment & Rubbing)

- **Misalignment Total Samples**: 70
- **Pumps with Misalignment**: `[4, 9]`
- **Pumps WITHOUT Misalignment**: `[0, 1, 2, 3, 5, 6, 7, 8, 10]`
- **Critical Implication**: In Leave-One-Pump-Out (P3), when evaluating on pumps without Misalignment, Misalignment recall is mathematically undefined. It must be masked (NaN), not scored as 0.0 or 1.0.

## 5. Temporal Verification Findings

- **Explicit Timestamp Columns**: False
- **Mean Vibration Indicator Autocorrelation**: -0.0052
- **Conclusion**: Temporal ordering NOT verified: ESPset lacks explicit timestamp columns. Row 'id' indices cannot be assumed to form a continuous physical time series. P6 temporal protocol and temporal replay policies (e.g. ASBR-CL temporal rule) must be adapted or disabled to prevent ungrounded time assumptions.

## 6. Split Protocol Feasibility & Rules

| Protocol | Feasibility | Status / Recommendation | Rationale |
| :--- | :--- | :--- | :--- |
| P1 (Stratified Random 5-Fold) | Yes | LEAKAGE-PRONE REFERENCE ONLY | Samples from the same pump appear in both train and test partitions. Baseline only. |
| P2 (Stratified Group K-Fold) | Yes | RECOMMENDED BENCHMARK PROTOCOL | Pumps grouped strictly into train/val/test splits without inter-pump leakage. |
| P3 (Leave-One-Pump-Out LOPO) | Yes | FEASIBLE WITH STRICT MASKING | Pumps [0, 1, 2, 3, 5, 6, 7, 8, 10] have zero Misalignment samples. Test metrics for absent classes must be reported as undefined/NaN, never imputed as 0 or 1. |
| P4 (Leave-K-Pumps-Out Repeated) | Yes | FEASIBLE | Repeated holdouts ensure every evaluation fold contains minority classes. |
| P5 (Low-Data Fractions) | Yes | FEASIBLE | Subsamples within training pumps to evaluate severe data scarcity. |
| P6 (Temporal Protocol) | No | NOT FEASIBLE / INVALIDATED | No timestamps exist in ESPset; row index cannot be proven to reflect chronological time series. |
| P7 (Per-Pump Calibration) | Yes | FEASIBLE | Evaluate few-shot pump adaptation using few samples from unseen target pump. |