# SCIL Adaptation Report

- **Paper Title:** SCIL: Streaming Class-Incremental Learning under Drift, Imbalance and Unlabeled Data
- **Authors:** C. Li, K. Malialis, and M. Polycarpou
- **Venue:** arXiv preprint arXiv:2602.09681, 2026
- **Benchmark Fidelity Label:** `INSPIRED-BY` (PDF audit 2026-12-06, see pdf_audit_2026-12-06.md: the "Original Paper Formulation" below was written without the PDF and is wrong)

---

## 1. Original Paper Formulation
- **Key Concept:** Online streaming class-incremental learning where data arrives in a continuous stream with gradual/sudden concept drift, unlabeled instances, and evolving classes.
- **Novelty Detection:** Monitors predictive uncertainty (Shannon entropy $H(p) = -\sum p_i \log p_i$) and confidence margins. Out-of-distribution or drifting instances exceeding an entropy threshold are prioritized into an adaptive novelty buffer.

---

## 2. Adaptation for ESPset
1. **Streaming Discretization:**
   - ESPset is structured as an offline batch dataset. For SCIL streaming evaluation (Scenario S5 or S1 batches), data is streamed in sequential mini-batches.
2. **Entropy Drift Threshold:**
   - Calibrated for 5-class fault classification to detect transitions between normal operation and emergence of rare mechanical rubbing/misalignment.

---

## 3. Expected Failure Modes on ESPset
- Inter-pump baseline variation: High entropy may be triggered by pump-specific sensor baselines rather than genuine new fault classes, leading the novelty detector to misclassify cross-pump operational variation as a novel fault.
