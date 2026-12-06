# UCILN Adaptation Report

- **Paper Title:** UCILN: Unsupervised Class Incremental Learning Network for Cross-Domain Fault Diagnosis
- **Authors:** Zhan et al.
- **Venue:** IEEE Transactions on Instrumentation and Measurement, 2024 ([Brunel Repository](https://bura.brunel.ac.uk/bitstream/2438/30320/3/FullText.pdf))
- **Benchmark Fidelity Label:** `INSPIRED-BY` (2026-12-06, from the published abstract; PDF unreachable. The formulation below was written without the paper, see pdf_audit_2026-12-06.md)

---

## 1. Original Paper Formulation
- **Key Concept:** Unsupervised continual discovery of emerging fault classes across machine domains without ground truth labels.
- **Core Mechanism:** Combines self-supervised contrastive representation learning (InfoNCE between augmented/perturbed signal views) with unsupervised feature clustering to assign pseudo-labels to incoming exemplars in memory.

---

## 2. Adaptation for ESPset
1. **Feature Perturbation for Vibration Data:**
   - In the paper, multi-scale temporal augmentations were applied to continuous raw time-series. For ESPset, we apply physically plausible spectral/indicator jittering preserving 1X/2X order harmonics.
2. **Semi-Supervised / Continual Adaptation:**
   - In benchmark scenarios where stage labels are provided, contrastive consistency regularizes the supervised Cross-Entropy objective.

---

## 3. Expected Failure Modes on ESPset
- Severe class imbalance (68.6:1): Unsupervised clustering and pseudo-labeling degrade sharply when a class contains only 1.16% of total samples (Misalignment: 70 samples). Pseudo-clustering tends to merge Misalignment into majority Unbalance or Normal clusters.
