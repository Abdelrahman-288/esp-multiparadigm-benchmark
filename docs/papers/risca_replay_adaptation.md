# Risca Replay Adaptation Report

- **Paper Title:** Continual Learning for Rotating Machinery Fault Diagnosis with Cross-Domain Variations
- **Authors:** C. Risca, A. Lourenco, and G. Marreiros
- **Venue:** arXiv preprint arXiv:2504.10151, 2025
- **Benchmark Fidelity Label:** `INSPIRED-BY` (PDF audit 2026-12-06, see pdf_audit_2026-12-06.md: the "Original Paper Formulation" below was written without the PDF and is wrong)

---

## 1. Original Paper Formulation
- **Key Concept:** Tackles continual learning under rotating machinery operational variations (changing speeds and loads) by combining Experience Replay with cross-domain alignment.
- **Alignment Objective:** Regularizes the feature space using Maximum Mean Discrepancy (MMD) between the incoming operational domain batch and stored memory buffer exemplars.
- **Loss:** $\mathcal{L} = \mathcal{L}_{\text{curr}} + \alpha \mathcal{L}_{\text{buf}} + \beta \text{MMD}(f(X_{\text{curr}}), f(X_{\text{buf}}))$.

---

## 2. Adaptation for ESPset
1. **Domain Definition:**
   - In the paper, domains represent laboratory motor speed states. In ESPset, domains represent the 11 distinct physical ESP pumps (`esp_id` 0 to 10).
2. **Backbone & Input:**
   - Adapted to standardized 3-layer MLP on 7 vibration indicators and 1D-CNN on order-normalized frequency bins.

---

## 3. Expected Failure Modes on ESPset
- Because `Normal` instances represent 79.6% of the data, the empirical distribution of $f(X_{\text{curr}})$ is heavily biased toward healthy baseline vibration, potentially causing MMD alignment to align healthy features at the expense of separating rare faults like Misalignment (70 samples).
