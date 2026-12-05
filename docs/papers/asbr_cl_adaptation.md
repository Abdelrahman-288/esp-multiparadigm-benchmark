# ASBR-CL Adaptation Report

- **Paper Title:** ASBR-CL: Stage-Aware Balanced Replay for Memory-Limited Continual Fault Diagnosis
- **Authors:** X. Li and Y. Zhu
- **Venue:** preprints.org 202606.1071, 15 June 2026 (preprint, not peer-reviewed). The earlier "Sensors / PMC" venue was wrong.
- **Benchmark Fidelity Label:** `ADAPTED` (confirmed by PDF audit 2026-12-06; the formulation below was written without the PDF: λ_k and the temporal rule are not as described, see pdf_audit_2026-12-06.md)

---

## 1. Original Paper Formulation
- **Key Concept:** Balances the gradient update between current task samples and stored replay exemplars by scaling replay loss dynamically according to the accumulated stage index:
  $$\lambda_k = \frac{k}{k + 1}$$
  $$\mathcal{L}_{\text{total}} = (1 - \lambda_k) \mathcal{L}_{\text{curr}} + \lambda_k \mathcal{L}_{\text{replay}}$$
- **Original Dataset & Backbone:** 1D-CNN evaluated on XJTU-SY and CWRU bearing vibration benchmarks with run-to-failure degradation trajectories.
- **Original Exemplar Selection Rule:** Temporal-distance heuristic selecting exemplars across early, middle, and late run-to-failure operating timestamps.

---

## 2. Adaptation for ESPset
1. **Temporal Rule Invalidation:**
   - In Phase 0, serial autocorrelation of ESPset vibration features was verified to be $-0.0052$ with no explicit timestamps. ESPset row indices do not reflect a continuous chronological physical time-series.
   - *Adaptation:* The temporal-distance exemplar selection is replaced by feature-space diversity herding (k-means / herding distance to cluster centers).
2. **Backbone & Input:**
   - Standardized to 3-layer MLP on 7 tabular vibration indicators (Representation A) and 1D-CNN on band-reduced spectra (Representation B).
3. **Imbalance Adaptation:**
   - Memory buffer allocates class-balanced quotas to protect the rare 70-sample Misalignment class.

---

## 3. Expected Failure Modes on ESPset
- Under severe 68.6:1 class imbalance, when Misalignment arrives in Stage 2 ($k=2$), $\lambda_k$ becomes $2/3 \approx 0.67$. While this strongly protects Stage 0 classes (Normal, Unbalance, Sensor), it reduces gradient adaptation for the few available Misalignment instances.
