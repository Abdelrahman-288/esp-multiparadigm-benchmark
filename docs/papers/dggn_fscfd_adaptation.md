# DGGN (FSC-FD) Adaptation Report

- **Paper Title:** Few-Shot Class-Incremental Fault Diagnosis with Dual-Granularity Representations
- **Authors:** M. Yang et al.
- **Venue:** arXiv preprint arXiv:2508.16634, 2025 (Official Code: [MentaY/DGGN](https://github.com/MentaY/DGGN))
- **Benchmark Fidelity Label:** `INSPIRED-BY` (PDF audit 2026-12-06, see pdf_audit_2026-12-06.md: the "Original Paper Formulation" below was written without the PDF and is wrong)

---

## 1. Original Paper Formulation
- **Key Concept:** Constructs dual-granularity representations separating coarse-grained operational modes (speed/load operating states) from fine-grained fault defect features.
- **Graph Alignment:** Maintains prototype nodes in feature graph topology and pulls fine-grained fault features towards class prototype centers while regularizing coarse operating representations.
- **Original Data & Backbone:** 1D-CNN + Graph Convolutional Network (GCN) evaluated on laboratory bearing test rigs (CWRU, SEU).

---

## 2. Adaptation for ESPset
1. **Backbone Adaptation:**
   - Evaluated on our standardized benchmark backbones (`TabularMLP` for 7 indicators, `Conv1DNet` for spectra).
2. **Operational Modality:**
   - In ESPset, operational variation is driven by 11 discrete physical pumps (`esp_id` 0 to 10) rather than steady laboratory speed settings.
   - Dual-granularity prototypes are mapped to pump operational baselines and fine-grained fault categories.

---

## 3. Expected Failure Modes on ESPset
- Inter-pump domain shift is severe. If prototypes are calculated on Pump 4 and evaluated on unseen pumps, the prototype distance metric can suffer domain drift, confusing pump-specific resonances with fault signatures.
