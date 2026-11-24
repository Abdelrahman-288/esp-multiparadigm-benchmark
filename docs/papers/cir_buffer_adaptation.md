# CIR Buffer Policy Adaptation Report

- **Paper Title:** Class-Incremental Learning with Repetition
- **Venue:** arXiv preprint arXiv:2301.11396, 2023
- **Benchmark Fidelity Label:** `ADAPTED`

---

## 1. Original Paper Formulation
- **Key Concept:** Solves the challenge of imbalanced and repetitive class arrivals in continuous data streams by introducing frequency-aware buffer management.
- **Eviction Rule:** Rather than uniform reservoir sampling, the probability of evicting an exemplar from the buffer is proportional to its cumulative arrival frequency:
  $$P_{\text{evict}}(c) = \frac{N_c}{\sum_{j} N_j}$$
- This naturally protects under-represented or rarely repeating classes from being overwhelmed by frequent classes.

---

## 2. Adaptation for ESPset
1. **Direct Alignment with ESPset Imbalance:**
   - In ESPset, `Normal` has 4,801 samples while `Misalignment` has only 70 samples. Standard reservoir sampling yields less than 1 expected Misalignment exemplar in an $M=50$ buffer.
   - Frequency-aware eviction aggressively targets `Normal` instances for eviction while preserving rare `Misalignment` and `Rubbing` exemplars.

---

## 3. Expected Failure Modes on ESPset
- Over-retention of noisy minority exemplars: If an early noisy sample or sensor artifact of a rare class enters the buffer, the frequency-inverse retention rule protects it almost indefinitely, potentially distorting the decision boundary.
