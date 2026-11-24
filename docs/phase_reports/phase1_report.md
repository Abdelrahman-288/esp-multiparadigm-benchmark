# Phase 1 Report: Experimental Design, Splits, Scenarios, and Backbones

**Date:** 2026-11-24  
**Status:** Completed and Verified (15 unit tests passing)

---

## 1. Overview of Phase 1 Deliverables

Phase 1 establishes the experimental infrastructure for the Continual Learning benchmark on ESPset:
1. **Split Protocol Generators (`src/continual/splits/`)**:
   - `P1`: Stratified Random 5-Fold (Leakage-prone reference baseline).
   - `P2`: Stratified Group K-Fold by physical pump (Leak-free primary benchmark).
   - `P3`: Leave-One-Pump-Out (LOPO) across all 11 pumps.
   - `P4`: Repeated Leave-K-Pumps-Out holdouts.
   - `P5`: Low-Data Fractions ({10%, 25%, 50%}).
   - `P7`: Per-Pump Few-Shot Calibration.
2. **Immutable Split Manifest (`results/splits/splits_manifest.json`)**:
   - Generated `.npz` files for every fold across all protocols.
   - SHA-256 provenance checksum computed and recorded for each fold to enable team sharing and leak verification.
3. **Scenario Partitions (`src/continual/scenarios/`)**:
   - `S1` Canonical Class-Incremental: Stage 0 `[Normal, Unbalance, Sensor]` -> Stage 1 `[Rubbing]` -> Stage 2 `[Misalignment]`.
   - `S2` Class Order Robustness: 5 permutations including Misalignment-first and 1-class-per-stage.
   - `S3` Domain-Incremental: Sequential pump domains.
   - `S5` Streaming batches.
4. **Standardized Model Backbones (`src/continual/models/`)**:
   - `Representation A (Tabular)`: 3-layer MLP (`TabularMLP`).
   - `Representation B (Spectral)`: 1D-CNN (`Conv1DNet`).
   - `Representation C (Harmonic Patches)`: 5-patch Transformer (`PatchTransformer`), aligned with TEML tokens.
   - `Classifier Heads`: Linear, Cosine-Similarity with temperature scaling, and Nearest Class Mean (NCM).

---

## 2. Split Audit & Leakage Verification

- **P1 Leakage Confirmed:** Auditing P1 folds showed 100% of physical pumps leaked across train and test partitions, confirming its role as an inflated baseline reference.
- **P2 Leak-Free Guarantee:** All 4 folds of P2 achieved 0 leaked pumps between train/val and test. Test pumps:
  - Fold 0: Pumps [4, 0] (1,052 test samples)
  - Fold 1: Pumps [9, 8, 6] (1,285 test samples)
  - Fold 2: Pumps [5, 3] (1,250 test samples)
  - Fold 3: Pumps [1, 2, 7, 10] (2,445 test samples)
- **Validation Isolation:** Validation data for P2 and P3 is strictly selected from within training pumps only. Test pumps are never touched during validation or tuning.

---

## 3. Test Suite Status
All 15 unit tests in `tests/` pass with zero warnings:
- `test_espset_loader.py` (4 tests)
- `test_models.py` (4 tests)
- `test_scenarios.py` (2 tests)
- `test_splits.py` (5 tests)
