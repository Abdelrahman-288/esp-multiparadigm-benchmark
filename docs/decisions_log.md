# Architecture & Experimental Decisions Log

| Decision ID | Date | Component | Decision Made | Rationale & Trade-offs |
| :--- | :--- | :--- | :--- | :--- |
| **DEC-001** | 2026-11-24 | Phase 0 Setup | ESPset spectrum memory-mapping via numpy `.npy` | Loading 1.8GB ASCII CSV into RAM repeatedly introduces 10x overhead; `spectrum.npy` is memory-mapped as float32 in read-only mode (`mmap_mode='r'`). |
| **DEC-002** | 2026-11-24 | Metrics | Pre-registration of Macro-F1 and Misalignment Recall | Severe 68:1 imbalance renders standard accuracy misleading (predicting Normal gives ~79.6% accuracy). |
| **DEC-003** | 2026-11-24 | Split Protocol | P1 designated as LEAKAGE-PRONE baseline only | Physical ESP pumps share distinct structural resonance and baseline sensor drift. Only group-based splits (P2, P3, P4) prevent inter-pump leakage. |
| **DEC-004** | 2026-11-24 | Replay Buffer | Minimum Misalignment share parameterization | In standard reservoir sampling with M=50, the probability of retaining rare class samples (1.16%) decays to zero. |
| **DEC-005** | 2026-11-24 | Reproducibility | Write-once `results/runs/<run_id>` with hashing | Prevents accidental overwriting of experiment runs; `all_results_long.parquet` serves as single immutable truth source. |
