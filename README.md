# Multi-Paradigm AI Benchmarking for ESP Fault Diagnosis: Continual Learning Module

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTest](https://img.shields.io/badge/pytest-40%20passed-brightgreen.svg)](tests/)
[![Dataset: ESPset](https://img.shields.io/badge/dataset-ESPset%20(Mendeley%20V3)-orange.svg)](https://doi.org/10.17632/m268jsw339.3)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A rigorous, reproducible, leakage-free benchmark for **Continual Learning (CL)** in industrial fault diagnosis on the **ESPset** dataset ([Pellegrini et al., 2024](https://doi.org/10.17632/m268jsw339.3)).

📄 **Full Technical PDF Report:** [`docs/ESPset_Continual_Learning_Benchmark_Report.pdf`](docs/ESPset_Continual_Learning_Benchmark_Report.pdf)

---

## ⚡ Executive Summary of Findings

1. **Extreme Industrial Imbalance (68.6:1):**
   * Normal operating conditions account for **79.59%** ($4,801$ samples), while critical faults like **Misalignment** account for only **1.16%** ($70$ samples across 11 pumps, occurring *only* in Pump 4 and Pump 9).
2. **The Industrial Imbalance Dilemma:**
   * Standard Experience Replay (ER, $M=50$) maximizes **Macro-F1 (0.5214)** and **Raw Accuracy (73.19%)** by faithfully preserving the Normal majority class prior, but misses $60\%$ of Misalignment faults.
   * Adapted published papers (**Risca Replay, UCILN, SCIL**) prioritize rare fault detection (**$80\% - 86\%$ recall**), but suffer from false alarms on normal operating regimes.
   * **iCaRL + LDAM** achieves the Pareto-optimal edge trade-off: **$0.4061$ Macro-F1, $73.08\%$ Misalignment recall, and $85.71\%$ Rubbing recall**.
3. **The Overall Benchmark Winner:**
   * **GDumb ($M=500$)** on Protocol P2 achieves **`80.99%` Raw Accuracy**, **`70.74%` Balanced Accuracy**, and **`0.6343` Macro-F1**, outperforming every incremental method and even beating the full-data Cumulative upper bound.
4. **Parameter Regularization Failure:**
   * **EWC, Online EWC, and SI collapse completely ($< 0.01$ Macro-F1, $< 0.7\%$ accuracy)** under high-dimensional severe class imbalance.

---

## 📊 Benchmark Leaderboard (Protocol P2, Scenario S1, $M=50$, Tabular)

Evaluated under strict spatial pump isolation (Group K-Fold, zero test leakage) and Class-Incremental Scenario S1:

| Paradigm | Method | Fidelity Label | Raw Acc (%) $\uparrow$ | Balanced Acc (%) $\uparrow$ | Macro-F1 ($S_K$) $\uparrow$ | BWT $\uparrow$ | Forgetting $\downarrow$ | Misalignment Rec $\uparrow$ | Rubbing Rec $\uparrow$ | Time (s) | RAM (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bounds** | **CUMULATIVE** | `FAITHFUL` | **85.36%** | **57.28%** | **0.5975** | -0.0134 | 0.0220 | 0.3077 | 0.2857 | 19.0 | 17.5 |
| | **JOINT** | `FAITHFUL` | 82.98% | 51.51% | 0.5166 | 0.0000 | 0.0000 | 0.0385 | 0.2857 | 20.1 | 17.5 |
| | **FINE-TUNING** | `FAITHFUL` | 4.94% | 20.00% | 0.0188 | -0.3918 | 0.3918 | **1.0000** | 0.0000 | 6.7 | 17.4 |
| **Standard Baselines** | **ER (Reference)** | `FAITHFUL` | **73.19%** | **57.07%** | **0.5214** | -0.0439 | 0.0439 | 0.4038 | 0.2857 | 12.4 | 17.5 |
| | **iCaRL** | `FAITHFUL` | 58.84% | **58.58%** | 0.3924 | -0.1521 | 0.1521 | **0.7115** | 0.5714 | 5.8 | 17.5 |
| | **GDUMB ($M=50$)** | `FAITHFUL` | 52.28% | 55.04% | 0.3528 | -0.0889 | 0.0889 | **0.9423** | 0.4286 | **0.6** | 17.4 |
| | **BALANCED-ER** | `FAITHFUL` | 64.83% | 51.41% | 0.3516 | -0.1740 | 0.1740 | 0.0577 | **1.0000** | 7.5 | 17.5 |
| | **LUCIR** | `FAITHFUL` | 48.29% | 37.75% | 0.2948 | -0.2653 | 0.2653 | 0.7885 | 0.0000 | 8.4 | 17.5 |
| | **DER++** | `FAITHFUL` | 47.91% | 31.96% | 0.2352 | -0.2173 | 0.2173 | 0.8462 | 0.0000 | 16.4 | 17.5 |
| | **LWF** | `FAITHFUL` | 66.25% | 27.32% | 0.1955 | -0.2399 | 0.2399 | 0.0000 | 0.4286 | 5.5 | 17.5 |
| | **MAS** | `FAITHFUL` | 18.06% | 31.43% | 0.1823 | -0.1342 | 0.1342 | 0.0000 | 0.0000 | 7.7 | 17.5 |
| | **A-GEM** | `FAITHFUL` | 2.47% | 17.11% | 0.0454 | -0.3519 | 0.3519 | 0.3269 | 0.4286 | 17.9 | 17.5 |
| | **SI** | `FAITHFUL` | 0.67% | 15.00% | 0.0084 | -0.3933 | 0.3933 | 0.0192 | 0.7143 | 6.9 | 17.6 |
| | **EWC / ONLINE EWC**| `FAITHFUL` | 0.67% | 20.00% | 0.0026 | -0.3961 | 0.3961 | 0.0000 | **1.0000** | 5.6 | 17.7 |
| **Published Papers** | **DGGN / FSC-FD (2025)** | `ADAPTED` | **64.45%** | **56.99%** | **0.3689** | -0.1582 | 0.1582 | 0.3846 | **0.8571** | 7.0 | 17.5 |
| | **UCILN (2024)** | `ADAPTED` | 56.18% | 45.28% | 0.3640 | **-0.0703** | **0.0703** | **0.8077** | 0.0000 | 12.4 | 17.5 |
| | **RISCA REPLAY (2025)** | `ADAPTED` | 46.29% | 51.07% | 0.3524 | -0.2019 | 0.2019 | **0.8654** | 0.4286 | 12.3 | 17.5 |
| | **ASBR-CL (2026)** | `ADAPTED` | 31.84% | 38.67% | 0.2681 | -0.2203 | 0.2203 | 0.3077 | 0.5714 | 6.0 | 17.5 |
| | **SCIL (2026)** | `ADAPTED` | 16.73% | 37.42% | 0.2337 | -0.2439 | 0.2439 | **0.8269** | 0.0000 | 9.2 | 17.5 |
| | **CIR-BUFFER (2023)** | `ADAPTED` | 0.67% | 20.00% | 0.0026 | -0.4415 | 0.4415 | 0.0000 | **1.0000** | 12.3 | 17.5 |

*Complete camera-ready LaTeX table:* [`results/aggregated/superseded/summary_tables/table1_main_benchmark.tex`](results/aggregated/superseded/summary_tables/table1_main_benchmark.tex)

---

## 📈 Visual Benchmark Suite (300 DPI)

### 1. Sequential Retention Matrices ($R_{i,j}$)
Comparing retention across Cumulative, Naive Fine-Tuning, Reference ER, and DGGN/FSC-FD:
![Figure 1: R-Matrix Heatmaps](results/aggregated/figures/fig1_r_matrix_heatmaps.png)

### 2. The Industrial Pareto Frontier (Macro-F1 vs Misalignment Recall)
Highlighting the fundamental trade-off between majority calibration and minority fault sensitivity:
![Figure 2: Pareto Frontier](results/aggregated/figures/fig2_pareto_frontier.png)

### 3. Buffer Capacity Scaling ($M \in \{20, 50, 100, 200, 500\}$)
Monotonic scaling of GDumb up to $0.6343$ Macro-F1 vs iCaRL buffer invariance:
![Figure 3: Buffer Capacity Scaling](results/aggregated/figures/fig3_buffer_scaling.png)

---

## 🧪 Imbalance Mitigations & Representation Ablations

### Imbalance Mitigation (Macro-F1 & Misalignment Recall)
![Figure 4: Imbalance Mitigation](results/aggregated/figures/fig4_imbalance_mitigation.png)

- **LDAM-DRW Loss:** Top performer for prototype replay, elevating iCaRL to **$0.4061$ Macro-F1** and **$73.08\%$ Misalignment recall**.
- **Balanced Softmax (Logit Adj.):** Elevates Balanced-ER to **`80.99%` Raw Accuracy** and **$0.4422$ Macro-F1**.
- **SMOTE Warning:** Data-level minority generation within the current task manifold distorts unseen decision boundaries, dropping Balanced-ER Macro-F1 from $0.3476$ to $0.1523$.

### Modality Ablation (Macro-F1)
![Figure 5: Modality Ablation](results/aggregated/figures/fig5_modality_ablation.png)
- **Tabular MLP (7 indicators):** **$0.363 - 0.388$** (Highest sample efficiency under few-shot emergence).
- **Spectrum Conv1D (256 FFT bins at 1X/2X):** **$0.268 - 0.342$**.
- **PatchTransformer (5 harmonic tokens):** **$0.170 - 0.273$** (Prone to overfitting without pre-training).

---

## 🚀 Quickstart & Reproduction

### 1. Installation
```bash
git clone https://github.com/Abdelrahman-288/esp-multiparadigm-benchmark.git
cd esp-multiparadigm-benchmark
pip install -r env/requirements.txt
pip install -e .
```

### 2. Run Test Suite (40 Unit Tests)
```bash
pytest tests/ -v
```

### 3. Run Experiments
```bash
# Run single method experiment
python src/continual/experiments/run_experiment.py --method icarl --imbalance_strategy ldam --buffer_size 50

# Run full grid sweep
python src/continual/experiments/grid_runner.py --grid configs/continual/grids/buffer_sweep.yaml
```

### 4. Regenerate Tables, Figures & PDF Report
```bash
# Compile Parquet dataset and tables
python src/continual/reporting/tables.py

# Generate 300 DPI figures
python src/continual/reporting/plots.py

# Generate 6-page comprehensive PDF technical report
python scripts/generate_pdf_report.py
```

---

## 📁 Repository Structure

```
esp-multiparadigm-benchmark/
├── configs/continual/         # Experiment grids & YAML parameters
├── data/                      # Dataset specifications & DATA_CARD.md
├── docs/                      # Phase reports, protocols, and PDF report
│   └── ESPset_Continual_Learning_Benchmark_Report.pdf
├── env/                       # requirements.txt & environment locks
├── results/
│   ├── aggregated/            # all_results_long.parquet / .csv
│   │   ├── figures/           # 300 DPI publication PNG figures
│   │   └── summary_tables/    # LaTeX, Markdown, CSV tables
│   ├── splits/                # splits_manifest.json with SHA-256 hashes
│   └── MANIFEST.json          # Deterministic 107-run metadata registry
├── scripts/                   # Audit, dataset generation & PDF tools
├── src/continual/
│   ├── data/                  # ESPset loader, transforms, scalers
│   ├── experiments/           # Experiment runner & grid runner
│   ├── imbalance/             # LDAM, Focal, Balanced Softmax, Samplers
│   ├── methods/               # 21 CL strategies (baselines & paper methods)
│   ├── metrics/               # CL metrics (BWT, Forgetting, Bootstrap CI)
│   ├── models/                # TabularMLP, Conv1DNet, PatchTransformer
│   └── reporting/             # Aggregation, plotting, and LaTeX export
└── tests/                     # 40 comprehensive unit tests
```

---

## 📜 Citation & License
This project is licensed under the MIT License. If you use this continual learning benchmark on ESPset, please cite:
```bibtex
@article{pellegrini2024espset,
  title={ESPset: A vibration dataset for electrical submersible pumps},
  author={Pellegrini, et al.},
  journal={Data in Brief},
  volume={54},
  pages={110339},
  year={2024},
  publisher={Elsevier}
}
```
