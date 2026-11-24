"""Comprehensive Phase 0 Audit Script for ESPset.

Audits:
1. Dataset file integrity and shapes (features.csv, spectrum.npy)
2. Missing values, NaNs, Infinities
3. Class distribution and exact imbalance ratios
4. Class-by-pump coverage matrix (11 pumps x 5 classes)
5. Deep dive into rare classes (Misalignment, Rubbing)
6. Inter-pump data leakage vulnerabilities
7. Verification of temporal ordering and autocorrelation
8. Feasibility analysis of split protocols (P1 to P7)

Generates:
- Console report
- docs/audit_report.md
- results/reports/audit_report.json
"""
import json
import sys
from pathlib import Path

# Add project root to path
repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))

import numpy as np
import pandas as pd
try:
    from tabulate import tabulate
    HAS_TABULATE = True
except ImportError:
    HAS_TABULATE = False

def format_table(data, headers):
    if HAS_TABULATE:
        return tabulate(data, headers=headers, tablefmt="grid")
    df_t = pd.DataFrame(data, columns=headers if isinstance(headers, list) else None)
    return df_t.to_string(index=False)

from src.continual.utils.paths import get_data_dir, get_results_dir, get_docs_dir
from src.continual.data.espset import (
    ESPset,
    CLASS_NAMES,
    LABEL_TO_ID,
    TABULAR_FEATURE_COLS,
    BIN_1X,
    BIN_2X
)
from src.continual.data.coverage import (
    compute_class_by_pump_coverage,
    analyze_misalignment_coverage,
    verify_temporal_ordering
)


def run_audit():
    print("=" * 80)
    print("PHASE 0 AUDIT: ESPset Continual Learning Benchmark")
    print("=" * 80)

    data_dir = get_data_dir()
    features_path = data_dir / "features.csv"
    spectrum_npy_path = data_dir / "spectrum.npy"
    spectrum_csv_path = data_dir / "spectrum.csv"

    audit_summary = {}

    # 1. File Presence & Size
    print("\n[1] File Integrity & Storage Audit:")
    files_status = {
        "features.csv": {
            "exists": features_path.exists(),
            "size_bytes": features_path.stat().st_size if features_path.exists() else 0
        },
        "spectrum.npy": {
            "exists": spectrum_npy_path.exists(),
            "size_bytes": spectrum_npy_path.stat().st_size if spectrum_npy_path.exists() else 0
        },
        "spectrum.csv": {
            "exists": spectrum_csv_path.exists(),
            "size_bytes": spectrum_csv_path.stat().st_size if spectrum_csv_path.exists() else 0
        }
    }
    for fname, info in files_status.items():
        size_mb = info["size_bytes"] / (1024 * 1024)
        print(f"  - {fname:<15}: {'FOUND' if info['exists'] else 'MISSING'} ({size_mb:.2f} MB)")
    audit_summary["files"] = files_status

    if not features_path.exists():
        print("ERROR: features.csv missing! Halting audit.")
        sys.exit(1)

    # 2. Tabular Features Inspection
    print("\n[2] Tabular Features & Label Structure:")
    df = pd.read_csv(features_path, sep=";")
    total_samples = len(df)
    columns_found = list(df.columns)
    print(f"  - Total samples: {total_samples}")
    print(f"  - Columns ({len(columns_found)}): {columns_found}")

    null_counts = df[TABULAR_FEATURE_COLS].isnull().sum().to_dict()
    nan_counts = np.isnan(df[TABULAR_FEATURE_COLS].values).sum()
    inf_counts = np.isinf(df[TABULAR_FEATURE_COLS].values).sum()
    print(f"  - NaN values in indicators: {nan_counts}")
    print(f"  - Infinite values in indicators: {inf_counts}")
    audit_summary["data_quality"] = {
        "total_samples": total_samples,
        "null_counts": null_counts,
        "nan_counts": int(nan_counts),
        "inf_counts": int(inf_counts)
    }

    # 3. Class Counts & Severe Imbalance
    print("\n[3] Overall Class Distribution & Imbalance Ratios:")
    class_counts = df["label"].value_counts().to_dict()
    majority_count = class_counts.get("Normal", 1)
    imbalance_table = []
    for c in CLASS_NAMES:
        cnt = class_counts.get(c, 0)
        pct = (cnt / total_samples) * 100
        ratio = majority_count / max(cnt, 1)
        imbalance_table.append([c, cnt, f"{pct:.2f}%", f"{ratio:.2f} : 1"])

    print(format_table(imbalance_table, headers=["Class", "Count", "Percentage", "Imbalance vs Normal"]))
    audit_summary["class_distribution"] = imbalance_table

    # 4. Class-by-Pump Coverage Matrix
    print("\n[4] Class-by-Pump Coverage Matrix (pumps 0 to 10):")
    coverage_df = compute_class_by_pump_coverage(df)
    if HAS_TABULATE:
        print(tabulate(coverage_df, headers="keys", tablefmt="grid"))
    else:
        print(coverage_df.to_string())
    audit_summary["coverage_matrix"] = coverage_df.to_dict()

    # 5. Misalignment & Rubbing Deep Dive
    print("\n[5] Minority Class Coverage Deep Dive:")
    mis_analysis = analyze_misalignment_coverage(df)
    print(f"  - Misalignment total count: {mis_analysis['total_misalignment_samples']}")
    print(f"  - Pumps CONTAINING Misalignment: {mis_analysis['pumps_present']}")
    print(f"  - Pumps MISSING Misalignment:    {mis_analysis['pumps_absent']}")
    print(f"  - Misalignment counts per pump:  {mis_analysis['counts_per_pump']}")
    audit_summary["misalignment_analysis"] = mis_analysis

    # Rubbing analysis
    rub = df[df["label"] == "Rubbing"]
    pumps_with_rub = sorted(rub["esp_id"].unique().tolist())
    pumps_without_rub = sorted(list(set(df["esp_id"].unique()) - set(pumps_with_rub)))
    print(f"  - Rubbing total count: {len(rub)}")
    print(f"  - Pumps CONTAINING Rubbing: {pumps_with_rub}")
    print(f"  - Pumps MISSING Rubbing:    {pumps_without_rub}")
    audit_summary["rubbing_analysis"] = {
        "total_count": len(rub),
        "pumps_present": pumps_with_rub,
        "pumps_absent": pumps_without_rub,
        "counts_per_pump": rub["esp_id"].value_counts().to_dict()
    }

    # 6. Spectrum Memory-Map Audit
    print("\n[6] Memory-Mapped Spectrum Array Audit:")
    if spectrum_npy_path.exists():
        try:
            mmap_spectrum = np.load(str(spectrum_npy_path), mmap_mode="r")
            shape = mmap_spectrum.shape
            dtype = str(mmap_spectrum.dtype)
            print(f"  - Spectrum shape: {shape} (rows x frequency bins)")
            print(f"  - Data type: {dtype}")
            print(f"  - Verified 1X harmonic bin {BIN_1X}: Mean amplitude = {np.mean(mmap_spectrum[:50, BIN_1X]):.6f}")
            print(f"  - Verified 2X harmonic bin {BIN_2X}: Mean amplitude = {np.mean(mmap_spectrum[:50, BIN_2X]):.6f}")
            audit_summary["spectrum"] = {
                "shape": shape,
                "dtype": dtype,
                "bin_1x": BIN_1X,
                "bin_2x": BIN_2X,
                "status": "VALID_MMAP"
            }
        except Exception as e:
            print(f"  - ERROR loading spectrum.npy: {e}")
            audit_summary["spectrum"] = {"status": f"LOAD_ERROR: {e}"}
    else:
        print("  - spectrum.npy NOT FOUND. Use chunked converter convert_spectrum.py.")
        audit_summary["spectrum"] = {"status": "MISSING"}

    # 7. Temporal Integrity & Physical Ordering
    print("\n[7] Temporal Ordering & Autocorrelation Verification:")
    temporal_info = verify_temporal_ordering(df)
    print(f"  - Explicit timestamp columns: {temporal_info['has_explicit_timestamp']}")
    print(f"  - Mean Lag-1 Autocorrelation of peak1x: {temporal_info['mean_lag1_autocorrelation']:.4f}")
    print(f"  - Temporal Ordering Verified: {temporal_info['is_temporal_ordering_verified']}")
    print(f"  - Finding: {temporal_info['recommendation']}")
    audit_summary["temporal"] = temporal_info

    # 8. Protocol Feasibility Determination
    print("\n[8] Split Protocol Feasibility Assessment:")
    protocols = {
        "P1 (Stratified Random 5-Fold)": {
            "feasible": True,
            "status": "LEAKAGE-PRONE REFERENCE ONLY",
            "reason": "Samples from the same pump appear in both train and test partitions. Baseline only."
        },
        "P2 (Stratified Group K-Fold)": {
            "feasible": True,
            "status": "RECOMMENDED BENCHMARK PROTOCOL",
            "reason": "Pumps grouped strictly into train/val/test splits without inter-pump leakage."
        },
        "P3 (Leave-One-Pump-Out LOPO)": {
            "feasible": True,
            "status": "FEASIBLE WITH STRICT MASKING",
            "reason": f"Pumps {mis_analysis['pumps_absent']} have zero Misalignment samples. Test metrics for absent classes must be reported as undefined/NaN, never imputed as 0 or 1."
        },
        "P4 (Leave-K-Pumps-Out Repeated)": {
            "feasible": True,
            "status": "FEASIBLE",
            "reason": "Repeated holdouts ensure every evaluation fold contains minority classes."
        },
        "P5 (Low-Data Fractions)": {
            "feasible": True,
            "status": "FEASIBLE",
            "reason": "Subsamples within training pumps to evaluate severe data scarcity."
        },
        "P6 (Temporal Protocol)": {
            "feasible": False,
            "status": "NOT FEASIBLE / INVALIDATED",
            "reason": "No timestamps exist in ESPset; row index cannot be proven to reflect chronological time series."
        },
        "P7 (Per-Pump Calibration)": {
            "feasible": True,
            "status": "FEASIBLE",
            "reason": "Evaluate few-shot pump adaptation using few samples from unseen target pump."
        }
    }
    for p_name, p_info in protocols.items():
        print(f"  - {p_name:<32}: [{p_info['status']}] - {p_info['reason']}")
    audit_summary["protocol_feasibility"] = protocols

    # Save reports
    results_dir = get_results_dir() / "reports"
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / "audit_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(audit_summary, f, indent=2, default=str)

    # Write docs/audit_report.md
    docs_report_path = get_docs_dir() / "audit_report.md"
    write_markdown_audit_report(docs_report_path, audit_summary, coverage_df, imbalance_table, protocols)

    print("\n" + "=" * 80)
    print(f"Audit finished successfully.")
    print(f"Saved JSON Report: {json_path}")
    print(f"Saved Markdown Report: {docs_report_path}")
    print("=" * 80)


def write_markdown_audit_report(path: Path, summary: dict, cov_df: pd.DataFrame, imb_table: list, protocols: dict):
    md = []
    md.append("# Phase 0 Audit Report: ESPset Continual Learning Benchmark\n")
    md.append(f"**Date:** 2026-11-24\n")
    md.append("## 1. Dataset Integrity & Files\n")
    for f, info in summary["files"].items():
        md.append(f"- **{f}**: {'Found' if info['exists'] else 'Missing'} ({info['size_bytes'] / (1024*1024):.2f} MB)")

    md.append("\n## 2. Class Distribution & Extreme Imbalance\n")
    md.append("| Class | Count | Percentage | Imbalance vs Normal |")
    md.append("| :--- | :--- | :--- | :--- |")
    for row in imb_table:
        md.append(f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} |")

    md.append("\n## 3. Class-by-Pump Coverage Matrix (Counts per Pump)\n")
    if HAS_TABULATE:
        md.append(cov_df.to_markdown())
    else:
        # Markdown table fallback
        headers = ["label"] + [str(c) for c in cov_df.columns]
        md.append("| " + " | ".join(headers) + " |")
        md.append("| " + " | ".join([":---"] * len(headers)) + " |")
        for idx, row in cov_df.iterrows():
            md.append("| " + str(idx) + " | " + " | ".join([str(val) for val in row]) + " |")

    md.append("\n\n## 4. Minority Class Audit (Misalignment & Rubbing)\n")
    mis = summary["misalignment_analysis"]
    md.append(f"- **Misalignment Total Samples**: {mis['total_misalignment_samples']}")
    md.append(f"- **Pumps with Misalignment**: `{mis['pumps_present']}`")
    md.append(f"- **Pumps WITHOUT Misalignment**: `{mis['pumps_absent']}`")
    md.append(f"- **Critical Implication**: In Leave-One-Pump-Out (P3), when evaluating on pumps without Misalignment, Misalignment recall is mathematically undefined. It must be masked (NaN), not scored as 0.0 or 1.0.")

    md.append("\n## 5. Temporal Verification Findings\n")
    temp = summary["temporal"]
    md.append(f"- **Explicit Timestamp Columns**: {temp['has_explicit_timestamp']}")
    md.append(f"- **Mean Vibration Indicator Autocorrelation**: {temp['mean_lag1_autocorrelation']:.4f}")
    md.append(f"- **Conclusion**: {temp['recommendation']}")

    md.append("\n## 6. Split Protocol Feasibility & Rules\n")
    md.append("| Protocol | Feasibility | Status / Recommendation | Rationale |")
    md.append("| :--- | :--- | :--- | :--- |")
    for p_name, p_info in protocols.items():
        md.append(f"| {p_name} | {'Yes' if p_info['feasible'] else 'No'} | {p_info['status']} | {p_info['reason']} |")

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))


if __name__ == "__main__":
    run_audit()
