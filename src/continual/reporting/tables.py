"""Table Generation Pipeline for Continual Learning Benchmark.

Generates publication-quality LaTeX, Markdown, and CSV tables from the
aggregated benchmark results.
"""
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
from tabulate import tabulate

from src.continual.utils.paths import get_results_dir
from src.continual.reporting.aggregate import aggregate_runs


def format_val(val: float, precision: int = 4) -> str:
    if pd.isna(val) or val is None or val == "NaN":
        return "-"
    try:
        return f"{float(val):.{precision}f}"
    except (ValueError, TypeError):
        return str(val)


def generate_main_benchmark_table(df: pd.DataFrame, out_dir: Path):
    """Table 1: Main Benchmark on P2 S1 M=50 Tabular."""
    # Filter for canonical setup
    subset = df[
        (df["protocol"] == "P2") &
        (df["scenario"] == "S1") &
        (df["modality"] == "tabular") &
        (df["imbalance_strategy"] == "none") &
        ((df["buffer_size"] == 50) | (df["method"].isin(["joint", "cumulative", "fine_tuning", "finetune"])))
    ].copy()

    if subset.empty:
        print("Table 1: No matching records found.")
        return

    # Deduplicate by method (keeping latest or full epoch run)
    subset = subset.sort_values(by=["epochs", "macro_f1"], ascending=False).drop_duplicates(subset=["method"])

    # Define method order
    order = [
        "joint", "cumulative", "finetune", "fine_tuning",
        "er", "balanced_er", "der_plus", "gdumb", "agem", "icarl", "ewc", "online_ewc", "si", "mas", "lwf", "lucir",
        "asbr_cl", "dggn_fscfd", "risca_replay", "scil", "uciln", "cir_buffer", "dyn_expand", "memo", "foster", "expert_gate"
    ]
    subset["sort_idx"] = subset["method"].apply(lambda m: order.index(m) if m in order else 99)
    subset = subset.sort_values("sort_idx")

    headers = [
        "Method", "Fidelity", "Macro-F1 (SK)", "BWT", "Forgetting",
        "Misalignment Rec", "Rubbing Rec", "Train Time (s)", "Memory (MB)"
    ]

    rows = []
    latex_rows = []
    for _, r in subset.iterrows():
        name = r["method"].upper().replace("_", "-")
        fid = r["fidelity"]
        f1 = format_val(r["macro_f1"])
        bwt = format_val(r["bwt"])
        forg = format_val(r["forgetting"])
        mis = format_val(r["misalignment_recall"])
        rub = format_val(r["rubbing_recall"])
        time_s = format_val(r["train_time_sec"], precision=1)
        mem = format_val(r["peak_memory_mb"], precision=1)

        rows.append([name, fid, f1, bwt, forg, mis, rub, time_s, mem])
        latex_rows.append(f"{name} & \\textsc{{{fid}}} & {f1} & {bwt} & {forg} & {mis} & {rub} & {time_s} & {mem} \\\\")

    # Write Markdown
    md_content = "# Table 1: Main Benchmark Comparison (ESPset P2 / S1 / Tabular / M=50)\n\n"
    md_content += tabulate(rows, headers=headers, tablefmt="github") + "\n"
    with open(out_dir / "table1_main_benchmark.md", "w", encoding="utf-8") as f:
        f.write(md_content)

    # Write CSV
    subset_out = subset[[
        "method", "fidelity", "macro_f1", "bwt", "forgetting",
        "misalignment_recall", "rubbing_recall", "train_time_sec", "peak_memory_mb"
    ]]
    subset_out.to_csv(out_dir / "table1_main_benchmark.csv", index=False)

    # Write LaTeX
    latex_content = (
        "\\begin{table*}[t]\n"
        "\\centering\n"
        "\\caption{Continual Learning Benchmark on ESPset (Protocol P2, Scenario S1, $M=50$).}\n"
        "\\label{tab:main_benchmark}\n"
        "\\resizebox{\\textwidth}{!}{\n"
        "\\begin{tabular}{llccccccc}\n"
        "\\toprule\n"
        "\\textbf{Method} & \\textbf{Fidelity} & \\textbf{Macro-F1} $\\uparrow$ & \\textbf{BWT} $\\uparrow$ & "
        "\\textbf{Forgetting} $\\downarrow$ & \\textbf{Misalign Rec} $\\uparrow$ & \\textbf{Rubbing Rec} $\\uparrow$ & "
        "\\textbf{Time (s)} & \\textbf{Mem (MB)} \\\\\n"
        "\\midrule\n" +
        "\n".join(latex_rows) + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "}\n"
        "\\end{table*}\n"
    )
    with open(out_dir / "table1_main_benchmark.tex", "w", encoding="utf-8") as f:
        f.write(latex_content)

    print("Generated Table 1 (Main Benchmark).")


def generate_imbalance_table(df: pd.DataFrame, out_dir: Path):
    """Table 2: Imbalance Mitigation Factorial Comparison."""
    subset = df[df["imbalance_strategy"] != "none"].copy()
    if subset.empty:
        print("Table 2: No imbalance strategy records found.")
        return

    # Pivot table: Method vs Strategy (Macro-F1)
    pivot_f1 = subset.pivot_table(index="method", columns="imbalance_strategy", values="macro_f1", aggfunc="mean")
    pivot_mis = subset.pivot_table(index="method", columns="imbalance_strategy", values="misalignment_recall", aggfunc="mean")

    pivot_f1.to_csv(out_dir / "table2_imbalance_f1.csv")
    pivot_mis.to_csv(out_dir / "table2_imbalance_misalignment_recall.csv")

    md_content = "# Table 2: Imbalance Mitigation Comparison\n\n"
    md_content += "### Final Macro-F1 by Imbalance Strategy:\n\n"
    md_content += pivot_f1.to_markdown() + "\n\n"
    md_content += "### Misalignment Recall by Imbalance Strategy:\n\n"
    md_content += pivot_mis.to_markdown() + "\n"

    with open(out_dir / "table2_imbalance_mitigation.md", "w", encoding="utf-8") as f:
        f.write(md_content)

    print("Generated Table 2 (Imbalance Mitigation).")


def generate_buffer_table(df: pd.DataFrame, out_dir: Path):
    """Table 3: Buffer Capacity Sweep."""
    subset = df[df["buffer_size"] > 0].copy()
    if subset.empty:
        print("Table 3: No buffer sweep records found.")
        return

    pivot = subset.pivot_table(index="method", columns="buffer_size", values="macro_f1", aggfunc="mean")
    pivot.to_csv(out_dir / "table3_buffer_scaling.csv")

    md_content = "# Table 3: Buffer Capacity Scaling (Macro-F1 vs Memory Size M)\n\n"
    md_content += pivot.to_markdown() + "\n"

    with open(out_dir / "table3_buffer_scaling.md", "w", encoding="utf-8") as f:
        f.write(md_content)

    print("Generated Table 3 (Buffer Capacity Scaling).")


def generate_modality_table(df: pd.DataFrame, out_dir: Path):
    """Table 4: Representation Modality Ablation (controlled: S1, M=50, none, full epochs)."""
    subset = df[
        (df["protocol"] == "P2") &
        (df["scenario"] == "S1") &
        (df["imbalance_strategy"] == "none") &
        (df["buffer_size"] == 50) &
        (df["epochs"] >= 15)
    ].copy()
    if subset.empty or len(subset["modality"].unique()) < 2:
        print("Table 4: Insufficient modality ablation records.")
        return

    pivot = subset.pivot_table(index="method", columns="modality", values="macro_f1", aggfunc="mean")
    pivot.to_csv(out_dir / "table4_modality_ablation.csv")

    md_content = "# Table 4: Representation Modality Ablation (Macro-F1)\n\n"
    md_content += pivot.to_markdown() + "\n"

    with open(out_dir / "table4_modality_ablation.md", "w", encoding="utf-8") as f:
        f.write(md_content)

    print("Generated Table 4 (Modality Ablation).")


def generate_efficiency_table(df: pd.DataFrame, out_dir: Path):
    """Table 5: Resource & Deployment Profiling."""
    subset = df[
        (df["protocol"] == "P2") &
        (df["scenario"] == "S1") &
        (df["modality"] == "tabular") &
        (df["imbalance_strategy"] == "none")
    ].copy()

    if subset.empty:
        return

    subset = subset.sort_values(by=["epochs", "macro_f1"], ascending=False).drop_duplicates(subset=["method"])
    eff = subset[[
        "method", "fidelity", "train_time_sec", "peak_memory_mb", "inference_latency_ms"
    ]].sort_values("train_time_sec")

    eff.to_csv(out_dir / "table5_efficiency_profiling.csv", index=False)

    md_content = "# Table 5: Resource & Edge Deployment Profiling\n\n"
    md_content += eff.to_markdown(index=False) + "\n"

    with open(out_dir / "table5_efficiency_profiling.md", "w", encoding="utf-8") as f:
        f.write(md_content)

    print("Generated Table 5 (Efficiency Profiling).")


def generate_all_tables():
    """Compiles all benchmark summary tables."""
    results_dir = get_results_dir()
    df = aggregate_runs(results_dir)

    out_dir = results_dir / "aggregated" / "summary_tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    generate_main_benchmark_table(df, out_dir)
    generate_imbalance_table(df, out_dir)
    generate_buffer_table(df, out_dir)
    generate_modality_table(df, out_dir)
    generate_efficiency_table(df, out_dir)


if __name__ == "__main__":
    generate_all_tables()
