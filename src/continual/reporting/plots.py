"""Publication-Grade Plotting Pipeline for Continual Learning Benchmark.

Generates 300 DPI figures for research manuscripts:
1. R-Matrix Heatmaps (Cumulative vs Fine-Tuning vs ER vs Paper methods)
2. Forgetting Progression Curves across Stages
3. Pareto Frontier: Macro-F1 vs Misalignment Recall (The Imbalance Dilemma)
4. Buffer Capacity Scaling Curves (Macro-F1 vs M)
5. Imbalance Mitigation Bar Charts
"""
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[3]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from typing import Optional, List, Dict, Any
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.continual.utils.paths import get_results_dir


plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    "font.family": "sans-serif"
})


def plot_r_matrix_heatmaps(results_dir: Path, out_dir: Path):
    """Figure 1: R-Matrix Heatmaps for key paradigms."""
    runs_dir = results_dir / "runs"
    methods_to_plot = ["cumulative", "finetune", "er", "dggn_fscfd"]
    titles = [
        "Cumulative (Upper Bound)",
        "Fine-Tuning (Naive / Catastrophic Forgetting)",
        "Experience Replay (M=50)",
        "DGGN / FSC-FD (Adapted Replay)"
    ]

    r_matrices = []
    found_methods = []

    for m in methods_to_plot:
        # Search for run folder matching method
        matching_runs = [d for d in runs_dir.iterdir() if d.is_dir() and d.name.startswith(f"{m}_")]
        if not matching_runs:
            continue
        run_p = matching_runs[0]
        r_file = run_p / "R_matrix.npy"
        if not r_file.exists():
            r_file = run_p / "r_matrix.npy"
        if r_file.exists():
            r_mat = np.load(r_file)
            r_matrices.append(r_mat)
            found_methods.append(m)

    if len(r_matrices) < 2:
        print("plot_r_matrix_heatmaps: Not enough R-matrices found to plot.")
        return

    fig, axes = plt.subplots(1, len(r_matrices), figsize=(4 * len(r_matrices), 3.5), sharey=True)
    if len(r_matrices) == 1:
        axes = [axes]

    for idx, (mat, title) in enumerate(zip(r_matrices, titles[:len(r_matrices)])):
        ax = axes[idx]
        sns.heatmap(
            mat,
            annot=True,
            fmt=".3f",
            cmap="Blues",
            cbar=(idx == len(r_matrices) - 1),
            vmin=0.0,
            vmax=1.0,
            ax=ax,
            square=True,
            xticklabels=[f"T{i}" for i in range(mat.shape[1])],
            yticklabels=[f"After T{i}" for i in range(mat.shape[0])]
        )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Evaluated Stage")
        if idx == 0:
            ax.set_ylabel("Training Stage")

    plt.suptitle("Class-Incremental Evaluation Matrices ($R_{i,j}$ F1 Score)", fontsize=13, y=1.03)
    plt.tight_layout()
    fig_path = out_dir / "fig1_r_matrix_heatmaps.png"
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {fig_path}")


def plot_pareto_frontier(df: pd.DataFrame, out_dir: Path):
    """Figure 2: Pareto Frontier - Overall Macro-F1 vs Rare-Fault Recall (Misalignment)."""
    # Filter for standard canonical setup
    subset = df[
        (df["protocol"] == "P2") &
        (df["scenario"] == "S1") &
        (df["modality"] == "tabular") &
        (df["imbalance_strategy"] == "none") &
        (df["misalignment_recall"].notna())
    ].copy()

    if subset.empty:
        print("plot_pareto_frontier: No records found.")
        return

    subset = subset.sort_values(by=["epochs", "macro_f1"], ascending=False).drop_duplicates(subset=["method"])

    fig, ax = plt.subplots(figsize=(8.5, 6))

    # Category definitions
    bounds = ["joint", "cumulative", "fine_tuning", "finetune"]
    paper_methods = ["asbr_cl", "dggn_fscfd", "risca_replay", "scil", "uciln", "cir_buffer"]

    for _, row in subset.iterrows():
        m = row["method"]
        x = row["macro_f1"]
        y = row["misalignment_recall"]

        if m in bounds:
            color = "#2ca02c"  # Green
            marker = "^"
            size = 120
        elif m in paper_methods:
            color = "#d62728"  # Red
            marker = "s"
            size = 100
        else:
            color = "#1f77b4"  # Blue
            marker = "o"
            size = 90

        ax.scatter(x, y, color=color, marker=marker, s=size, alpha=0.85, edgecolors="black", linewidths=0.8)
        label_text = m.upper().replace("_", "-")
        # Offset labels slightly
        ax.annotate(
            label_text,
            (x, y),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=9,
            fontweight="bold" if m in paper_methods or m == "er" else "normal"
        )

    # Custom legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='^', color='w', label='Bounds (Joint / Cum / FT)', markerfacecolor='#2ca02c', markersize=10, markeredgecolor='k'),
        Line2D([0], [0], marker='o', color='w', label='Standard CL Baselines (ER / DER++ / iCaRL)', markerfacecolor='#1f77b4', markersize=10, markeredgecolor='k'),
        Line2D([0], [0], marker='s', color='w', label='Published CL Papers (Adapted)', markerfacecolor='#d62728', markersize=10, markeredgecolor='k'),
    ]
    ax.legend(handles=legend_elements, loc="center left", frameon=True, framealpha=0.9)

    ax.set_xlabel("Overall Macro-F1 at Final Stage ($S_K$) $\\rightarrow$", fontweight="bold")
    ax.set_ylabel("Misalignment Recall (Rare Class 4, 68.6:1 Imbalance) $\\rightarrow$", fontweight="bold")
    ax.set_title("Pareto Frontier: Overall Macro-F1 vs. Safety-Critical Rare Fault Detection", fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.set_xlim(-0.02, 0.65)
    ax.set_ylim(-0.05, 1.05)

    plt.tight_layout()
    fig_path = out_dir / "fig2_pareto_frontier.png"
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {fig_path}")


def plot_buffer_capacity(df: pd.DataFrame, out_dir: Path):
    """Figure 3: Buffer Capacity Scaling Curves."""
    subset = df[(df["buffer_size"] > 0) & (df["imbalance_strategy"] == "none")].copy()
    if subset.empty or len(subset["buffer_size"].unique()) < 2:
        print("plot_buffer_capacity: Insufficient buffer sizes.")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    methods = subset["method"].unique()
    palette = sns.color_palette("tab10", n_colors=len(methods))

    for idx, m in enumerate(methods):
        m_sub = subset[subset["method"] == m].sort_values("buffer_size")
        if len(m_sub) < 2:
            continue
        ax1.plot(m_sub["buffer_size"], m_sub["macro_f1"], marker="o", label=m.upper().replace("_", "-"), color=palette[idx], linewidth=2)
        ax2.plot(m_sub["buffer_size"], m_sub["misalignment_recall"], marker="s", label=m.upper().replace("_", "-"), color=palette[idx], linewidth=2)

    ax1.set_xscale("log", base=2)
    ax1.set_xlabel("Replay Buffer Size (M)")
    ax1.set_ylabel("Macro-F1 ($S_K$)")
    ax1.set_title("Overall Macro-F1 vs. Memory Size (M)", fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend()

    ax2.set_xscale("log", base=2)
    ax2.set_xlabel("Replay Buffer Size (M)")
    ax2.set_ylabel("Misalignment Recall (Rare Class)")
    ax2.set_title("Rare Class Detection vs. Memory Size (M)", fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    fig_path = out_dir / "fig3_buffer_scaling.png"
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {fig_path}")


def plot_imbalance_bars(df: pd.DataFrame, out_dir: Path):
    """Figure 4: Imbalance Mitigation Strategies Bar Chart."""
    subset = df[df["imbalance_strategy"] != "none"].copy()
    if subset.empty:
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    pivot = subset.pivot_table(index="imbalance_strategy", columns="method", values="macro_f1", aggfunc="mean")
    pivot.plot(kind="bar", ax=ax, width=0.8, colormap="viridis")

    ax.set_title("Impact of Imbalance Mitigation on Continual Macro-F1", fontweight="bold", pad=10)
    ax.set_xlabel("Imbalance Strategy", fontweight="bold")
    ax.set_ylabel("Macro-F1 (SK)", fontweight="bold")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax.legend(title="Method")

    plt.tight_layout()
    fig_path = out_dir / "fig4_imbalance_mitigation.png"
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {fig_path}")


def plot_modality_comparison(df: pd.DataFrame, out_dir: Path):
    """Figure 5: Representation Modality Ablation Bar Chart."""
    subset = df[(df["protocol"] == "P2") & (df["imbalance_strategy"] == "none") & (df["buffer_size"] == 50)].copy()
    if subset.empty or len(subset["modality"].unique()) < 2:
        return

    fig, ax = plt.subplots(figsize=(8, 4.5))
    pivot = subset.pivot_table(index="method", columns="modality", values="macro_f1", aggfunc="mean")
    pivot.plot(kind="bar", ax=ax, width=0.7, colormap="plasma")

    ax.set_title("Representation Modality Ablation (Macro-F1)", fontweight="bold", pad=10)
    ax.set_xlabel("Continual Learning Method", fontweight="bold")
    ax.set_ylabel("Macro-F1 (SK)", fontweight="bold")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax.legend(title="Modality", labels=["Patches (Transformer)", "Spectrum Band (Conv1D)", "Tabular MLP (7 Ind.)"])

    plt.tight_layout()
    fig_path = out_dir / "fig5_modality_ablation.png"
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {fig_path}")


def generate_all_plots():
    """Generates all publication figures."""
    results_dir = get_results_dir()
    from src.continual.reporting.aggregate import aggregate_runs
    df = aggregate_runs(results_dir)

    out_dir = results_dir / "aggregated" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_r_matrix_heatmaps(results_dir, out_dir)
    plot_pareto_frontier(df, out_dir)
    plot_buffer_capacity(df, out_dir)
    plot_imbalance_bars(df, out_dir)
    plot_modality_comparison(df, out_dir)


if __name__ == "__main__":
    generate_all_plots()
