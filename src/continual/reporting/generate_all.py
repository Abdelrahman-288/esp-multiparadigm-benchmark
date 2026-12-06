"""Step 6: Generate All Benchmark Reports, Tables, and Figures.

Re-aggregates all results/runs/, computes statistics, and produces:
  - T1: Main P2 benchmark table (mean ± std across 5 seeds, 4 folds)
  - T2: P3 LOPO pooled table (all pumps seen)
  - T3: Protocol comparison P1 vs P2 vs P3
  - T4: Balanced upper bounds (Step 2 results)
  - T5: Imbalance strategy comparison (Step 5B results)
  - T6: HP tuning impact table (default vs tuned)
  - F1: R-matrix heatmaps (top 6 methods)
  - F2: Pareto frontier (Macro-F1 vs memory)
  - F3: Buffer scaling curves with CI bands
  - F4: Imbalance mitigation comparison
  - F5: Modality ablation

Usage:
  python src/continual/reporting/generate_all.py
  python src/continual/reporting/generate_all.py --smoke   # quick check only
"""
import argparse
import json
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(repo_root))

import numpy as np
import pandas as pd

from src.continual.utils.paths import get_results_dir
from src.continual.reporting.aggregate import aggregate_runs
from src.continual.metrics.statistics import compute_benchmark_statistics


CANONICAL_METHOD_ORDER = [
    "joint", "cumulative",
    "finetune",
    "er", "balanced_er", "der_plus", "gdumb", "agem", "icarl",
    "ewc", "online_ewc", "si", "mas", "lwf", "lucir",
    "asbr_cl", "dggn_fscfd", "risca_replay", "scil", "uciln", "cir_buffer",
    "dyn_expand", "memo", "foster", "expert_gate",
]


def _fmt(val, prec=4, pct=False):
    if pd.isna(val):
        return "—"
    try:
        v = float(val)
        if pct:
            return f"{v*100:.1f}%"
        return f"{v:.{prec}f}"
    except (ValueError, TypeError):
        return str(val)


def _mean_std(series):
    """Return (mean, std) dropping NaN."""
    vals = series.dropna().values
    if len(vals) == 0:
        return float("nan"), float("nan")
    return float(np.mean(vals)), float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)


# ---------------------------------------------------------------------------
# T1: Main P2 Benchmark Table
# ---------------------------------------------------------------------------
def generate_T1_main_table(df: pd.DataFrame, out_dir: Path):
    """P2 | S1 | tabular | imbalance=none | M=50 | 5 seeds × 4 folds."""
    subset = df[
        (df["protocol"] == "P2") &
        (df["scenario"] == "S1") &
        (df["modality"] == "tabular") &
        (df["imbalance_strategy"] == "none") &
        ((df["buffer_size"] == 50) | (df["method"].isin(["joint", "cumulative", "finetune"]))) &
        (df["epochs"] >= 15) &
        (df["tuned"] == False)
    ].copy()

    if subset.empty:
        print("T1: No data. Run Step 1 P2 grid first.")
        return

    grouped = subset.groupby("method")
    rows_md = ["| Method | Fidelity | Macro-F1 mean±std | BWT | Forgetting | Misal Rec | Rub Rec |",
               "|:--|:--|--:|--:|--:|--:|--:|"]
    rows_csv = []

    for m in CANONICAL_METHOD_ORDER:
        if m not in grouped.groups:
            continue
        g = grouped.get_group(m)
        f1_m, f1_s = _mean_std(g["macro_f1"])
        bwt_m, _ = _mean_std(g["bwt"])
        fgt_m, _ = _mean_std(g["forgetting"])
        mr_m, _ = _mean_std(g["misalignment_recall"])
        rr_m, _ = _mean_std(g["rubbing_recall"])
        fid = g["fidelity_label"].iloc[0] if "fidelity_label" in g.columns else "?"
        n = len(g)
        rows_md.append(
            f"| {m.upper()} | {fid} | {_fmt(f1_m)}±{_fmt(f1_s)} | {_fmt(bwt_m)} | {_fmt(fgt_m)} | {_fmt(mr_m)} | {_fmt(rr_m)} |"
        )
        rows_csv.append({
            "method": m, "fidelity": fid, "n_runs": n,
            "macro_f1_mean": f1_m, "macro_f1_std": f1_s,
            "bwt_mean": bwt_m, "forgetting_mean": fgt_m,
            "misalignment_recall_mean": mr_m, "rubbing_recall_mean": rr_m,
        })

    md_path = out_dir / "T1_main_benchmark_P2.md"
    md_path.write_text(
        "# T1: Main Benchmark — P2, S1, Tabular, No Imbalance, M=50\n\n"
        "> Mean ± std over 5 seeds × 4 folds. Absent classes → NaN (shown as —).\n\n"
        + "\n".join(rows_md), encoding="utf-8"
    )
    csv_path = out_dir / "T1_main_benchmark_P2.csv"
    pd.DataFrame(rows_csv).to_csv(csv_path, index=False)
    print(f"  T1: {md_path} ({len(rows_csv)} methods)")


# ---------------------------------------------------------------------------
# T2: P3 Pooled LOPO Table
# ---------------------------------------------------------------------------
def generate_T2_p3_lopo(df: pd.DataFrame, out_dir: Path):
    """P3 | S1 | tabular | imbalance=none | M=50 | pooled across all 11 folds × 5 seeds."""
    subset = df[
        (df["protocol"] == "P3") &
        (df["scenario"] == "S1") &
        (df["modality"] == "tabular") &
        (df["imbalance_strategy"] == "none") &
        ((df["buffer_size"] == 50) | (df["method"].isin(["joint", "cumulative", "finetune"]))) &
        (df["epochs"] >= 15) &
        (df["tuned"] == False)
    ].copy()

    if subset.empty:
        print("T2: No P3 data.")
        return

    grouped = subset.groupby("method")
    rows_md = ["| Method | Fidelity | n_runs | Pooled Macro-F1 mean±std | BWT | Forgetting | Misal Rec (n≤2) | Rub Rec |",
               "|:--|:--|--:|--:|--:|--:|--:|--:|"]
    rows_csv = []

    for m in CANONICAL_METHOD_ORDER:
        if m not in grouped.groups:
            continue
        g = grouped.get_group(m)
        f1_m, f1_s = _mean_std(g["macro_f1"])
        bwt_m, _ = _mean_std(g["bwt"])
        fgt_m, _ = _mean_std(g["forgetting"])
        mr_m, _ = _mean_std(g["misalignment_recall"])
        rr_m, _ = _mean_std(g["rubbing_recall"])
        fid = g["fidelity_label"].iloc[0] if "fidelity_label" in g.columns else "?"
        n = len(g)
        rows_md.append(
            f"| {m.upper()} | {fid} | {n} | {_fmt(f1_m)}±{_fmt(f1_s)} | {_fmt(bwt_m)} | {_fmt(fgt_m)} | {_fmt(mr_m)}† | {_fmt(rr_m)} |"
        )
        rows_csv.append({
            "method": m, "fidelity": fid, "n_runs": n,
            "macro_f1_mean": f1_m, "macro_f1_std": f1_s,
            "bwt_mean": bwt_m, "forgetting_mean": fgt_m,
            "misalignment_recall_mean": mr_m, "rubbing_recall_mean": rr_m,
        })

    md_content = (
        "# T2: P3 LOPO Pooled Benchmark — S1, Tabular, No Imbalance, M=50\n\n"
        "> Pooled across all 11 LOPO folds × 5 seeds (n_runs = 55 per method max).\n"
        "> † Misalignment recall uses only 2 blocks (Pump 4=52 samples, Pump 9=18 samples); LOW POWER.\n\n"
        + "\n".join(rows_md)
    )
    md_path = out_dir / "T2_p3_lopo_benchmark.md"
    md_path.write_text(md_content, encoding="utf-8")
    pd.DataFrame(rows_csv).to_csv(out_dir / "T2_p3_lopo_benchmark.csv", index=False)
    print(f"  T2: {md_path} ({len(rows_csv)} methods)")


# ---------------------------------------------------------------------------
# T3: Protocol Comparison P1 vs P2 vs P3
# ---------------------------------------------------------------------------
def generate_T3_protocol_comparison(df: pd.DataFrame, out_dir: Path):
    """Compare Macro-F1 across P1, P2, P3 for canonical setup."""
    rows_csv = []
    rows_md = ["| Method | P1 F1 | P2 F1 | P3 F1 | P1→P2 Δ | P1→P3 Δ |",
               "|:--|--:|--:|--:|--:|--:|"]

    for m in CANONICAL_METHOD_ORDER:
        row = {"method": m}
        f1_vals = {}
        for proto in ["P1", "P2", "P3"]:
            subset = df[
                (df["method"] == m) &
                (df["protocol"] == proto) &
                (df["scenario"] == "S1") &
                (df["modality"] == "tabular") &
                (df["imbalance_strategy"] == "none") &
                ((df["buffer_size"] == 50) | (m in ["joint", "cumulative", "finetune"])) &
                (df["epochs"] >= 15)
            ]
            if not subset.empty:
                f1_vals[proto] = float(subset["macro_f1"].mean())
            else:
                f1_vals[proto] = float("nan")
            row[f"macro_f1_{proto}"] = f1_vals[proto]

        d12 = f1_vals["P2"] - f1_vals["P1"] if not (pd.isna(f1_vals["P2"]) or pd.isna(f1_vals["P1"])) else float("nan")
        d13 = f1_vals["P3"] - f1_vals["P1"] if not (pd.isna(f1_vals["P3"]) or pd.isna(f1_vals["P1"])) else float("nan")
        row["delta_p1_p2"] = d12
        row["delta_p1_p3"] = d13
        rows_csv.append(row)

        rows_md.append(
            f"| {m.upper()} | {_fmt(f1_vals['P1'])} | {_fmt(f1_vals['P2'])} | {_fmt(f1_vals['P3'])} | "
            f"{'+' if not pd.isna(d12) and d12 > 0 else ''}{_fmt(d12)} | "
            f"{'+' if not pd.isna(d13) and d13 > 0 else ''}{_fmt(d13)} |"
        )

    md_path = out_dir / "T3_protocol_comparison.md"
    md_path.write_text(
        "# T3: Protocol Comparison — P1 vs P2 vs P3 (Macro-F1, S1, Tabular, M=50, No Imbalance)\n\n"
        "> Δ = Protocol Macro-F1 minus P1 Macro-F1. Positive = inflation vs P1 (simpler holdout).\n\n"
        + "\n".join(rows_md), encoding="utf-8"
    )
    pd.DataFrame(rows_csv).to_csv(out_dir / "T3_protocol_comparison.csv", index=False)
    print(f"  T3: {md_path}")


# ---------------------------------------------------------------------------
# T4: Balanced Upper Bounds (Step 2)
# ---------------------------------------------------------------------------
def generate_T4_balanced_bounds(df: pd.DataFrame, out_dir: Path):
    """Compare Joint/Cumulative with and without balancing strategies."""
    bounds_methods = ["joint", "cumulative"]
    strategies = ["none", "balanced_ce", "balanced_sampler", "balanced_both"]

    rows_md = ["| Method | Imbalance | Protocol | Macro-F1 mean | BWT | Misal Rec |",
               "|:--|:--|:--|--:|--:|--:|"]
    rows_csv = []

    for m in bounds_methods:
        for imb in strategies:
            for proto in ["P2", "P3"]:
                subset = df[
                    (df["method"] == m) &
                    (df["protocol"] == proto) &
                    (df["scenario"] == "S1") &
                    (df["modality"] == "tabular") &
                    (df["imbalance_strategy"] == imb) &
                    (df["epochs"] >= 15)
                ]
                if subset.empty:
                    continue
                f1_m, f1_s = _mean_std(subset["macro_f1"])
                bwt_m, _ = _mean_std(subset["bwt"])
                mr_m, _ = _mean_std(subset["misalignment_recall"])
                rows_md.append(
                    f"| {m.upper()} | {imb} | {proto} | {_fmt(f1_m)}±{_fmt(f1_s)} | {_fmt(bwt_m)} | {_fmt(mr_m)} |"
                )
                rows_csv.append({
                    "method": m, "imbalance_strategy": imb, "protocol": proto,
                    "macro_f1_mean": f1_m, "macro_f1_std": f1_s,
                    "bwt_mean": bwt_m, "misalignment_recall_mean": mr_m,
                    "n_runs": len(subset),
                })

    # Also include GDumb M=500 for comparison
    for proto in ["P2", "P3"]:
        subset = df[
            (df["method"] == "gdumb") &
            (df["protocol"] == proto) &
            (df["scenario"] == "S1") &
            (df["modality"] == "tabular") &
            (df["imbalance_strategy"] == "none") &
            (df["buffer_size"] == 500) &
            (df["epochs"] >= 15)
        ]
        if not subset.empty:
            f1_m, f1_s = _mean_std(subset["macro_f1"])
            bwt_m, _ = _mean_std(subset["bwt"])
            mr_m, _ = _mean_std(subset["misalignment_recall"])
            rows_md.append(
                f"| GDUMB M=500 | none | {proto} | {_fmt(f1_m)}±{_fmt(f1_s)} | {_fmt(bwt_m)} | {_fmt(mr_m)} |"
            )
            rows_csv.append({
                "method": "gdumb_500", "imbalance_strategy": "none", "protocol": proto,
                "macro_f1_mean": f1_m, "macro_f1_std": f1_s,
                "bwt_mean": bwt_m, "misalignment_recall_mean": mr_m,
                "n_runs": len(subset),
            })

    if not rows_csv:
        print("T4: No balanced bounds data yet. Run step2_balanced_bounds.yaml grid first.")
        return

    md_path = out_dir / "T4_balanced_upper_bounds.md"
    md_path.write_text(
        "# T4: Balanced Upper Bounds — Joint & Cumulative with Imbalance Strategies\n\n"
        "> Mean ± std over available folds × seeds. Requires Step 2 grids.\n\n"
        + "\n".join(rows_md), encoding="utf-8"
    )
    pd.DataFrame(rows_csv).to_csv(out_dir / "T4_balanced_upper_bounds.csv", index=False)
    print(f"  T4: {md_path}")


# ---------------------------------------------------------------------------
# T5: Imbalance Strategy Comparison (Step 5B)
# ---------------------------------------------------------------------------
def generate_T5_imbalance_comparison(df: pd.DataFrame, out_dir: Path):
    """Step 5B: Imbalance strategies ranked by P3 Macro-F1 for ER, GDumb, Cumulative."""
    target_methods = ["er", "gdumb", "cumulative"]
    strategies = ["none", "balanced_ce", "balanced_sampler", "balanced_both",
                  "class_weighted", "focal", "effective_number", "ldam",
                  "balanced_softmax", "smote"]

    rows_md = ["| Method | Imbalance Strategy | P2 Macro-F1 | P3 Macro-F1 | P3 Misal Rec |",
               "|:--|:--|--:|--:|--:|"]
    rows_csv = []

    for m in target_methods:
        for imb in strategies:
            for proto in ["P2", "P3"]:
                subset = df[
                    (df["method"] == m) &
                    (df["protocol"] == proto) &
                    (df["scenario"] == "S1") &
                    (df["modality"] == "tabular") &
                    (df["imbalance_strategy"] == imb) &
                    (df["epochs"] >= 15)
                ]
                if subset.empty:
                    continue
                f1_m, _ = _mean_std(subset["macro_f1"])
                mr_m, _ = _mean_std(subset["misalignment_recall"])
                rows_csv.append({
                    "method": m, "imbalance_strategy": imb, "protocol": proto,
                    "macro_f1_mean": f1_m, "misalignment_recall_mean": mr_m,
                    "n_runs": len(subset),
                })

    if not rows_csv:
        print("T5: No imbalance screening data. Run step5b grid first.")
        return

    # Build ranking table: pivot by strategy for each method, sort by P3 F1
    csv_df = pd.DataFrame(rows_csv)
    for m in target_methods:
        mdf = csv_df[csv_df["method"] == m]
        for imb in strategies:
            p2_row = mdf[(mdf["imbalance_strategy"] == imb) & (mdf["protocol"] == "P2")]
            p3_row = mdf[(mdf["imbalance_strategy"] == imb) & (mdf["protocol"] == "P3")]
            if p3_row.empty:
                continue
            rows_md.append(
                f"| {m.upper()} | {imb} | "
                f"{_fmt(p2_row['macro_f1_mean'].iloc[0]) if not p2_row.empty else '—'} | "
                f"{_fmt(p3_row['macro_f1_mean'].iloc[0])} | "
                f"{_fmt(p3_row['misalignment_recall_mean'].iloc[0])} |"
            )

    md_path = out_dir / "T5_imbalance_strategy_comparison.md"
    md_path.write_text(
        "# T5: Imbalance Strategy Comparison (Step 5B)\n\n"
        "> Strategies ranked by P3 Macro-F1. Requires step5b_imbalance_screening.yaml grid.\n\n"
        + "\n".join(rows_md), encoding="utf-8"
    )
    csv_df.to_csv(out_dir / "T5_imbalance_comparison.csv", index=False)
    print(f"  T5: {md_path}")


# ---------------------------------------------------------------------------
# T6: HP Tuning Impact
# ---------------------------------------------------------------------------
def generate_T6_tuning_impact(df: pd.DataFrame, out_dir: Path, tuning_dir: Path):
    """Compare default vs tuned configs for all methods."""
    rows_md = ["| Method | Default Macro-F1 | Tuned Macro-F1 | Δ | Val F1 (best trial) |",
               "|:--|--:|--:|--:|--:|"]
    rows_csv = []

    default_runs = df[
        (df["protocol"] == "P2") &
        (df["scenario"] == "S1") &
        (df["modality"] == "tabular") &
        (df["imbalance_strategy"] == "none") &
        (df["epochs"] >= 15) &
        (df["tuned"] == False)
    ]

    tuned_runs = df[
        (df["protocol"] == "P2") &
        (df["scenario"] == "S1") &
        (df["modality"] == "tabular") &
        (df["imbalance_strategy"] == "none") &
        (df["tuned"] == True)
    ] if "tuned" in df.columns else pd.DataFrame()

    for m in CANONICAL_METHOD_ORDER:
        def_g = default_runs[default_runs["method"] == m]
        tun_g = tuned_runs[tuned_runs["method"] == m] if not tuned_runs.empty else pd.DataFrame()

        def_f1, _ = _mean_std(def_g["macro_f1"]) if not def_g.empty else (float("nan"), float("nan"))
        tun_f1, _ = _mean_std(tun_g["macro_f1"]) if not tun_g.empty else (float("nan"), float("nan"))
        delta = tun_f1 - def_f1 if not (pd.isna(tun_f1) or pd.isna(def_f1)) else float("nan")

        # Read val_macro_f1 from tuning JSON
        val_f1 = float("nan")
        json_path = tuning_dir / f"{m}.json"
        if json_path.exists():
            try:
                with open(json_path) as jf:
                    td = json.load(jf)
                val_f1 = td.get("best_val_macro_f1", float("nan"))
            except Exception:
                pass

        rows_md.append(
            f"| {m.upper()} | {_fmt(def_f1)} | {_fmt(tun_f1)} | "
            f"{'+' if not pd.isna(delta) and delta > 0 else ''}{_fmt(delta)} | {_fmt(val_f1)} |"
        )
        rows_csv.append({
            "method": m,
            "default_macro_f1": def_f1,
            "tuned_macro_f1": tun_f1,
            "delta": delta,
            "best_val_macro_f1": val_f1,
        })

    md_path = out_dir / "T6_tuning_impact.md"
    md_path.write_text(
        "# T6: HP Tuning Impact — Default vs Tuned Configurations\n\n"
        "> Val F1 from P2 Fold 0, training pumps only. Test pumps never used in tuning.\n"
        "> Tuned runs require re-running grid with tuned=True configs (Step 3 follow-up).\n\n"
        + "\n".join(rows_md), encoding="utf-8"
    )
    pd.DataFrame(rows_csv).to_csv(out_dir / "T6_tuning_impact.csv", index=False)
    print(f"  T6: {md_path}")


# ---------------------------------------------------------------------------
# Main Entry
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Quick check only (no plots)")
    parser.add_argument("--no-aggregate", action="store_true", help="Skip re-aggregation, use existing parquet")
    args = parser.parse_args()

    results_dir = get_results_dir()
    agg_dir = results_dir / "aggregated"
    table_dir = agg_dir / "tables"
    tuning_dir = results_dir / "tuning"
    table_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("STEP 6: GENERATE ALL BENCHMARK REPORTS")
    print("=" * 70)

    # 1. Aggregate all runs
    if args.no_aggregate:
        parquet_path = agg_dir / "all_results_long.parquet"
        if parquet_path.exists():
            df = pd.read_parquet(parquet_path)
            print(f"Loaded existing parquet: {len(df)} rows")
        else:
            print("No parquet found, running aggregation...")
            df = aggregate_runs(results_dir)
    else:
        df = aggregate_runs(results_dir)

    if df.empty:
        print("ERROR: No results to report.")
        return

    # Normalize column names
    if "imbalance_strategy" not in df.columns and "imbalance" in df.columns:
        df["imbalance_strategy"] = df["imbalance"]
    if "fidelity_label" not in df.columns:
        df["fidelity_label"] = df.get("fidelity", "?")
    if "tuned" not in df.columns:
        df["tuned"] = False

    print(f"\nTotal runs in parquet: {len(df)}")
    print(f"Protocols: {sorted(df['protocol'].unique())}")
    print(f"Methods: {sorted(df['method'].unique())}")
    print(f"Imbalance strategies: {sorted(df['imbalance_strategy'].unique())}")

    # 2. Generate tables
    print("\n--- Generating Tables ---")
    generate_T1_main_table(df, table_dir)
    generate_T2_p3_lopo(df, table_dir)
    generate_T3_protocol_comparison(df, table_dir)
    generate_T4_balanced_bounds(df, table_dir)
    generate_T5_imbalance_comparison(df, table_dir)
    generate_T6_tuning_impact(df, table_dir, tuning_dir)

    if not args.smoke:
        # 3. Generate statistical reports
        print("\n--- Generating Statistical Reports ---")
        # Default-HP (Step 1) and tuned (Step 3) runs are reported separately, never pooled.
        # compute_benchmark_statistics does its own filtering and writes the .md/.json reports.
        for proto in ["P1", "P2", "P3"]:
            for tuned_flag in (False, True):
                tag = f"{proto}_tuned" if tuned_flag else proto
                try:
                    stats = compute_benchmark_statistics(df, protocol=proto, out_dir=agg_dir,
                                                         baseline_method="er", tuned=tuned_flag)
                    if stats:
                        print(f"  Statistical report: {agg_dir / f'statistical_significance_{tag}.md'}")
                except Exception as e:
                    print(f"  Warning: Stats for {tag} failed: {e}")
                    raise

        # 4. Generate figures
        print("\n--- Generating Figures ---")
        try:
            from src.continual.reporting.plots import (
                plot_r_matrix_heatmaps,
                plot_pareto_frontier,
                plot_buffer_scaling,
                plot_imbalance_mitigation,
                plot_modality_ablation,
            )
            fig_dir = agg_dir / "figures"
            fig_dir.mkdir(exist_ok=True)
            plot_r_matrix_heatmaps(df, fig_dir)
            plot_pareto_frontier(df, fig_dir)
            plot_buffer_scaling(df, fig_dir)
            plot_imbalance_mitigation(df, fig_dir)
            plot_modality_ablation(df, fig_dir)
            print(f"  Figures saved to: {fig_dir}")
        except Exception as e:
            print(f"  Warning: Figure generation failed: {e}")

    # 5. Summary
    print("\n" + "=" * 70)
    print("STEP 6 COMPLETE")
    print(f"Tables: {table_dir}")
    print(f"Stats:  {agg_dir}")
    print("=" * 70)

    # Print quick sanity numbers
    p3_joint = df[(df["method"] == "joint") & (df["protocol"] == "P3") & (df["imbalance_strategy"] == "none")]
    p3_er = df[(df["method"] == "er") & (df["protocol"] == "P3") & (df["imbalance_strategy"] == "none")]
    if not p3_joint.empty and not p3_er.empty:
        print(f"\nP3 sanity: Joint F1={p3_joint['macro_f1'].mean():.4f}, ER F1={p3_er['macro_f1'].mean():.4f}")
        print(f"Joint > ER: {p3_joint['macro_f1'].mean() > p3_er['macro_f1'].mean()} ✅" if p3_joint['macro_f1'].mean() > p3_er['macro_f1'].mean() else "FAILED ❌")


if __name__ == "__main__":
    main()
