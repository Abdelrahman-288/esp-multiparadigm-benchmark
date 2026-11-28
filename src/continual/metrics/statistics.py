"""Statistical Significance, Pump-Level Bootstrap CIs, and LOPO Pooling.

Implements:
1. Non-parametric bootstrap 95% CIs resampled over independent pump/fold blocks (never rows).
2. Pooled P3 (LOPO) evaluation across all 11 held-out pumps (all 70 Misalignment samples).
3. Paired Wilcoxon signed-rank tests with Holm-Bonferroni correction.
4. Friedman omnibus test across all methods with explicit block counts and low-power warnings.
"""
import json
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd
from scipy import stats

from src.continual.utils.paths import get_results_dir
from src.continual.metrics.classification import compute_classification_metrics


def bootstrap_ci(
    data: np.ndarray,
    num_bootstraps: int = 2000,
    ci: float = 0.95,
    seed: int = 42
) -> Tuple[float, float, float, float]:
    """Computes mean, std, and non-parametric bootstrap 95% CI (low, high) over independent units."""
    clean_data = np.asarray(data, dtype=np.float64)
    clean_data = clean_data[~np.isnan(clean_data)]

    if len(clean_data) == 0:
        return np.nan, np.nan, np.nan, np.nan
    if len(clean_data) == 1:
        val = float(clean_data[0])
        return val, 0.0, val, val

    rng = np.random.default_rng(seed)
    boot_means = np.empty(num_bootstraps, dtype=np.float64)
    n = len(clean_data)
    for i in range(num_bootstraps):
        sample = rng.choice(clean_data, size=n, replace=True)
        boot_means[i] = np.mean(sample)

    alpha = (1.0 - ci) / 2.0
    low = float(np.percentile(boot_means, 100 * alpha))
    high = float(np.percentile(boot_means, 100 * (1.0 - alpha)))
    mean_val = float(np.mean(clean_data))
    std_val = float(np.std(clean_data, ddof=1))

    return mean_val, std_val, low, high


def pump_bootstrap_ci(
    df_method: pd.DataFrame,
    metric_col: str,
    block_col: str = "fold_id",
    num_bootstraps: int = 2000,
    ci: float = 0.95,
    seed: int = 42
) -> Tuple[float, float, float, float, int]:
    """Aggregates seeds within each pump/fold block first, then bootstraps across blocks."""
    if df_method.empty or metric_col not in df_method.columns:
        return np.nan, np.nan, np.nan, np.nan, 0

    block_means = df_method.groupby(block_col)[metric_col].mean().dropna().values
    n_blocks = len(block_means)
    mean_val, std_val, low, high = bootstrap_ci(block_means, num_bootstraps=num_bootstraps, ci=ci, seed=seed)
    return mean_val, std_val, low, high, n_blocks


def run_wilcoxon_test(
    scores_a: np.ndarray,
    scores_b: np.ndarray
) -> Tuple[float, float, int]:
    """Computes paired Wilcoxon signed-rank test between paired block scores."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)

    mask = (~np.isnan(a)) & (~np.isnan(b))
    diff = a[mask] - b[mask]
    n_pairs = len(diff)

    if n_pairs < 2 or np.all(diff == 0):
        return 0.0, 1.0, n_pairs

    try:
        stat, pval = stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
        return float(stat), float(pval), n_pairs
    except Exception:
        return 0.0, 1.0, n_pairs


def holm_correction(p_values: List[float]) -> List[float]:
    """Applies Holm-Bonferroni step-down correction to a list of p-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    corrected = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, pval) in enumerate(indexed):
        adj = min(1.0, pval * (m - rank))
        running_max = max(running_max, adj)
        corrected[orig_idx] = running_max
    return corrected


def run_friedman_test(pivot_df: pd.DataFrame) -> Tuple[float, float, int, int]:
    """Runs Friedman chi-square test on a (blocks x methods) matrix."""
    clean = pivot_df.dropna(axis=0, how="any")
    n_blocks, n_methods = clean.shape
    if n_blocks < 2 or n_methods < 3:
        return np.nan, 1.0, n_blocks, n_methods
    try:
        args = [clean[col].values for col in clean.columns]
        stat, pval = stats.friedmanchisquare(*args)
        return float(stat), float(pval), n_blocks, n_methods
    except Exception:
        return np.nan, 1.0, n_blocks, n_methods


def compute_pooled_lopo_metrics(
    df: pd.DataFrame,
    results_dir: Optional[Path] = None
) -> pd.DataFrame:
    """Pools test predictions across all 11 P3 (LOPO) folds per (method, seed).

    Computes exact per-class recall over all 6,032 samples (including all 70 Misalignment samples).
    """
    if results_dir is None:
        results_dir = get_results_dir()
    runs_dir = results_dir / "runs"

    p3_df = df[(df["protocol"] == "P3") & (df["imbalance_strategy"] == "none")].copy()
    if p3_df.empty:
        return pd.DataFrame()

    pooled_rows = []
    for (method, seed, modality, buffer_size, tuned), grp in p3_df.groupby(
        ["method", "seed", "modality", "buffer_size", "tuned"]
    ):
        y_trues, y_preds = [], []
        folds_found = []
        for _, r in grp.iterrows():
            pred_file = runs_dir / r["run_id"] / "predictions.npz"
            if pred_file.exists():
                data = np.load(pred_file)
                y_trues.append(data["y_true"])
                y_preds.append(data["y_pred"])
                folds_found.append(int(r["fold_id"]))

        if len(y_trues) == 0:
            continue

        y_true_all = np.concatenate(y_trues)
        y_pred_all = np.concatenate(y_preds)
        met = compute_classification_metrics(y_true_all, y_pred_all, all_classes=list(range(5)))

        pooled_rows.append({
            "method": method,
            "seed": seed,
            "modality": modality,
            "buffer_size": buffer_size,
            "tuned": tuned,
            "n_folds_pooled": len(set(folds_found)),
            "n_total_samples": int(len(y_true_all)),
            "pooled_macro_f1": met["macro_f1"],
            "pooled_raw_accuracy": met["raw_accuracy"],
            "pooled_balanced_accuracy": met["balanced_accuracy"],
            "pooled_misalignment_recall": met["misalignment_recall"],
            "pooled_rubbing_recall": met["rubbing_recall"],
            "n_test_per_class": json.dumps(met["n_test_per_class"])
        })

    return pd.DataFrame(pooled_rows)


def compute_benchmark_statistics(
    df: pd.DataFrame,
    protocol: str = "P2",
    out_dir: Optional[Path] = None,
    baseline_method: str = "er",
    tuned: bool = False
) -> Dict[str, Any]:
    """Computes pump/fold-block bootstrap 95% CIs, Friedman test, and Holm-corrected Wilcoxon vs the baseline.

    tuned=False uses the default-HP runs (Step 1, 15 epochs); tuned=True uses the Step-3 tuned runs.
    The two are never mixed. Smoke runs (epochs <= 2) and non-M=50 buffers (e.g. GDumb M=500) are excluded.
    """
    if out_dir is None:
        out_dir = get_results_dir() / "aggregated"
    out_dir.mkdir(parents=True, exist_ok=True)

    tuned_col = df["tuned"].astype(bool) if "tuned" in df.columns else pd.Series(False, index=df.index)
    sub = df[
        (df["protocol"] == protocol) &
        (df["scenario"] == "S1") &
        (df["modality"] == "tabular") &
        (df["imbalance_strategy"] == "none") &
        (df["buffer_size"] == 50) &
        (tuned_col == tuned) &
        ((df["epochs"] > 2) if tuned else (df["epochs"] == 15))
    ].copy()
    suffix = f"{protocol}_tuned" if tuned else protocol

    if sub.empty:
        return {}

    # Aggregate over seeds per (method, fold_id) so independent pump/fold blocks are the statistical unit
    block_pivot = sub.pivot_table(index="fold_id", columns="method", values="macro_f1", aggfunc="mean")
    friedman_stat, friedman_p, n_blocks, n_methods = run_friedman_test(block_pivot)

    methods = sorted(sub["method"].unique())
    ref_blocks = block_pivot[baseline_method].values if baseline_method in block_pivot.columns else np.array([])

    raw_pvals = []
    pair_methods = []
    pair_stats = []
    for m in methods:
        if m == baseline_method or baseline_method not in block_pivot.columns:
            continue
        stat, pval, n_p = run_wilcoxon_test(block_pivot[m].values, ref_blocks)
        raw_pvals.append(pval)
        pair_methods.append(m)
        pair_stats.append((stat, pval, n_p))

    holm_pvals = holm_correction(raw_pvals)
    holm_map = {m: adj for m, adj in zip(pair_methods, holm_pvals)}
    raw_p_map = {m: p for m, (_, p, _) in zip(pair_methods, pair_stats)}

    report: Dict[str, Any] = {
        "protocol": protocol,
        "n_independent_blocks": int(n_blocks),
        "low_power_warning": bool(n_blocks < 6),
        "friedman": {"chi2": friedman_stat, "p_value": friedman_p, "n_blocks": int(n_blocks), "n_methods": int(n_methods)},
        "methods": {}
    }

    summary_rows = []
    for m in methods:
        m_df = sub[sub["method"] == m]
        f1_mean, f1_std, f1_low, f1_high, nb = pump_bootstrap_ci(m_df, "macro_f1", block_col="fold_id")
        bwt_mean, bwt_std, bwt_low, bwt_high, _ = pump_bootstrap_ci(m_df, "bwt", block_col="fold_id")
        mis_mean, mis_std, mis_low, mis_high, nb_mis = pump_bootstrap_ci(m_df, "misalignment_recall", block_col="fold_id")

        raw_p = raw_p_map.get(m, 1.0)
        adj_p = holm_map.get(m, 1.0)
        status = "Reference" if m == baseline_method else ("Significant (Holm p<0.05)" if adj_p < 0.05 else "not distinguishable")

        report["methods"][m] = {
            "n_blocks": int(nb),
            "n_misalignment_blocks": int(nb_mis),
            "macro_f1": {"mean": f1_mean, "std": f1_std, "ci95": [f1_low, f1_high]},
            "bwt": {"mean": bwt_mean, "std": bwt_std, "ci95": [bwt_low, bwt_high]},
            "misalignment_recall": {"mean": mis_mean, "std": mis_std, "ci95": [mis_low, mis_high]},
            "wilcoxon_p_raw": raw_p,
            "wilcoxon_p_holm": adj_p,
            "comparison_vs_er": status
        }

        summary_rows.append({
            "Method": m.upper().replace("_", "-"),
            "Blocks (N)": int(nb),
            "Macro-F1 (mean ± std [95% CI])": f"{f1_mean:.4f} ± {f1_std:.4f} [{f1_low:.4f}, {f1_high:.4f}]",
            "BWT (95% CI)": f"{bwt_mean:.4f} [{bwt_low:.4f}, {bwt_high:.4f}]",
            "Misalign Rec (95% CI, n_blk)": f"{mis_mean:.4f} [{mis_low:.4f}, {mis_high:.4f}] ({nb_mis})",
            "Holm p vs ER": f"{adj_p:.4f}",
            "Conclusion vs ER": status
        })

    with open(out_dir / f"statistical_significance_{suffix}.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    summary_df = pd.DataFrame(summary_rows)
    power_note = f"> **Statistical Power Note:** Block count $N = {n_blocks}$ ({f'LOW POWER: minimum possible two-sided Wilcoxon p-value with N={n_blocks} is {2 / 2 ** n_blocks:.4f}' if n_blocks < 6 else 'adequate block count for non-parametric testing'}).\n\n"
    md_content = (
        f"# Statistical Significance & Pump-Block Bootstrap 95% CIs ({protocol}, {'tuned' if tuned else 'default'} HPs)\n\n"
        f"- **Friedman Omnibus Test:** $\\chi^2 = {friedman_stat:.4f}$, $p = {friedman_p:.4f}$ ($N={n_blocks}$ blocks, $k={n_methods}$ methods)\n\n"
        + power_note
        + summary_df.to_markdown(index=False) + "\n"
    )
    with open(out_dir / f"statistical_significance_{suffix}.md", "w", encoding="utf-8") as f:
        f.write(md_content)

    # Keep canonical filename updated for P2
    if protocol == "P2" and not tuned:
        with open(out_dir / "statistical_significance.md", "w", encoding="utf-8") as f:
            f.write(md_content)
        with open(out_dir / "statistical_significance.json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    print(f"Saved statistical report to {out_dir / f'statistical_significance_{suffix}.md'}")
    return report


if __name__ == "__main__":
    from src.continual.reporting.aggregate import aggregate_runs
    df = aggregate_runs()
    for proto in ["P2", "P3"]:
        for tuned_flag in (False, True):
            compute_benchmark_statistics(df, protocol=proto, tuned=tuned_flag)
