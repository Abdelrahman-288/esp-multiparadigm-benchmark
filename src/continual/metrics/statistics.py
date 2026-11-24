"""Statistical Significance and Confidence Intervals for Continual Learning.

Implements non-parametric bootstrap estimation (95% CI) and Wilcoxon
signed-rank tests comparing methods against the reference ER baseline.
"""
import json
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd
from scipy import stats

from src.continual.utils.paths import get_results_dir


def bootstrap_ci(
    data: np.ndarray,
    num_bootstraps: int = 1000,
    ci: float = 0.95,
    seed: int = 42
) -> Tuple[float, float, float]:
    """Computes mean and non-parametric bootstrap confidence interval (low, high)."""
    clean_data = np.asarray(data)
    clean_data = clean_data[~np.isnan(clean_data)]

    if len(clean_data) == 0:
        return np.nan, np.nan, np.nan
    if len(clean_data) == 1:
        val = float(clean_data[0])
        return val, val, val

    rng = np.random.default_rng(seed)
    boot_means = []
    n = len(clean_data)
    for _ in range(num_bootstraps):
        sample = rng.choice(clean_data, size=n, replace=True)
        boot_means.append(np.mean(sample))

    alpha = (1.0 - ci) / 2.0
    low = float(np.percentile(boot_means, 100 * alpha))
    high = float(np.percentile(boot_means, 100 * (1.0 - alpha)))
    mean_val = float(np.mean(clean_data))

    return mean_val, low, high


def run_wilcoxon_test(
    scores_a: List[float],
    scores_b: List[float]
) -> Tuple[float, float]:
    """Computes Wilcoxon signed-rank test statistic and p-value between paired scores."""
    a = np.asarray(scores_a)
    b = np.asarray(scores_b)

    mask = (~np.isnan(a)) & (~np.isnan(b))
    diff = a[mask] - b[mask]

    # If all differences are zero or length is too small
    if len(diff) < 3 or np.all(diff == 0):
        return 0.0, 1.0

    try:
        stat, pval = stats.wilcoxon(diff, alternative="two-sided")
        return float(stat), float(pval)
    except Exception:
        # Fallback to paired t-test
        t_stat, pval = stats.ttest_rel(a[mask], b[mask])
        return float(t_stat), float(pval)


def compute_benchmark_statistics(df: pd.DataFrame, out_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Computes full statistical comparison against Reference ER."""
    if out_dir is None:
        out_dir = get_results_dir() / "aggregated"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Filter for standard tabular P2 S1 runs
    sub = df[
        (df["protocol"] == "P2") &
        (df["scenario"] == "S1") &
        (df["modality"] == "tabular") &
        (df["imbalance_strategy"] == "none")
    ].copy()

    methods = sub["method"].unique()
    report: Dict[str, Any] = {}

    ref_f1 = sub[sub["method"] == "er"]["macro_f1"].dropna().values

    summary_rows = []
    for m in methods:
        m_df = sub[sub["method"] == m]
        f1_vals = m_df["macro_f1"].dropna().values
        bwt_vals = m_df["bwt"].dropna().values
        mis_vals = m_df["misalignment_recall"].dropna().values

        f1_mean, f1_low, f1_high = bootstrap_ci(f1_vals)
        bwt_mean, bwt_low, bwt_high = bootstrap_ci(bwt_vals)
        mis_mean, mis_low, mis_high = bootstrap_ci(mis_vals)

        p_val = 1.0
        if len(ref_f1) > 0 and len(f1_vals) > 0 and m != "er":
            # Compare distributions
            _, p_val = run_wilcoxon_test(f1_vals, ref_f1[:len(f1_vals)])

        sig = "Yes (*)" if p_val < 0.05 else "No"

        report[m] = {
            "macro_f1": {"mean": f1_mean, "ci95": [f1_low, f1_high]},
            "bwt": {"mean": bwt_mean, "ci95": [bwt_low, bwt_high]},
            "misalignment_recall": {"mean": mis_mean, "ci95": [mis_low, mis_high]},
            "p_value_vs_er": p_val,
            "statistically_significant": (p_val < 0.05)
        }

        summary_rows.append({
            "Method": m.upper().replace("_", "-"),
            "Macro-F1 (95% CI)": f"{f1_mean:.4f} [{f1_low:.4f}, {f1_high:.4f}]",
            "BWT (95% CI)": f"{bwt_mean:.4f} [{bwt_low:.4f}, {bwt_high:.4f}]",
            "Misalignment Rec (95% CI)": f"{mis_mean:.4f} [{mis_low:.4f}, {mis_high:.4f}]",
            "p-val vs ER": f"{p_val:.4f}",
            "Sig (p<0.05)": sig
        })

    # Save to JSON
    with open(out_dir / "statistical_significance.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Save Markdown report
    summary_df = pd.DataFrame(summary_rows)
    md_content = "# Statistical Significance & Bootstrap 95% Confidence Intervals\n\n"
    md_content += summary_df.to_markdown(index=False) + "\n"
    with open(out_dir / "statistical_significance.md", "w", encoding="utf-8") as f:
        f.write(md_content)

    print(f"Saved statistical report to {out_dir / 'statistical_significance.md'}")
    return report


if __name__ == "__main__":
    from src.continual.reporting.aggregate import aggregate_runs
    df = aggregate_runs()
    compute_benchmark_statistics(df)
