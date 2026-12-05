"""'Results so far' table for the tuned S1 benchmark, built only from saved runs.

Setting: scenario S1, tabular, imbalance 'none', M=50, tuned runs (Step 3), epochs > 2 (smoke runs excluded).

Per method:
  - fidelity label
  - P2 Macro-F1: mean +/- std over 4 folds x 5 seeds
  - P3 pooled-LOPO Macro-F1, Misalignment recall, Rubbing recall: predictions of the 11 held-out pumps pooled
    per seed (all 70 Misalignment samples), then mean +/- std over seeds
  - P3 forgetting and BWT: mean over runs
  - train time per run (s) and peak memory (MB): mean over P3 runs
Statistics on the 11 P3 pump blocks (per-block Macro-F1 averaged over seeds):
  - Friedman test across all methods
  - paired two-sided Wilcoxon of each method vs ER and vs DER++, Holm-corrected within each family
  - fewer than 6 non-tied blocks -> LOW POWER, no p-value

Outputs: results/aggregated/results_so_far.{csv,md}
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.continual.reporting.aggregate import load_single_run  # noqa: E402
from src.continual.metrics.statistics import compute_pooled_lopo_metrics, holm_correction  # noqa: E402

RES = ROOT / "results"


CLASS_SHORT = ["Normal", "Unbalance", "FaultySensor", "Rubbing", "Misalignment"]


def load_s1():
    """Returns (tuned runs, default runs) for S1 / tabular / imbalance none / M=50 on P2 and P3."""
    rows = [load_single_run(d) for d in sorted((RES / "runs").iterdir()) if d.is_dir()]
    df = pd.DataFrame([r for r in rows if r is not None])
    base = ((df.scenario == "S1") & (df.modality == "tabular") & (df.imbalance_strategy == "none")
            & (df.buffer_size == 50) & (df.protocol.isin(["P2", "P3"])))
    tuned = df[base & df.tuned & (df.epochs > 2)].copy()       # epochs <= 2 are smoke runs
    default = df[base & ~df.tuned & (df.epochs == 15)].copy()  # Step 1 default-HP runs
    return tuned, default


def never_predicted(p3_runs: pd.DataFrame):
    """Classes that never appear in y_pred over all pooled P3 predictions (all pumps, all seeds)."""
    if p3_runs.empty:
        return None
    seen = np.zeros(5, dtype=bool)
    for rid in p3_runs.run_id:
        y_pred = np.load(RES / "runs" / rid / "predictions.npz")["y_pred"]
        seen[np.unique(y_pred).astype(int)] = True
    return [CLASS_SHORT[c] for c in range(5) if not seen[c]]


def learns_all_label(missing):
    if missing is None:
        return "n/a"
    return "yes" if not missing else "NO: never predicts " + ", ".join(missing)


def paired_test(a: pd.Series, b: pd.Series):
    """Wilcoxon on common blocks. Returns (p or NaN, number of non-tied blocks)."""
    common = a.index.intersection(b.index)
    diffs = (a[common] - b[common]).values
    n_nonzero = int(np.sum(np.abs(diffs) > 1e-12))
    if n_nonzero < 6:
        return np.nan, n_nonzero
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(wilcoxon(a[common].values, b[common].values, zero_method="wilcox").pvalue), n_nonzero


def main():
    df, dflt = load_s1()
    p2, p3 = df[df.protocol == "P2"], df[df.protocol == "P3"]
    pooled = compute_pooled_lopo_metrics(p3, results_dir=RES)
    pooled = pooled[pooled.n_folds_pooled == 11]  # only seeds with all 11 pumps
    d_p3 = dflt[dflt.protocol == "P3"]
    d_pooled = compute_pooled_lopo_metrics(d_p3, results_dir=RES) if len(d_p3) else pd.DataFrame()
    if len(d_pooled):
        d_pooled = d_pooled[d_pooled.n_folds_pooled == 11]

    blocks = p3.pivot_table(index="fold_id", columns="method", values="macro_f1", aggfunc="mean")

    rows = []
    for m in sorted(df.method.unique()):
        g2, g3, gp = p2[p2.method == m], p3[p3.method == m], pooled[pooled.method == m]
        dg3 = d_p3[d_p3.method == m]
        dgp = d_pooled[d_pooled.method == m] if len(d_pooled) else pd.DataFrame(columns=["pooled_macro_f1"])
        rows.append({
            "learns_all_tuned": learns_all_label(never_predicted(g3)),
            "learns_all_default": learns_all_label(never_predicted(dg3)),
            "default_P3_pooled_f1_mean": dgp.pooled_macro_f1.mean() if len(dgp) else np.nan,
            "default_P3_pooled_f1_std": dgp.pooled_macro_f1.std(ddof=0) if len(dgp) else np.nan,
            "method": m,
            "fidelity": g3.fidelity.iloc[0] if len(g3) else (g2.fidelity.iloc[0] if len(g2) else "?"),
            "P2_f1_mean": g2.macro_f1.mean(), "P2_f1_std": g2.macro_f1.std(ddof=0), "P2_runs": len(g2),
            "P3_pooled_f1_mean": gp.pooled_macro_f1.mean(), "P3_pooled_f1_std": gp.pooled_macro_f1.std(ddof=0),
            "P3_mis_recall_mean": gp.pooled_misalignment_recall.mean(),
            "P3_mis_recall_std": gp.pooled_misalignment_recall.std(ddof=0),
            "P3_rub_recall_mean": gp.pooled_rubbing_recall.mean(),
            "P3_rub_recall_std": gp.pooled_rubbing_recall.std(ddof=0),
            "P3_pooled_seeds": len(gp), "P3_runs": len(g3),
            "P3_forgetting": g3.forgetting.mean(), "P3_bwt": g3.bwt.mean(),
            "train_time_s": g3.train_time_sec.mean(), "peak_mem_mb": g3.peak_memory_mb.mean(),
            "latency_ms": g3.inference_latency_ms.mean(),
        })
    out = pd.DataFrame(rows)

    # Paired tests vs the two replay references
    for ref, tag in (("er", "vs_ER"), ("der_plus", "vs_DERpp")):
        pvals, nnz = [], []
        for m in out.method:
            if m == ref or ref not in blocks or m not in blocks:
                pvals.append(np.nan); nnz.append(np.nan); continue
            p, n = paired_test(blocks[m].dropna(), blocks[ref].dropna())
            pvals.append(p); nnz.append(n)
        ok = [i for i, p in enumerate(pvals) if not np.isnan(p)]
        holm = np.full(len(pvals), np.nan)
        for i, adj in zip(ok, holm_correction([pvals[i] for i in ok])):
            holm[i] = adj
        out[f"{tag}_holm_p"], out[f"{tag}_blocks_differ"] = holm, nnz

        def verdict(i, ref=ref, tag=tag):
            m = out.method.iloc[i]
            if m == ref:
                return "reference"
            n = out[f"{tag}_blocks_differ"].iloc[i]
            if np.isnan(n):
                return "n/a"
            if n < 6:
                return f"LOW POWER ({int(n)}/11)"
            hp = out[f"{tag}_holm_p"].iloc[i]
            if hp >= 0.05:
                return "not distinguishable"
            better = blocks[m].mean() > blocks[ref].mean()
            return "better" if better else "worse"
        out[f"{tag}"] = [verdict(i) for i in range(len(out))]

    clean = blocks.dropna(axis=0, how="any")
    fr_stat, fr_p = friedmanchisquare(*[clean[c].values for c in clean.columns])

    out = out.sort_values("P3_pooled_f1_mean", ascending=False).reset_index(drop=True)
    agg = RES / "aggregated"
    agg.mkdir(parents=True, exist_ok=True)
    out.to_csv(agg / "results_so_far.csv", index=False)

    def ms(m, s, d=3):
        return "n/a" if pd.isna(m) else f"{m:.{d}f} +/- {s:.{d}f}"

    def num(x, fmt):
        return "n/a" if pd.isna(x) else format(x, fmt)

    lines = [
        "# Results so far: tuned S1 benchmark (tabular, imbalance none, M=50)", "",
        f"Friedman over {clean.shape[0]} P3 pump blocks x {clean.shape[1]} methods: chi2 = {fr_stat:.2f}, p = {fr_p:.2e}.", "",
        "P3 columns pool the predictions of the 11 held-out pumps per seed (6,032 test samples, 70 Misalignment), "
        "then mean +/- std over seeds. P2 = mean +/- std over folds x seeds. Forgetting/BWT, time and memory are "
        "per-run means on P3. Tests: paired Wilcoxon on the 11 P3 pump blocks, Holm-corrected within each column.", "",
        "| # | Method | Fidelity | P3 pooled Macro-F1 | P2 Macro-F1 | Misalign. recall | Rubbing recall "
        "| Forgetting | BWT | Time/run (s) | Peak mem (MB) | Latency (ms/sample) | vs ER | vs DER++ | seeds |",
        "|--:|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|:--|:--|--:|",
    ]
    for i, r in out.iterrows():
        lines.append(
            f"| {i + 1} | {r.method} | {r.fidelity} | {ms(r.P3_pooled_f1_mean, r.P3_pooled_f1_std)} | "
            f"{ms(r.P2_f1_mean, r.P2_f1_std)} | {ms(r.P3_mis_recall_mean, r.P3_mis_recall_std)} | "
            f"{ms(r.P3_rub_recall_mean, r.P3_rub_recall_std)} | {num(r.P3_forgetting, '.3f')} | "
            f"{num(r.P3_bwt, '+.3f')} | {num(r.train_time_s, '.1f')} | {num(r.peak_mem_mb, '.0f')} | {num(r.latency_ms, '.2f')} | "
            f"{r.vs_ER} | {r.vs_DERpp} | {int(r.P3_pooled_seeds)} |")
    lines += ["", "+/- is the standard deviation, not a confidence interval. 'better'/'worse' only when Holm p < 0.05."]

    # Flag table: does the method ever predict every class? (tuned = primary, default = secondary)
    n_no = int(sum(not str(v).startswith("yes") for v in out.learns_all_tuned))
    lines += [
        "", "## Does the method learn every class?", "",
        "Tuned settings are the primary result (pre-registered: chosen on training-pump validation only). "
        "The tuning score rewards keeping the 3 Stage-0 classes and never learning the single-class stages, so a "
        "method is flagged when a class never appears in its predictions over all 11 held-out pumps and all seeds. "
        f"Flagged with tuned settings: {n_no} of {len(out)} methods. Default-HP results (lr 0.003, 15 epochs) are "
        "shown as a secondary reference only.", "",
        "| # | Method | Tuned: learns all classes? | Tuned P3 pooled Macro-F1 | Default P3 pooled Macro-F1 "
        "| Default: learns all classes? |",
        "|--:|:--|:--|--:|--:|:--|",
    ]
    for i, r in out.iterrows():
        lines.append(f"| {i + 1} | {r.method} | {r.learns_all_tuned} | {ms(r.P3_pooled_f1_mean, r.P3_pooled_f1_std)} | "
                     f"{ms(r.default_P3_pooled_f1_mean, r.default_P3_pooled_f1_std)} | {r.learns_all_default} |")
    (agg / "results_so_far.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {agg / 'results_so_far.md'} ({len(out)} methods, {len(df)} tuned runs, {len(dflt)} default runs)")


if __name__ == "__main__":
    main()
