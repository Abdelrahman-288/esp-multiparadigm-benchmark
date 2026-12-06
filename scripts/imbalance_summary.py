"""Step 5B summary: imbalance strategies for ER, GDumb, Cumulative on S1 (tuned, tabular, M=50), from saved runs only.

Per method and strategy: P3 pooled Macro-F1 (11 held-out pumps concatenated per seed, mean +/- std over seeds),
pooled Misalignment / Rubbing recall, classes never predicted, and P2 mean +/- std over folds x seeds.
Seeds 42 and 6546 only (the grid's seeds), so 'none' is compared on the same seeds as the other strategies.
Tests per method on the 11 P3 pump blocks: Friedman across strategies, paired Wilcoxon of each strategy vs 'none',
Holm-corrected within the method. The tuned HPs were chosen with imbalance 'none' (flagged in the output).

Output: results/aggregated/imbalance_summary.{md,csv}
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from robustness_summary import ms, paired, pooled  # noqa: E402
from src.continual.metrics.statistics import holm_correction  # noqa: E402
from src.continual.persistence.run_registry import counts_include_memory  # noqa: E402
from src.continual.reporting.aggregate import load_single_run  # noqa: E402

RES = ROOT / "results"
METHODS = ["er", "gdumb", "cumulative"]
SEEDS = [42, 6546]


def load(runs_dir):
    rows = [load_single_run(d) for d in sorted(runs_dir.iterdir()) if d.is_dir()]
    df = pd.DataFrame([r for r in rows if r is not None])
    keep = ((df.modality == "tabular") & (df.buffer_size == 50) & df.tuned & (df.epochs > 2)
            & (df.scenario == "S1") & df.method.isin(METHODS) & df.seed.isin(SEEDS) & df.protocol.isin(["P2", "P3"]))
    # ER runs of count-based strategies from before the 2026-12-05 fix (stage-only counts) are superseded.
    df = df.assign(imbalance_counts=df.get("imbalance_counts", "stage")).fillna({"imbalance_counts": "stage"})
    stale = [counts_include_memory(m, s) and c != "stage+memory"
             for m, s, c in zip(df.method, df.imbalance_strategy, df.imbalance_counts)]
    return df[keep & ~np.array(stale, dtype=bool)].copy()


def verdicts(g, col="imbalance_strategy", ref="none", what="strategies"):
    """Holm-Wilcoxon of each level of `col` vs `ref` on per-pump means; Friedman across levels."""
    blocks = g.pivot_table(index="fold_id", columns=col, values="macro_f1", aggfunc="mean")
    out = {s: "n/a" for s in blocks.columns}
    if ref in blocks:
        out[ref] = "reference"
        others = [s for s in blocks.columns if s != ref]
        res = {s: paired(blocks[s].dropna(), blocks[ref].dropna()) for s in others}
        ok = [s for s in others if not np.isnan(res[s][0])]
        adj = dict(zip(ok, holm_correction([res[s][0] for s in ok]))) if ok else {}
        for s in others:
            p, nnz = res[s]
            if np.isnan(p) and nnz == 0:
                out[s] = "identical"
            elif np.isnan(p):
                out[s] = f"LOW POWER ({nnz}/{len(blocks)})"
            elif adj[s] >= 0.05:
                out[s] = "not distinguishable"
            else:
                out[s] = "better" if blocks[s].mean() > blocks[ref].mean() else "worse"
    clean = blocks.dropna(axis=0, how="any")
    if clean.shape[1] >= 3 and clean.shape[0] >= 2:
        st, p = friedmanchisquare(*[clean[c].values for c in clean.columns])
        fr = f"Friedman over {clean.shape[0]} pump blocks x {clean.shape[1]} {what}: chi2 = {st:.2f}, p = {p:.2e}."
    else:
        fr = "Friedman: not enough complete blocks."
    return out, fr


def main(runs_dir: Path = None, out_dir: Path = None):
    runs_dir = runs_dir or RES / "runs"
    out_dir = out_dir or RES / "aggregated"
    df = load(runs_dir)
    lines = ["# Imbalance strategies (Step 5B): S1, tuned, tabular, M=50, seeds 42 and 6546", "",
             "Tuned HPs were chosen with imbalance 'none'; the other strategies reuse them (not re-tuned). "
             "+/- is the standard deviation over 2 seeds (P3) or folds x seeds (P2), not a CI. "
             "'better'/'worse' vs 'none' only when Holm p < 0.05 on the 11 P3 pump blocks. "
             "ER: class counts for weights/margins include the replay memory (it trains on stage + memory). "
             "GDumb: loss re-weighting is not applicable (it trains only on its class-balanced memory, after the "
             "last single-class stage, so weights are all 1); balanced_ce/effective_number equal 'none' by design. "
             "The balanced sampler acts on stage data only, so for ER/GDumb it only changes stage 0.", ""]
    rows = []
    for m in METHODS:
        g = df[df.method == m]
        p3 = g[g.protocol == "P3"]
        v, fr = verdicts(p3)
        lines += [f"## {m}", "", fr, "",
                  "| # | Strategy | P3 pooled Macro-F1 | Misalign. recall | Rubbing recall | P2 Macro-F1 | vs none "
                  "| Never predicts | seeds | P2 runs |",
                  "|--:|:--|--:|--:|--:|--:|:--|:--|--:|--:|"]
        mrows = []
        for s, gs in g.groupby("imbalance_strategy"):
            pl = pooled(gs[gs.protocol == "P3"], runs_dir, 11)
            never = sorted({c for x in pl.never for c in x}) if len(pl) else []
            p2 = gs[gs.protocol == "P2"].macro_f1
            mrows.append(dict(method=m, strategy=s, f1=pl.f1.mean() if len(pl) else np.nan,
                              f1_txt=ms(pl.f1) if len(pl) else "n/a", mis=ms(pl.mis) if len(pl) else "n/a",
                              rub=ms(pl.rub) if len(pl) else "n/a", p2=ms(p2), vs_none=v.get(s, "n/a"),
                              never=", ".join(never) if never else "-", seeds=len(pl), p2_runs=len(p2)))
        mrows.sort(key=lambda r: -np.nan_to_num(r["f1"], nan=-1))
        for i, r in enumerate(mrows, 1):
            lines.append(f"| {i} | {r['strategy']} | {r['f1_txt']} | {r['mis']} | {r['rub']} | {r['p2']} | "
                         f"{r['vs_none']} | {r['never']} | {r['seeds']} | {r['p2_runs']} |")
        lines.append("")
        rows += mrows
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "imbalance_summary.csv", index=False)
    (out_dir / "imbalance_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_dir / 'imbalance_summary.md'} ({len(df)} runs considered)")


if __name__ == "__main__":
    main()
