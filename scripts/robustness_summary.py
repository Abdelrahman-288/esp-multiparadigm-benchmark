"""Step 5/6 summary of every setting outside S1-P2/P3, built only from saved runs.

Setting filter (same as results_so_far.py): tabular, imbalance 'none', M=50, tuned runs, epochs > 2 (smoke excluded).

Sections:
  P1 (leaky reference), P4, P5_25pct      S1; mean +/- std of per-run Macro-F1 over folds x seeds
  S2 (5 class orders)                       P2; mean per order + mean over orders
  S3 domain-incremental                     P2 per-run; P3 pooled over the 11 pumps per seed
  S5 streaming, P7 few-shot adaptation      P3 folds; pooled over the 11 pumps per seed
Pooled = predictions of all held-out pumps of one seed concatenated, Macro-F1 over classes present, then mean +/- std
over seeds (only seeds with all 11 pumps). Absent classes are never scored (NaN, not 0).
Statistics only where there are 11 pump blocks (S3-P3, S5, P7): Friedman across methods, paired Wilcoxon vs ER on
per-pump means over seeds, Holm-corrected; < 6 non-tied blocks -> LOW POWER. Settings with 4-5 folds get no tests
(N < 6 -> LOW POWER by rule).

Outputs: results/aggregated/robustness_summary.{md,csv}
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.continual.reporting.aggregate import load_single_run  # noqa: E402
from src.continual.metrics.statistics import holm_correction  # noqa: E402

RES = ROOT / "results"
CLASS = ["Normal", "Unbalance", "FaultySensor", "Rubbing", "Misalignment"]
S2_ORDERS = ["S2_misalignment_first", "S2_single_class_5stages", "S2_rubbing_first", "S2_unbalance_first", "S2_inverted"]


def load(runs_dir=None):
    runs_dir = runs_dir or RES / "runs"
    rows = [load_single_run(d) for d in sorted(runs_dir.iterdir()) if d.is_dir()]
    df = pd.DataFrame([r for r in rows if r is not None])
    keep = ((df.modality == "tabular") & (df.imbalance_strategy == "none") & (df.buffer_size == 50)
            & df.tuned & (df.epochs > 2))
    return df[keep].copy()


def pooled(g: pd.DataFrame, runs_dir: Path, n_blocks: int) -> pd.DataFrame:
    """Per seed: concatenate predictions of all folds; keep seeds that have all n_blocks folds."""
    out = []
    for seed, s in g.groupby("seed"):
        if s.fold_id.nunique() < n_blocks:
            continue
        yt, yp = [], []
        for rid in s.run_id:
            z = np.load(runs_dir / rid / "predictions.npz")
            yt.append(z["y_true"]), yp.append(z["y_pred"])
        yt, yp = np.concatenate(yt), np.concatenate(yp)
        present = sorted(set(yt.tolist()))
        rec = {c: float(np.mean(yp[yt == c] == c)) if c in present else np.nan for c in range(5)}
        out.append({"seed": seed, "f1": f1_score(yt, yp, labels=present, average="macro", zero_division=0),
                    "mis": rec[4], "rub": rec[3], "never": [CLASS[c] for c in present if not np.any(yp == c)]})
    return pd.DataFrame(out)


def paired(a: pd.Series, b: pd.Series):
    common = a.index.intersection(b.index)
    d = (a[common] - b[common]).values
    nnz = int(np.sum(np.abs(d) > 1e-12))
    if nnz < 6:
        return np.nan, nnz
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(wilcoxon(a[common].values, b[common].values, zero_method="wilcox").pvalue), nnz


def tests(g: pd.DataFrame):
    """Friedman + Holm-Wilcoxon vs ER on per-fold means over seeds. Returns (verdict per method, friedman text)."""
    blocks = g.pivot_table(index="fold_id", columns="method", values="macro_f1", aggfunc="mean")
    verdict = {m: "n/a" for m in blocks.columns}
    if "er" in blocks:
        verdict["er"] = "reference"
        others = [m for m in blocks.columns if m != "er"]
        res = {m: paired(blocks[m].dropna(), blocks["er"].dropna()) for m in others}
        ok = [m for m in others if not np.isnan(res[m][0])]
        adj = dict(zip(ok, holm_correction([res[m][0] for m in ok]))) if ok else {}
        for m in others:
            p, nnz = res[m]
            if np.isnan(p):
                verdict[m] = f"LOW POWER ({nnz}/{len(blocks)})"
            elif adj[m] >= 0.05:
                verdict[m] = "not distinguishable"
            else:
                verdict[m] = "better" if blocks[m].mean() > blocks["er"].mean() else "worse"
    clean = blocks.dropna(axis=0, how="any")
    if clean.shape[1] >= 3 and clean.shape[0] >= 2:
        st, p = friedmanchisquare(*[clean[c].values for c in clean.columns])
        fr = f"Friedman over {clean.shape[0]} pump blocks x {clean.shape[1]} methods: chi2 = {st:.2f}, p = {p:.2e}."
    else:
        fr = "Friedman: not enough complete blocks."
    return verdict, fr


def ms(s: pd.Series, d=3):
    s = s.dropna()
    return "n/a" if s.empty else f"{s.mean():.{d}f} +/- {s.std(ddof=0):.{d}f}"


def fold_section(df, title, protocol, note):
    g = df[(df.scenario == "S1") & (df.protocol == protocol)]
    lines = [f"## {title}", "", note, "",
             "| # | Method | Fidelity | Macro-F1 | Misalign. recall | Rubbing recall | Forgetting | runs |",
             "|--:|:--|:--|--:|--:|--:|--:|--:|"]
    rows = []
    for m, s in g.groupby("method"):
        rows.append(dict(setting=protocol, method=m, fidelity=s.fidelity.iloc[0], f1=s.macro_f1.mean(),
                         f1_txt=ms(s.macro_f1), mis=ms(s.misalignment_recall), rub=ms(s.rubbing_recall),
                         forg=s.forgetting.mean(), runs=len(s)))
    rows.sort(key=lambda r: -r["f1"])
    for i, r in enumerate(rows, 1):
        lines.append(f"| {i} | {r['method']} | {r['fidelity']} | {r['f1_txt']} | {r['mis']} | {r['rub']} | "
                     f"{r['forg']:.3f} | {r['runs']} |")
    lines += ["", f"No significance tests: {g.fold_id.nunique()} folds < 6 blocks -> LOW POWER.", ""]
    return lines, rows


def pooled_section(df, title, scenario, protocol, note, runs_dir, p7=False):
    g = df[(df.scenario == scenario) & (df.protocol == protocol)]
    verdict, fr = tests(g)
    head = "| # | Method | Fidelity | Pooled Macro-F1 | Misalign. recall | Rubbing recall | Forgetting "
    head += "| Pre-adapt F1 (per run) | Gain (per run) " if p7 else ""
    head += "| vs ER | Never predicts | seeds |"
    lines = [f"## {title}", "", note, "", fr, "", head,
             "|--:|:--|:--|--:|--:|--:|--:|" + ("--:|--:|" if p7 else "") + ":--|:--|--:|"]
    rows = []
    for m, s in g.groupby("method"):
        pl = pooled(s, runs_dir, 11)
        never = sorted({c for v in pl.never for c in v}) if len(pl) else []
        r = dict(setting=f"{scenario}-{protocol}", method=m, fidelity=s.fidelity.iloc[0],
                 f1=pl.f1.mean() if len(pl) else np.nan, f1_txt=ms(pl.f1) if len(pl) else "n/a",
                 mis=ms(pl.mis) if len(pl) else "n/a", rub=ms(pl.rub) if len(pl) else "n/a",
                 forg=s.forgetting.mean(), vs_er=verdict.get(m, "n/a"),
                 never=", ".join(never) if never else "-", seeds=len(pl))
        if p7:
            r.update(pre=ms(s.pre_adapt_macro_f1), gain=s.adapt_gain_macro_f1.mean())
        rows.append(r)
    rows.sort(key=lambda r: -np.nan_to_num(r["f1"], nan=-1))
    for i, r in enumerate(rows, 1):
        extra = f"{r['pre']} | {r['gain']:+.3f} | " if p7 else ""
        lines.append(f"| {i} | {r['method']} | {r['fidelity']} | {r['f1_txt']} | {r['mis']} | {r['rub']} | "
                     f"{r['forg']:.3f} | {extra}{r['vs_er']} | {r['never']} | {r['seeds']} |")
    lines.append("")
    return lines, rows


def s2_section(df):
    g = df[df.scenario.isin(S2_ORDERS) & (df.protocol == "P2")]
    lines = ["## S2: class-order robustness (P2, mean +/- std over 4 folds x 5 seeds per order)", "",
             "| # | Method | " + " | ".join(o.replace("S2_", "") for o in S2_ORDERS) + " | Mean over orders | runs |",
             "|--:|:--|" + "--:|" * len(S2_ORDERS) + "--:|--:|"]
    rows = []
    for m, s in g.groupby("method"):
        per = {o: s[s.scenario == o].macro_f1 for o in S2_ORDERS}
        means = [v.mean() for v in per.values() if len(v)]
        rows.append(dict(setting="S2-P2", method=m, fidelity=s.fidelity.iloc[0],
                         f1=np.mean(means) if len(means) == len(S2_ORDERS) else np.nan,
                         cells=[ms(per[o]) for o in S2_ORDERS], runs=len(s)))
    rows.sort(key=lambda r: -np.nan_to_num(r["f1"], nan=-1))
    for i, r in enumerate(rows, 1):
        mean = "incomplete" if np.isnan(r["f1"]) else f"{r['f1']:.3f}"
        lines.append(f"| {i} | {r['method']} | " + " | ".join(r["cells"]) + f" | {mean} | {r['runs']} |")
    lines += ["", "No significance tests: 4 folds < 6 blocks -> LOW POWER.", ""]
    return lines, rows


def main(runs_dir: Path = None, out_dir: Path = None):
    runs_dir = runs_dir or RES / "runs"
    out_dir = out_dir or RES / "aggregated"
    df = load(runs_dir)
    lines = ["# Robustness summary: every setting outside S1-P2/P3 (tuned, tabular, imbalance none, M=50)", "",
             "+/- is the standard deviation, not a confidence interval. 'better'/'worse' only when Holm p < 0.05. "
             "'Never predicts' lists classes present in the pooled test set that the method never outputs.", ""]
    all_rows = []
    for title, proto, note in [
        ("P1: random 5-fold (LEAKY reference only)", "P1", "Rows of the same pump are in train and test; compare with P2/P3 to see the inflation."),
        ("P4: leave-3-pumps-out x 5", "P4", "S1, 5 repeats of 3 held-out pumps."),
        ("P5: 25 % of training data", "P5_25pct", "S1, P2 folds with 25 % of the training samples."),
    ]:
        l, r = fold_section(df, title, proto, note)
        lines += l
        all_rows += r
    l, r = s2_section(df)
    lines += l
    all_rows += r
    l, r = fold_section(df[df.scenario == "S3"].assign(scenario="S1"), "S3: domain-incremental, P2", "P2",
                        "Pump groups arrive one after another; every stage has all classes present in that group.")
    lines += l
    all_rows += [dict(x, setting="S3-P2") for x in r]
    for title, scen, proto, note, p7 in [
        ("S3: domain-incremental, P3 pooled", "S3", "P3", "Same as above on the 11 LOPO folds.", False),
        ("S5: online stream with blurry boundaries, P3 pooled", "S5", "P3",
         "One pass, batch size 10 (joint offline; GDumb trains on its memory with tuned epochs).", False),
        ("P7: few-shot adaptation on the held-out pump, pooled", "S1", "P7_5shot",
         "Pooled score is after adaptation. Pre-adapt F1 and gain are per-run means on the same test samples. "
         "expert_gate is not run on P7.", True),
    ]:
        l, r = pooled_section(df, title, scen, proto, note, runs_dir, p7=p7)
        lines += l
        all_rows += r
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{k: v for k, v in r.items() if k != "cells"} for r in all_rows]).to_csv(
        out_dir / "robustness_summary.csv", index=False)
    (out_dir / "robustness_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_dir / 'robustness_summary.md'} ({len(df)} tuned runs considered)")


if __name__ == "__main__":
    main()
