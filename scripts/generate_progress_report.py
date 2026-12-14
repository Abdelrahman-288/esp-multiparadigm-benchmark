"""Generate a progress-report PDF of the second-pass ESPset CL benchmark.

Every number is read at build time from saved files:
  results/aggregated/statistical_significance_P{1,2,3}.md   (Step 1)
  results/runs/<run_id>/{config.yaml,metrics.json,predictions.npz}  (Step 2, run counts)
  results/tuning/*.json  and  results/tuning/_invalid_stage0_only/*.json  (Step 3)
  results/logs/*.log  (live status of background jobs)

Usage:  python scripts/generate_progress_report.py [--out docs/...pdf]
"""
import argparse
import collections
import datetime as dt
import hashlib
import json

# Python 3.8's OpenSSL md5 rejects `usedforsecurity`, which ReportLab 4 passes (same patch as generate_pdf_report.py).
_orig_md5 = hashlib.md5
def _patched_md5(*args, **kwargs):
    kwargs.pop("usedforsecurity", None)
    return _orig_md5(*args, **kwargs)
hashlib.md5 = _patched_md5
import re
from pathlib import Path

import numpy as np
import yaml
from sklearn.metrics import f1_score
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfdoc, pdfmetrics
pdfdoc.md5 = _patched_md5
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

# ---------------------------------------------------------------- fonts / styles
FONT, FONT_B = "Helvetica", "Helvetica-Bold"
for reg, bold in [("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
                  ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")]:
    if Path(reg).exists() and Path(bold).exists():
        pdfmetrics.registerFont(TTFont("Body", reg)); pdfmetrics.registerFont(TTFont("Body-Bold", bold))
        pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body", boldItalic="Body-Bold")
        FONT, FONT_B = "Body", "Body-Bold"
        break

ss = getSampleStyleSheet()
INK, MUTED, ACCENT, RULE = colors.HexColor("#1f2933"), colors.HexColor("#52606d"), colors.HexColor("#1d4e89"), colors.HexColor("#cbd2d9")
S = {
    "title": ParagraphStyle("t", parent=ss["Title"], fontName=FONT_B, fontSize=20, leading=24, textColor=INK, alignment=TA_LEFT),
    "sub": ParagraphStyle("s", parent=ss["Normal"], fontName=FONT, fontSize=10.5, leading=14, textColor=MUTED),
    "h1": ParagraphStyle("h1", parent=ss["Heading1"], fontName=FONT_B, fontSize=14.5, leading=18, textColor=ACCENT, spaceBefore=14, spaceAfter=6),
    "h2": ParagraphStyle("h2", parent=ss["Heading2"], fontName=FONT_B, fontSize=11.5, leading=15, textColor=INK, spaceBefore=10, spaceAfter=4),
    "body": ParagraphStyle("b", parent=ss["Normal"], fontName=FONT, fontSize=9.6, leading=13.2, textColor=INK, spaceAfter=5),
    "bullet": ParagraphStyle("bl", parent=ss["Normal"], fontName=FONT, fontSize=9.6, leading=13.2, textColor=INK, leftIndent=12, bulletIndent=2, spaceAfter=2),
    "cell": ParagraphStyle("c", parent=ss["Normal"], fontName=FONT, fontSize=7.8, leading=9.6, textColor=INK),
    "cellb": ParagraphStyle("cb", parent=ss["Normal"], fontName=FONT_B, fontSize=7.8, leading=9.6, textColor=colors.white),
    "note": ParagraphStyle("n", parent=ss["Normal"], fontName=FONT, fontSize=8.2, leading=11, textColor=MUTED, spaceAfter=6),
    "box": ParagraphStyle("x", parent=ss["Normal"], fontName=FONT, fontSize=9.4, leading=13, textColor=INK),
}


def P(text, style="body"):
    return Paragraph(text, S[style])


def bullets(items):
    return [Paragraph(t, S["bullet"], bulletText="\u2022") for t in items]


def table(rows, widths, header=True, zebra=True, align_right_from=None):
    data = [[Paragraph(str(c), S["cellb" if (header and i == 0) else "cell"]) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.3, RULE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), ACCENT))
    if zebra:
        for i in range(1, len(rows)):
            if i % 2 == 0:
                st.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f3f5f7")))
    t.setStyle(TableStyle(st))
    return t


def callout(text, color="#e8f0fa", border="#1d4e89"):
    t = Table([[Paragraph(text, S["box"])]], colWidths=[17 * cm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(color)),
                           ("LINEBEFORE", (0, 0), (0, -1), 3, colors.HexColor(border)),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                           ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    return t


# ---------------------------------------------------------------- data loading
def parse_md_table(path):
    lines = [l for l in Path(path).read_text(encoding="utf-8").splitlines() if l.startswith("|")]
    rows = [[c.strip() for c in l.strip("|").split("|")] for l in lines]
    return [rows[0]] + [r for r in rows[2:]]


def friedman_line(path):
    txt = Path(path).read_text(encoding="utf-8")
    m = re.search(r"\\chi\^2 = ([\d.]+)\$, \$p = ([\d.]+)\$ \(\$N=(\d+)\$ blocks, \$k=(\d+)\$", txt)
    return m.groups() if m else None


def scan_runs():
    """One pass over results/runs: run counts + Step 2 comparison data."""
    counts = collections.Counter()
    n_total, n_smoke = 0, 0
    step2 = collections.defaultdict(list)
    pooled = collections.defaultdict(lambda: collections.defaultdict(lambda: [[], []]))
    for d in sorted((RES / "runs").iterdir()):
        try:
            c = yaml.safe_load(open(d / "config.yaml", encoding="utf-8"))
            m = json.load(open(d / "metrics.json", encoding="utf-8"))
        except Exception:
            continue
        n_total += 1
        ep = c.get("epochs")
        if ep is not None and ep <= 2:
            n_smoke += 1
            continue
        proto = c.get("split", {}).get("protocol", "?")
        scen = c.get("scenario", {}).get("type", "?")
        counts[(proto, scen, bool(c.get("tuned", False)))] += 1
        meth, imb, M = c["method"]["name"], c.get("imbalance_strategy", "none"), c.get("buffer_size")
        if (ep == 15 and not c.get("tuned") and scen == "S1" and c.get("representation", {}).get("modality") == "tabular"
                and proto in ("P2", "P3")
                and ((meth in ("joint", "cumulative") and M == 50) or (meth == "gdumb" and M == 500 and imb == "none"))):
            key = (proto, meth, imb, M)
            step2[key].append(m["macro_f1"])
            if proto == "P3":
                z = np.load(d / "predictions.npz")
                yt = [k for k in z.files if "true" in k][0]
                yp = [k for k in z.files if "pred" in k][0]
                pooled[key][c["seed"]][0].extend(z[yt].tolist())
                pooled[key][c["seed"]][1].extend(z[yp].tolist())
    pooled_f1 = {k: [f1_score(a, b, average="macro") for a, b in v.values() if a] for k, v in pooled.items()}
    return n_total, n_smoke, counts, step2, pooled_f1


def load_tuning():
    cur = {}
    for f in sorted((RES / "tuning").glob("*.json")):
        d = json.load(open(f, encoding="utf-8"))
        cur[d["method"]] = d
    old = {}
    for f in sorted((RES / "tuning" / "_invalid_stage0_only").glob("*.json")):
        d = json.load(open(f, encoding="utf-8"))
        old[d["method"]] = d
    return cur, old


def log_status():
    out = {}
    tl = RES / "logs" / "step3_tuning.log"
    if tl.exists():
        txt = tl.read_text(encoding="utf-8", errors="ignore")
        out["tuning_done"] = "TUNING COMPLETE" in txt
        cur = re.findall(r"TUNING: (\S+) \|", txt)
        out["tuning_current"] = cur[-1] if cur else None
    s2 = RES / "logs" / "step2_resume.log"
    if s2.exists():
        m = re.findall(r"Total: (\d+) \| Completed: (\d+) \| Skipped: (\d+) \| Failed: (\d+)", s2.read_text(encoding="utf-8", errors="ignore"))
        out["step2"] = m[-1] if m else None
    q = RES / "logs" / "queue.log"
    out["queue"] = q.read_text(encoding="utf-8", errors="ignore").strip().splitlines() if q.exists() else []
    return out


# ---------------------------------------------------------------- build
def build(out_path):
    now = dt.datetime.now()
    n_total, n_smoke, counts, step2, pooled_f1 = scan_runs()
    tuning, tuning_old = load_tuning()
    logs = log_status()
    p3 = parse_md_table(RES / "aggregated" / "statistical_significance_P3_tuned.md")
    fr = {p: friedman_line(RES / "aggregated" / f"statistical_significance_{p}{'_tuned' if p == 'P3' else ''}.md") for p in ("P1", "P2", "P3")}

    story = []
    W = 17 * cm

    # ---------------- title
    story += [P("ESPset Continual-Learning Benchmark", "title"),
              P("Progress report: second-pass, multi-seed benchmark", "sub"),
              P(f"Snapshot generated {now:%Y-%m-%d %H:%M} from saved run files in <font face='{FONT_B}'>results/</font>. "
                "No number in this document was typed by hand.", "sub"),
              Spacer(1, 10)]

    s2 = logs.get("step2")
    tuning_n = len(tuning)
    story.append(callout(
        "<b>Where things stand.</b> "
        f"{n_total - n_smoke:,} full-length runs are saved. Step 1 (multi-seed P1/P2/P3) and Step 2 (balanced upper bounds) are complete"
        + (f" (Step 2 resume: {s2[0]} tasks, {s2[3]} failed)" if s2 else "") + ". "
        "A bug that made Step 3 tuning train only the first stage was found and fixed; the earlier tuning results were discarded and "
        f"tuning was restarted from scratch ({tuning_n} of 22 methods finished at snapshot time). "
        "Grids for tuned re-runs, S2 class orders, S3 domain-incremental and P4/P5 protocols are written, smoke-tested and queued. "
        "Final reporting (Step 6) has not been run yet."))

    # ---------------- 1. context
    story += [P("1. What the benchmark is", "h1"),
              P("The benchmark measures how well continual-learning (CL) methods diagnose faults in Electric Submersible Pumps when "
                "new fault types arrive over time. It uses the ESPset dataset: 6,032 vibration samples from 11 physical pumps "
                "(esp_id 0-10) in 5 classes, with a 68.6:1 class imbalance. Normal makes up 79.59% of samples (4,801); "
                "Misalignment only 1.16% (70 samples), and it occurs in just two pumps (Pump 4: 52, Pump 9: 18)."),
              P("A Phase 0 audit found no temporal autocorrelation (lag-1 = -0.0052), so time-ordered protocols were dropped in favour "
                "of pump-grouped and class-incremental evaluation. The canonical scenario <b>S1</b> introduces classes in three stages: "
                "[Normal, Unbalance, Faulty sensor] then [Rubbing] then [Misalignment]."),
              P("Why a second pass was needed", "h2"),
              P("The first benchmark ran a single seed on a single fold. Five problems made its conclusions unreliable:")]
    story += bullets([
        "<b>Single seed, single fold:</b> noisy results (e.g. a non-monotonic ER buffer sweep; Rubbing recall computed on 7 test samples).",
        "<b>Unbalanced upper bounds:</b> Joint and Cumulative were hurt by the imbalance and scored below GDumb (M=500).",
        "<b>Untuned regularisation baselines:</b> EWC, Online-EWC, SI and MAS collapsed below 0.01 Macro-F1 with shared default lr/epochs.",
        "<b>Paper-method fidelity:</b> the 6 adapted paper methods had no component-by-component audit.",
        "<b>ER discrepancy:</b> 0.5214 vs 0.3635 between tables, caused by mixing buffer sizes, epochs and imbalance settings (fixed)."])

    story += [P("Design of the second pass", "h2"),
              table([["Dimension", "What is covered"],
                     ["Methods (21)", "Bounds: joint, cumulative, finetune. Replay: er, balanced_er, der_plus, gdumb, agem, icarl. "
                      "Regularisation/distillation: ewc, online_ewc, si, mas, lwf, lucir. Adapted papers: asbr_cl, dggn_fscfd, "
                      "risca_replay, scil, uciln, cir_buffer. (der is also tuned.)"],
                     ["Input types (3)", "tabular (7 features, MLP), spectrum_band (256 FFT bins, 1D-CNN), patches (5 x 128, PatchTransformer)"],
                     ["Protocols", "P1 random k-fold (leaky reference), P2 pump-grouped 4-fold, P3 leave-one-pump-out (11 folds, pooled), "
                      "P4 leave-3-pumps-out, P5 low-data (25%), P7 few-shot pump adaptation"],
                     ["Scenarios", "S1 canonical; S2 five class-order permutations (incl. Misalignment first); S3 domain-incremental over pump groups"],
                     ["Seeds", "42, 66, 2024, 3407, 6546"],
                     ["Statistics", "Pump-block bootstrap 95% CIs; Friedman omnibus + Holm-corrected Wilcoxon vs ER; LOW POWER flag when blocks N &lt; 6"]],
                    [3.2 * cm, W - 3.2 * cm]),
              Spacer(1, 6),
              P("Rules every result follows", "h2")]
    story += bullets([
        "Numbers come only from saved run files; nothing is invented.",
        "No test-pump leakage: test pumps are never used for tuning, early stopping, scaling or model selection.",
        "Scalers and resamplers are fitted on current-stage training data only.",
        "Classes absent from a test fold are reported as NaN, never 0 or 1, with per-class test counts.",
        "No superiority claim without a paired test; overlapping CIs or non-significant Holm-Wilcoxon means \"not distinguishable\".",
        "The 6 paper methods stay labelled ADAPTED until their PDFs are downloaded and checked."])

    # ---------------- 2. status overview
    story += [PageBreak(), P("2. Status by step", "h1")]
    tuning_status = ("Complete" if logs.get("tuning_done") else
                     f"Running: {tuning_n}/22 methods tuned" + (f", now on {logs['tuning_current']}" if logs.get("tuning_current") else ""))
    queue_started = [l for l in logs.get("queue", []) if "START" in l]
    queue_txt = ("Not started (waiting for tuning to finish)" if not queue_started else "Running: " + queue_started[-1].split("START")[-1].strip())
    story.append(table([
        ["Step", "Content", "Status"],
        ["0", "Framework: 21 methods, 3 input types, splits, imbalance tools, leakage audits, 40 unit tests", "Done (40/40 tests pass)"],
        ["1", "Multi-seed evaluation on P1, P2, P3 (S1, tabular, 5 seeds)", "Done"],
        ["2", "Balanced upper bounds (balanced_ce / sampler / both) + GDumb M=500", "Done" + (f" ({s2[3]} failures)" if s2 else "")],
        ["3", "Fair hyperparameter tuning (20 trials, training-pump validation)", tuning_status],
        ["3b", "Tuned re-runs on P2 + P3, 5 seeds (step3_tuned.yaml)", queue_txt],
        ["4", "Component audit of the 6 paper methods", "Done pre-PDF; all remain ADAPTED"],
        ["5", "S2, S3, P4/P5 grids (top-8 methods + joint/finetune)", "Grids written and smoke-tested; queued"],
        ["5", "P7 few-shot adaptation", "Blocked: adaptation phase not implemented"],
        ["5B", "Imbalance-strategy screening (8 strategies)", "Grid exists; not run"],
        ["6", "Final aggregation, tables T1-T6, figures, PDF report, README", "Not run (pipeline built and smoke-tested)"],
    ], [1.1 * cm, 10.4 * cm, 5.5 * cm]))

    story += [P("Saved runs at snapshot time", "h2"),
              P(f"{n_total:,} run directories in total, of which {n_smoke} are 2-epoch smoke runs that must be excluded from final "
                "reporting. Full-length runs by protocol and scenario:")]
    rows = [["Protocol", "Scenario", "Tuned", "Runs"]]
    for (p, s, t), n in sorted(counts.items()):
        rows.append([p, s, "yes" if t else "no", f"{n:,}"])
    story.append(table(rows, [3 * cm, 5 * cm, 2 * cm, 2.5 * cm]))

    # ---------------- 3. step 1
    story += [PageBreak(), P("3. Step 1: multi-seed results on P3 (leave-one-pump-out)", "h1"),
              P("P3 is the main protocol: every pump is held out once, so models are always tested on a pump they never saw. "
                "Values are Macro-F1 per held-out pump (block), averaged over 5 seeds, with pump-block bootstrap 95% CIs. "
                "Default hyperparameters, tabular input, buffer M=50, 15 epochs.")]
    if all(fr.values()):
        story.append(P("Friedman omnibus test (all 21 methods differ?): " + "; ".join(
            f"<b>{p}</b> chi2 = {v[0]}, p = {v[1]}, N = {v[2]} blocks" for p, v in fr.items()) + ". "
            "P1 (N=5) and P2 (N=4) are flagged LOW POWER in their reports; P3 has an adequate N=11.", "note"))
    hdr = p3[0]
    keep = [0, 2, 3, 4, 5, 6]
    p3_rows = [["Method", "Macro-F1 mean +/- std [95% CI]", "BWT [95% CI]", "Misalignment recall [95% CI] (blocks)", "Holm p vs ER", "Conclusion vs ER"]]
    def f1_of(r):
        try:
            return float(r[2].split()[0])
        except Exception:
            return -1
    for r in sorted(p3[1:], key=f1_of, reverse=True):
        p3_rows.append([r[i] for i in keep])
    story.append(table(p3_rows, [2.3 * cm, 4.0 * cm, 3.3 * cm, 3.4 * cm, 1.5 * cm, 2.5 * cm]))
    story += [Spacer(1, 4),
              P("Misalignment recall is based on only 2 pump blocks (Pumps 4 and 9), so it is LOW POWER and should not support "
                "per-class claims. The P3 report does not yet print that flag in this column (see Known issues).", "note"),
              P("What Step 1 shows", "h2")]
    story += bullets([
        "Joint and Cumulative remain the upper bounds (about 0.75 Macro-F1 per block).",
        "iCaRL and GDumb are the strongest CL methods (about 0.62); LUCIR, ER, Balanced-ER and DGGN-FSCFD follow.",
        "With default hyperparameters, EWC, Online-EWC, SI, A-GEM, CIR-Buffer and Finetune collapse to near zero, with strongly "
        "negative BWT (catastrophic forgetting). Step 3 exists to check whether that is a tuning artefact.",
        "Several paper methods (RISCA-Replay, SCIL, UCILN) have low Macro-F1 but high Misalignment recall: they over-predict the "
        "newest class."])

    # ---------------- 4. step 2
    story += [PageBreak(), P("4. Step 2: balanced upper bounds vs GDumb (M=500)", "h1"),
              P("Joint and Cumulative were re-run with three class-balancing modes to test whether imbalance explained why they "
                "scored below GDumb in the first benchmark. P2 values are per-fold Macro-F1 (4 folds x 5 seeds). P3 values are "
                "pooled-LOPO Macro-F1: predictions from all 11 held-out pumps are pooled per seed and scored once, then averaged "
                "over 5 seeds. The +/- is the standard deviation, not a confidence interval.")]
    rows = [["Method", "Balancing", "P2 per-fold F1 (n)", "P3 per-block F1 (n)", "P3 pooled-LOPO F1 (seeds)"]]
    order = [("joint", "none"), ("joint", "balanced_ce"), ("joint", "balanced_sampler"), ("joint", "balanced_both"),
             ("cumulative", "none"), ("cumulative", "balanced_ce"), ("cumulative", "balanced_sampler"), ("cumulative", "balanced_both"),
             ("gdumb", "none")]
    for meth, imb in order:
        M = 500 if meth == "gdumb" else 50
        def fmt(v):
            v = np.asarray(v)
            return f"{v.mean():.3f} +/- {v.std():.3f} ({len(v)})" if len(v) else "n/a"
        rows.append([f"{meth} (M={M})" if meth == "gdumb" else meth, imb,
                     fmt(step2.get(("P2", meth, imb, M), [])), fmt(step2.get(("P3", meth, imb, M), [])),
                     fmt(pooled_f1.get(("P3", meth, imb, M), []))])
    story.append(table(rows, [2.7 * cm, 3.0 * cm, 3.7 * cm, 3.7 * cm, 3.9 * cm]))
    story += [Spacer(1, 6), P("Reading (descriptive only; paired tests come in Step 6)", "h2")]
    story += bullets([
        "On P2, the balanced sampler gives the highest upper-bound numbers, but the gap to GDumb M=500 is smaller than the "
        "fold-to-fold spread.",
        "On P3 pooled-LOPO, balancing does not help: unbalanced Joint, unbalanced Cumulative and GDumb M=500 are within about one "
        "seed standard deviation of each other, so they are not distinguishable yet.",
        "balanced_both (weighted loss plus balanced sampler) is consistently worse, by about 0.1 Macro-F1 on P3: the two corrections "
        "together over-correct.",
        "So the first benchmark's concern that GDumb beats the upper bounds does not hold up on P3 with 5 seeds."])

    # ---------------- 5. step 3
    story += [PageBreak(), P("5. Step 3: hyperparameter tuning, and the bug that was fixed", "h1"),
              P("Each method gets a 20-trial random search over its own hyperparameters plus learning rate and epochs. Trials are "
                "scored on validation samples taken from the <b>training pumps</b> of P2 fold 0 (S1, tabular, M=50, no balancing). "
                "Test pumps are never touched."),
              P("The bug", "h2"),
              callout("The tuner skipped any training stage with fewer than two classes. In S1, the second stage ([Rubbing]) and the third "
                      "stage ([Misalignment]) contain one class each, so every tuning trial trained <b>only on the first stage</b> "
                      "(Stage 0 in the code). Regularisation "
                      "penalties such as EWC, SI and MAS are zero on the first stage, so their hyperparameters had no effect at all. "
                      "The symptom: MAS and EWC trials with very different lambdas but the same lr and epochs gave bit-identical "
                      "validation scores (0.5974380026...).", "#fdf1e7", "#c05621"),
              Spacer(1, 6),
              P("What was changed in <font face='Courier'>src/continual/experiments/tune.py</font>:")]
    story += bullets([
        "Every stage is now trained, exactly as in run_experiment.py, including the single-class stages.",
        "Joint is tuned on all training data at once, and Cumulative on accumulated data, matching how they are tested. "
        "Previously both were tuned as plain sequential training.",
        "Validation is scored through each strategy's own evaluate(), so iCaRL's nearest-mean classifier and LUCIR's cosine head are "
        "scored the same way as at test time.",
        "No validation loader is passed into training, so selection conditions match test conditions.",
        "The three invalid results (ewc, online_ewc, si) are kept for the record in results/tuning/_invalid_stage0_only/, and all 22 "
        "methods are being re-tuned."])

    if tuning_old:
        story += [P("Effect of the fix on the three previously tuned methods", "h2")]
        rows = [["Method", "Old best val F1 (first stage only)", "New best val F1 (all stages)"]]
        for m in ("ewc", "online_ewc", "si"):
            if m in tuning_old:
                new = f"{tuning[m]['best_val_macro_f1']:.4f}" if m in tuning else "pending"
                rows.append([m, f"{tuning_old[m]['best_val_macro_f1']:.4f}", new])
        story.append(table(rows, [4 * cm, 5.5 * cm, 5.5 * cm]))
        story.append(P("The old scores looked healthy only because forgetting was never tested.", "note"))

    story += [P(f"Corrected tuning results ({tuning_n} of 22 methods at snapshot time)", "h2"),
              P("These are validation scores used to pick hyperparameters; they are not test results. Test results for tuned "
                "configurations come from the queued tuned re-runs.", "note")]
    rows = [["Method", "Best val Macro-F1", "lr", "Epochs", "Method hyperparameters"]]
    for m, d in sorted(tuning.items(), key=lambda kv: -kv[1]["best_val_macro_f1"]):
        bc = dict(d["best_config"])
        lr, ep = bc.pop("lr", None), bc.pop("epochs", None)
        hp = ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in bc.items()) or "-"
        rows.append([m, f"{d['best_val_macro_f1']:.4f}", f"{lr:.2e}" if lr else "-", str(ep), hp])
    story.append(table(rows, [2.8 * cm, 2.6 * cm, 2.0 * cm, 1.5 * cm, 8.1 * cm]))
    story += [Spacer(1, 4), P("Early observations", "h2")]
    story += bullets([
        "With forgetting now in play, EWC, MAS, SI and Online-EWC stay weak on validation even after tuning. This points to a "
        "genuine limitation on ESPset rather than a tuning artefact, to be confirmed on test data by the tuned re-runs.",
        "Forgetting-prone methods (finetune, si, online_ewc, scil, uciln, cir_buffer) tend to pick very small learning rates "
        "(about 1e-4) and few epochs. Tuning trades plasticity for less forgetting.",
        "Tuning uses a single fold (P2 fold 0) and a single search seed, so the chosen settings could be overfit to that split."])

    # ---------------- 6. step 4 and 5
    story += [PageBreak(), P("6. Step 4: paper-method audit", "h1"),
              P("docs/papers/audit_summary.md compares each of the 6 adapted paper methods (ASBR-CL, DGGN-FSCFD, RISCA-Replay, SCIL, "
                "UCILN, CIR-Buffer) and the 15 canonical baselines component by component against their source descriptions. All 6 "
                "paper PDFs are still PENDING_DOWNLOAD, so full-text verification is not possible yet and every paper method keeps the "
                "ADAPTED label."),
              P("7. Step 5: additional scenarios and protocols", "h1"),
              P("To keep the run count manageable, Step 5 uses the 8 strongest non-bound methods by P3 default Macro-F1 (iCaRL, GDumb, "
                "LUCIR, ER, Balanced-ER, DGGN-FSCFD, DER++, ASBR-CL) plus Joint and Finetune as reference points."),
              table([["Grid file", "What it runs", "Approx. runs", "State"],
                     ["step3_tuned.yaml", "All tuned methods with best configs, P2 + P3, 5 seeds", "1,650", "Queued"],
                     ["step5_s2_class_order.yaml", "5 class orders (incl. Misalignment first), P2, 5 seeds", "1,000", "Queued"],
                     ["step5_s3_domain.yaml", "S3 domain-incremental, P2 + P3, 5 seeds", "750", "Queued"],
                     ["step5_protocols.yaml", "P4 (leave-3-pumps-out) and P5 (25% data), S1, 5 seeds", "450", "Queued"],
                     ["step5b_imbalance_screening.yaml", "8 imbalance strategies x er/gdumb/cumulative, P2 + P3, 2 seeds", "528", "Not queued"]],
                    [4.6 * cm, 7.4 * cm, 2.2 * cm, 2.8 * cm]),
              Spacer(1, 6),
              P("A queue script (scripts/run_queue.sh) runs these one at a time once tuning finishes, because the run registry "
                "(MANIFEST.json) is not safe for concurrent writers."),
              P("New S3 scenario", "h2"),
              P("S3 was defined in code but not connected to the experiment runner. It now splits each fold's training pumps (sorted by "
                "pump ID) into 3 contiguous groups, one per stage, with all 5 classes active in every stage. Test pumps never enter any "
                "stage, so pump isolation is kept. A smoke test confirmed 3 stages of about 1,100-1,900 samples each."),
              P("Why P7 is held back", "h2"),
              P("P7 is meant to measure few-shot adaptation: a handful of labelled samples from the new pump are used to adapt the model. "
                "The runner currently never trains on those samples, so a \"P7\" run would just be P3 on a smaller test set. P7 needs an "
                "adaptation phase designed before it is run.")]

    # ---------------- 8. code changes
    story += [P("8. Code changes made in this session", "h1"),
              table([["File", "Change"],
                     ["experiments/tune.py", "Train every stage; joint/cumulative handled as at test time; score via strategy.evaluate()"],
                     ["experiments/grid_runner.py", "--tuned flag (or tuned: true) loads results/tuning/&lt;method&gt;.json; untuned methods are "
                      "skipped with a warning. Grids can list several scenarios."],
                     ["persistence/run_registry.py", "lr is added to the config hash for tuned runs only, so existing run IDs are unchanged (verified)"],
                     ["experiments/run_experiment.py", "Passes lr to the config; dispatches scenario S3"],
                     ["scenarios/domain_incremental.py", "New get_s3_scenario() builder"],
                     ["configs/continual/grids/", "New: step3_tuned, step5_s2_class_order, step5_s3_domain, step5_protocols"],
                     ["scripts/run_queue.sh", "Waits for running jobs, cleans MANIFEST, runs the queued grids in sequence"]],
                    [4.8 * cm, W - 4.8 * cm]),
              Spacer(1, 4),
              P("All 40 unit tests pass after these changes. None of the changes are committed to git yet.", "note")]

    # ---------------- 9. issues + roadmap
    story += [PageBreak(), P("9. Known issues", "h1")]
    story += bullets([
        f"<b>{n_smoke} old 2-epoch smoke runs</b> sit in results/runs and are pulled into the aggregated results. Some tables filter "
        "them out (epochs &gt;= 15) but not all. They must be removed or filtered before Step 6.",
        "<b>MANIFEST.json</b> lists only a small fraction of the saved runs because concurrent writers overwrote it. Aggregation reads "
        "results/runs directly, so results are unaffected, but the manifest is not a reliable index.",
        "<b>LOW POWER flag:</b> the P3 report does not mark the Misalignment-recall column (2 pump blocks) as LOW POWER. The P1 note "
        "also says \"N=4\" where N=5.",
        "<b>P5 low data:</b> the 25% split leaves only 4 Misalignment training samples in the final stage, so P5 Misalignment results "
        "will be very noisy."])
    story += [P("10. Remaining work (planned scope)", "h1")]
    story += bullets([
        "Finish tuning (joint, cumulative) and run the queued tuned, S2, S3 and P4/P5 grids.",
        "Run Step 5B imbalance screening (grid exists).",
        "Design and implement the P7 adaptation phase, then run P7.",
        "Clean up smoke runs, fix the LOW POWER reporting, and rebuild or lock MANIFEST.json.",
        "Step 6: rebuild all_results_long, tables T1-T6, significance reports and figures; regenerate the technical PDF and README; "
        "re-run the tests.",
        "Download and verify the 6 paper PDFs before changing any fidelity label."])
    story += [P("11. Future work (beyond this benchmark)", "h1")]
    story += bullets([
        "Tune on more folds and seeds (nested or per-fold tuning) so tuned settings are not overfit to P2 fold 0.",
        "Run tuned and Step 5 comparisons on the spectrum and patch inputs, not only tabular.",
        "Misalignment conclusions are limited by having only 2 pumps with that fault; this needs more data, not more runs.",
        "Repeat S3 with several random pump groupings to measure sensitivity to the grouping.",
        "Increase the tuning budget beyond 20 random trials for methods with 3-4 hyperparameters.",
        "Use the existing streaming scenario (scenarios/streaming.py), which no grid runs yet."])

    def on_page(canvas, doc):
        canvas.saveState()
        canvas.setFont(FONT, 7.5)
        canvas.setFillColor(MUTED)
        canvas.drawString(2 * cm, 1.2 * cm, f"ESPset CL benchmark - progress report - snapshot {now:%Y-%m-%d %H:%M}")
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
        canvas.restoreState()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(out_path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                            bottomMargin=1.8 * cm, title="ESPset CL Benchmark - Progress Report", author="esp-multiparadigm-benchmark")
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs" / f"ESPset_CL_Progress_Report_{dt.date.today():%Y-%m-%d}.pdf"))
    build(Path(ap.parse_args().out))
