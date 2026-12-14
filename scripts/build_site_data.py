"""Build site/data/data.js for the project website.

The site presents two sources, and every number comes from a file in this repository:

  site/source/          copies of the graduation-project repository (MIT, see site/source/SOURCE.md):
                        result tables, study notes and figures for classical ML, Transformers, few-shot,
                        the integrated benchmark, deployment and the continual-learning overview
  results/aggregated/   this repository's 26-method continual-learning results (written by scripts/final_report.py)
  results/tuning/       TUNING_SUMMARY.md (tuning on training-pump validation only)
  docs/papers/          pdf_audit_2026-12-06.md (paper-method audit)
  data/espset/          features.csv, only to recount classes per pump (skipped if absent)

Older tables in results/aggregated/tables and summary_tables are NOT read: they predate the second pass.
The output sets `window.ESP`, so the site also works when opened from disk (no fetch).

Run from the repository root:  python scripts/build_site_data.py
"""
import csv
import json
import math
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AGG = ROOT / "results" / "aggregated"
SRC = ROOT / "site" / "source"
OUT = ROOT / "site" / "data" / "data.js"

# Family and one-line idea per continual-learning method (docs/PROJECT_DOCUMENTATION_2026-12-10.md, section 6).
METHOD_INFO = {
    "joint": ("Bound", "Train once on all stages together (upper bound)"),
    "cumulative": ("Bound", "At each stage, retrain on all data seen so far"),
    "finetune": ("Bound", "Train on each stage only (lower bound)"),
    "er": ("Replay", "Experience replay with a reservoir buffer; reference for tests"),
    "balanced_er": ("Replay", "ER with a class-balanced buffer"),
    "der": ("Replay", "Dark experience replay: replay stored logits"),
    "der_plus": ("Replay", "DER++: logits and labels"),
    "agem": ("Replay", "Project gradients so the loss on memory does not rise"),
    "gdumb": ("Replay", "Class-balanced memory; retrain from scratch on it at the end"),
    "icarl": ("Replay", "Herding exemplars, nearest-class-mean classifier, distillation"),
    "ewc": ("Regularization", "Elastic weight consolidation (Fisher penalty)"),
    "online_ewc": ("Regularization", "Running-Fisher version of EWC"),
    "si": ("Regularization", "Synaptic intelligence (path-integral importance)"),
    "mas": ("Regularization", "Memory-aware synapses (output-sensitivity importance)"),
    "lwf": ("Regularization", "Learning without forgetting (self-distillation)"),
    "lucir": ("Regularization", "Cosine head, less-forget constraint, margin ranking (uses replay)"),
    "asbr_cl": ("Paper", "Class-quota buffer and equal-size memory batch, mixed by a loss weight"),
    "cir_buffer": ("Paper", "Frequency-aware buffer favouring rare classes"),
    "dggn_fscfd": ("Paper", "ER plus a feature pull towards class prototypes"),
    "risca_replay": ("Paper", "ER plus an MMD term between current and buffer features"),
    "scil": ("Paper", "ER that adds high-entropy samples to the buffer"),
    "uciln": ("Paper", "ER plus a contrastive consistency term"),
    "dyn_expand": ("Architecture", "Add a new branch per stage and freeze the old ones"),
    "memo": ("Architecture", "Share early layers, add a new deep block per stage"),
    "foster": ("Architecture", "Grow a new branch, then distil back into one model"),
    "expert_gate": ("Architecture", "One expert per stage and a gate that picks the expert"),
}


# ---------- helpers ----------

def clean(v):
    """JSON-safe value: NaN becomes None, numpy scalars become Python scalars."""
    if v is None:
        return None
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, float) and math.isnan(v):
        return None
    return v


def records(df):
    return [{k: clean(v) for k, v in row.items()} for row in df.to_dict(orient="records")]


def read_csv_rows(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def pm_split(text):
    """'0.697 ± 0.010' -> (0.697, 0.010). Plain numbers give (x, None). Non-numbers give (None, None)."""
    text = (text or "").strip()
    m = re.match(r"^(-?[\d.]+)\s*(?:±|\+/-|±|�)\s*([\d.]+)", text)
    if m:
        return float(m.group(1)), float(m.group(2))
    try:
        return float(text), None
    except ValueError:
        return None, None


def num(text):
    try:
        return float(str(text).strip().replace("*", ""))
    except ValueError:
        return None


def friedman_from_final(text, scope, section=None):
    """Read a Friedman line that final_report.py writes. `section` is the heading the line sits under."""
    if section is not None:
        start = text.find(section)
        if start < 0:
            raise SystemExit(f"Section not found in FINAL_RESULTS.md: {section}")
        text = text[start:]
        nxt = text.find("\n# ", 1)
        if nxt > 0:
            text = text[:nxt]
    m = re.search(rf"Friedman over {re.escape(scope)}: chi2 = ([\d.]+), p = (\d[\d.]*e[-+]?\d+)", text)
    if not m:
        raise SystemExit(f"Friedman line not found in FINAL_RESULTS.md for: {scope} {section or ''}")
    return {"chi2": float(m.group(1)), "p": m.group(2)}


def md_table_rows(text, start_marker, end_marker=None):
    """Rows of the first markdown table after start_marker (until end_marker). Returns lists of cell strings."""
    i = text.find(start_marker)
    if i < 0:
        raise SystemExit(f"Marker not found in upstream note: {start_marker}")
    chunk = text[i:]
    if end_marker:
        j = chunk.find(end_marker, len(start_marker))
        if j > 0:
            chunk = chunk[:j]
    rows = []
    for line in chunk.splitlines():
        if not line.startswith("|") or re.match(r"^\|[\s:|-]+\|$", line.strip()):
            continue
        cells = [c.strip().replace("**", "") for c in line.strip().strip("|").split("|")]
        rows.append(cells)
    return rows[1:]  # first row is the header


# ---------- our continual-learning results ----------

def dataset_block_local():
    path = ROOT / "data" / "espset" / "features.csv"
    if not path.exists():
        return None
    f = pd.read_csv(path, sep=";")
    classes = ["Normal", "Unbalance", "Faulty sensor", "Rubbing", "Misalignment"]
    ct = pd.crosstab(f["label"], f["esp_id"]).reindex(index=classes, fill_value=0)
    pumps = [int(c) for c in ct.columns]
    return {
        "n_samples": int(len(f)),
        "classes": classes,
        "pumps": pumps,
        "counts": [[int(ct.loc[c, p]) for p in pumps] for c in classes],
        "class_totals": [int(ct.loc[c].sum()) for c in classes],
        "pump_totals": [int(ct[p].sum()) for p in pumps],
    }


def tuning_block():
    text = (ROOT / "results" / "tuning" / "TUNING_SUMMARY.md").read_text(encoding="utf-8")
    rows = []
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 6 or not re.match(r"^[a-z_]+$", cells[0]):
            continue
        try:
            rows.append({
                "method": cells[0],
                "val_f1": float(cells[1]),
                "trials": int(cells[2]),
                "lr": float(cells[3]),
                "epochs": int(cells[4]),
                "other": "" if cells[5] in ("—", "-", "") else cells[5],
            })
        except ValueError:
            continue
    return rows


def audit_block():
    text = (ROOT / "docs" / "papers" / "pdf_audit_2026-12-06.md").read_text(encoding="utf-8")
    rows = []
    for line in text.splitlines():
        if not line.startswith("| `"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 5:
            continue
        rows.append({
            "method": cells[0].strip("`"),
            "paper": cells[1],
            "code": cells[2],
            "verdict": re.sub(r"\*\*|\(.*?\)", "", cells[4]).strip(),
        })
    return rows


def continual_block(final):
    lb = pd.read_csv(AGG / "results_so_far.csv")
    lb["learns_all"] = lb["learns_all_tuned"].str.startswith("yes")
    leaderboard = records(lb[[
        "method", "fidelity", "P3_pooled_f1_mean", "P3_pooled_f1_std", "P3_mis_recall_mean", "P3_rub_recall_mean",
        "P3_forgetting", "P3_bwt", "P2_f1_mean", "P2_f1_std", "vs_ER", "learns_all", "learns_all_tuned",
        "default_P3_pooled_f1_mean", "train_time_s", "peak_mem_mb", "latency_ms", "P3_pooled_seeds",
    ]].rename(columns={
        "P3_pooled_f1_mean": "f1", "P3_pooled_f1_std": "f1_sd", "P3_mis_recall_mean": "mis", "P3_rub_recall_mean": "rub",
        "P3_forgetting": "forgetting", "P3_bwt": "bwt", "P2_f1_mean": "p2_f1", "P2_f1_std": "p2_sd", "vs_ER": "vs_er",
        "default_P3_pooled_f1_mean": "default_f1", "train_time_s": "time_s", "peak_mem_mb": "mem_mb",
        "P3_pooled_seeds": "seeds",
    }).sort_values("f1", ascending=False))
    for r in leaderboard:
        fam, idea = METHOD_INFO[r["method"]]
        r["family"] = fam
        r["idea"] = idea
    return {
        "n_methods": len(leaderboard),
        "friedman": {
            "S1_P3_26_methods": friedman_from_final(final, "11 P3 pump blocks x 26 methods"),
            "S3_P3_15_methods": friedman_from_final(final, "11 pump blocks x 15 methods", "## S3: domain-incremental, P3 pooled"),
            "S5_P3_15_methods": friedman_from_final(final, "11 pump blocks x 15 methods", "## S5: online stream"),
            "P7_14_methods": friedman_from_final(final, "11 pump blocks x 14 methods"),
        },
        "leaderboard": leaderboard,
        "robustness": records(pd.read_csv(AGG / "robustness_summary.csv")),
        "imbalance": records(pd.read_csv(AGG / "imbalance_summary.csv")),
        "buffer": records(pd.read_csv(AGG / "buffer_summary.csv")),
        "modality": records(pd.read_csv(AGG / "modality_summary.csv")),
        "tuning": tuning_block(),
        "audit": audit_block(),
    }


# ---------- upstream (team) results, from site/source ----------

def upstream_block():
    tables = SRC / "tables"
    studies = SRC / "studies"

    # Classical ML: feature-set table in the study note
    classical_text = (studies / "classical-ml.md").read_text(encoding="utf-8")
    classical = []
    for c in md_table_rows(classical_text, "## Results (leave-one-pump-out, pooled)"):
        if len(c) < 6:
            continue
        classical.append({"model": c[0], "features": c[1], "accuracy": num(c[2]), "macro_f1": num(c[3]),
                          "balanced_accuracy": num(c[4]), "normal_fpr": num(c[5])})

    # Transformers: results table in the study note
    tr_text = (studies / "transformers.md").read_text(encoding="utf-8")
    transformers = []
    for c in md_table_rows(tr_text, "## Results (leave-one-pump-out", "## Where the models look"):
        if len(c) < 6:
            continue
        transformers.append({"model": c[0], "accuracy": num(c[1]), "macro_f1": num(c[2]),
                             "balanced_accuracy": num(c[3]), "normal_fpr": num(c[4]), "misalignment": c[5]})

    # Few-shot: adaptation table in the study note (rows labelled by setting)
    fs_text = (studies / "few-shot.md").read_text(encoding="utf-8")
    fewshot_study = []
    for c in md_table_rows(fs_text, "## Results (leave-one-pump-out, pooled)"):
        if len(c) < 7:
            continue
        fewshot_study.append({"setting": c[0], "model": c[1], "macro_f1": num(c[2]), "accuracy": num(c[3]),
                              "balanced_accuracy": num(c[4]), "false_alarm": num(c[5]), "misalignment_recall": num(c[6])})

    fewshot_tables = []
    for r in read_csv_rows(tables / "fewshot_test.csv"):
        fewshot_tables.append({
            "setting": r["Setting"], "model": r["Method"],
            "accuracy": num(r["Accuracy"]), "macro_f1": num(r["macro-F1"]),
            "sd": num(r["± sd (seeds)"]) if "± sd (seeds)" in r else None,
            "balanced_accuracy": num(r["Balanced acc."]), "misalignment_recall": num(r["Misalignment recall"]),
        })

    # Integrated benchmark leaderboard (45 features, 3 seeds, LOPO)
    integrated = []
    for r in read_csv_rows(tables / "leaderboard_P3.csv"):
        f1, f1_sd = pm_split(r["Macro-F1"])
        acc, _ = pm_split(r["Acc"])
        integrated.append({
            "method": r["method"], "family": r["family"], "accuracy": acc, "macro_f1": f1, "macro_f1_sd": f1_sd,
            "balanced_accuracy": pm_split(r["Bal.Acc"])[0], "misalignment_recall": pm_split(r["Rec Misalign"])[0],
            "rubbing_recall": pm_split(r["Rec Rubbing"])[0],
        })
    integrated.sort(key=lambda r: -(r["macro_f1"] or 0))

    # Macro-F1 across paradigms (comparison section of the upstream README, two settings)
    readme = (SRC / "README-upstream.md").read_text(encoding="utf-8")
    comparison_none = []
    for c in md_table_rows(readme, "**No labelled spectra of the test pump**", "**5 labelled spectra"):
        if len(c) < 5:
            continue
        comparison_none.append({"paradigm": c[0], "model": c[1], "macro_f1": num(c[2]), "misalignment_recall": num(c[3]), "source": c[4]})
    comparison_5 = []
    for c in md_table_rows(readme, "**5 labelled spectra per class of the test pump**", "**Main observations**"):
        if len(c) < 5:
            continue
        comparison_5.append({"paradigm": c[0], "model": c[1], "macro_f1": num(c[2]), "misalignment_recall": num(c[3]), "source": c[4]})

    # Deployment
    mlops = []
    for r in read_csv_rows(tables / "mlops_benchmark.csv"):
        mlops.append({
            "paradigm": r["paradigm"], "model": r["model"], "input": r["input"],
            "accuracy": num(r["accuracy"]), "macro_f1": num(r["macro_f1"]),
            "misalignment_recall": num(r["recall_misalignment"]), "train_s_per_fold": num(r["train_s_per_fold"]),
            "params": num(r["params"]), "onnx_kb": num(r["onnx_kb"]),
            "latency_ms_per_sample_b256": num(r["lat_onnx_ms_per_sample_b256"]),
        })
    e2e = []
    for r in read_csv_rows(tables / "e2e_latency.csv"):
        e2e.append({"model": r["model"], "paradigm": r["paradigm"], "rest_p50_ms": num(r["rest_p50_ms"]),
                    "rest_p95_ms": num(r["rest_p95_ms"]), "throughput_rps": num(r["concurrent_throughput_rps"])})

    # Dataset composition per pump (upstream table)
    ds_rows = read_csv_rows(tables / "dataset_pump_by_class.csv")
    classes = ["Normal", "Unbalance", "Faulty sensor", "Rubbing", "Misalignment"]
    pumps = [int(r["esp_id"]) for r in ds_rows]
    counts = [[int(r[c]) for r in ds_rows] for c in classes]
    upstream_dataset = {
        "classes": classes, "pumps": pumps, "counts": counts,
        "class_totals": [sum(x) for x in counts],
        "pump_totals": [sum(counts[i][j] for i in range(len(classes))) for j in range(len(pumps))],
        "n_samples": sum(sum(x) for x in counts),
    }

    # Few-shot calibration per pump (P7) and low-data (P5) from the upstream tables
    p7 = [{"method": r["method"], "f1_none": num(r["F1 none"]), "f1_fewshot": num(r["F1 pbn+fewshot"])}
          for r in read_csv_rows(tables / "p7_calibration.csv")]
    p5 = [{"method": r["method"], "10": num(r["10"]), "25": num(r["25"]), "50": num(r["50"]), "100": num(r["100"])}
          for r in read_csv_rows(tables / "p5_lowdata_macro_f1.csv")]

    return {
        "classical": classical,
        "transformers": transformers,
        "fewshot_study": fewshot_study,
        "fewshot_tables": fewshot_tables,
        "integrated": integrated,
        "comparison_no_labels": comparison_none,
        "comparison_5_labels": comparison_5,
        "mlops": mlops,
        "e2e": e2e,
        "dataset": upstream_dataset,
        "p7": p7,
        "p5": p5,
    }


def main():
    final = (AGG / "FINAL_RESULTS.md").read_text(encoding="utf-8")
    data = {
        "upstream": upstream_block(),
        "continual": continual_block(final),
        "dataset_local": dataset_block_local(),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("window.ESP = " + json.dumps(data, indent=1, ensure_ascii=False) + ";\n", encoding="utf-8")
    up = data["upstream"]
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1024:.1f} KB): classical {len(up['classical'])}, "
          f"transformers {len(up['transformers'])}, integrated {len(up['integrated'])}, "
          f"comparison {len(up['comparison_no_labels'])}+{len(up['comparison_5_labels'])}, "
          f"continual {data['continual']['n_methods']} methods")


if __name__ == "__main__":
    main()
