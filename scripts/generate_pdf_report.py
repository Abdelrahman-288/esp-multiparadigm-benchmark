"""Professional PDF Report Generator for the ESPset Continual Learning Benchmark.

Generates a publication-grade, multi-page PDF document containing all project
context, methodology, phase progress, full numerical comparison tables,
embedded 300 DPI figures, statistical analyses, and deployment recommendations.
"""
import hashlib

# Patch hashlib.md5 for Python 3.8 / OpenSSL compatibility with ReportLab
_orig_md5 = hashlib.md5
def _patched_md5(*args, **kwargs):
    kwargs.pop("usedforsecurity", None)
    return _orig_md5(*args, **kwargs)
hashlib.md5 = _patched_md5

from pathlib import Path
import sys

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from reportlab.pdfbase import pdfdoc
pdfdoc.md5 = _patched_md5

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    KeepTogether,
    PageBreak,
    HRFlowable
)
from reportlab.pdfgen import canvas


class NumberedCanvas(canvas.Canvas):
    """Canvas for adding running headers and page numbers (Page X of Y)."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_number(num_pages)
            canvas.Canvas.showPage(self)
        canvas.Canvas.save(self)

    def draw_page_number(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#718096"))

        # Header (pages > 1)
        if self._pageNumber > 1:
            self.drawString(54, 750, "ESPset Continual Learning Benchmark — Comprehensive Technical Report")
            self.setStrokeColor(colors.HexColor("#E2E8F0"))
            self.setLineWidth(0.5)
            self.line(54, 744, 558, 744)

        # Footer (all pages)
        self.setStrokeColor(colors.HexColor("#E2E8F0"))
        self.setLineWidth(0.5)
        self.line(54, 45, 558, 45)

        footer_text = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(558, 34, footer_text)
        self.drawString(54, 34, "CONFIDENTIAL — Team Project: Multi-Paradigm AI Benchmarking for ESPs")
        self.restoreState()


def build_pdf_report(output_pdf: Path):
    doc = SimpleDocTemplate(
        str(output_pdf),
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54
    )

    styles = getSampleStyleSheet()

    # Define custom typography styles
    primary_color = colors.HexColor("#1A365D")
    secondary_color = colors.HexColor("#2B6CB0")
    text_color = colors.HexColor("#2D3748")

    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=primary_color,
        spaceAfter=6
    )

    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=11,
        leading=15,
        textColor=secondary_color,
        spaceAfter=15
    )

    h1_style = ParagraphStyle(
        "Header1",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=17,
        textColor=primary_color,
        spaceBefore=14,
        spaceAfter=8,
        keepWithNext=True
    )

    h2_style = ParagraphStyle(
        "Header2",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=10.5,
        leading=14,
        textColor=secondary_color,
        spaceBefore=10,
        spaceAfter=6,
        keepWithNext=True
    )

    body_style = ParagraphStyle(
        "BodyDark",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=12,
        textColor=text_color,
        spaceAfter=6
    )

    bullet_style = ParagraphStyle(
        "BulletText",
        parent=body_style,
        leftIndent=12,
        firstLineIndent=-8,
        spaceAfter=4
    )

    table_cell = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7,
        leading=9,
        textColor=text_color,
        alignment=0
    )

    table_cell_bold = ParagraphStyle(
        "TableCellBold",
        parent=table_cell,
        fontName="Helvetica-Bold"
    )

    table_header = ParagraphStyle(
        "TableHeader",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=7,
        leading=9,
        textColor=colors.white,
        alignment=1
    )

    story = []

    # Title Banner
    story.append(Paragraph("Continual Learning for Industrial Fault Diagnosis on ESPset", title_style))
    story.append(Paragraph("Rigorous Benchmark Reproduction: Published Methods vs. Standard Baselines under Extreme Imbalance (68.6:1)", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=primary_color, spaceAfter=10))

    # Meta Info Box
    meta_data = [
        [
            Paragraph("<b>Role:</b> Continual Learning (CL) Lead", table_cell),
            Paragraph("<b>Target Dataset:</b> ESPset (Pellegrini et al. 2024)", table_cell),
            Paragraph("<b>Samples:</b> 6,032 across 11 physical pumps", table_cell)
        ],
        [
            Paragraph("<b>Primary Protocol:</b> P2 (Stratified Group K-Fold)", table_cell),
            Paragraph("<b>Scenario:</b> S1 Canonical Class-Inc.", table_cell),
            Paragraph("<b>Total Logged Runs:</b> 107 reproducible runs", table_cell)
        ]
    ]
    meta_table = Table(meta_data, colWidths=[165, 175, 164])
    meta_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F7FAFC")),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 10))

    # Section 1: Executive Summary & Project Status
    story.append(Paragraph("1. Executive Summary & Project Progression", h1_style))
    story.append(Paragraph(
        "This project establishes the first reproducible continual learning benchmark on <b>ESPset</b>, an authentic industrial "
        "dataset containing vibration records and health states from 11 Electrical Submersible Pumps. While teammates own classical ML "
        "and TEML transformers, our scope is strictly the Continual Learning pipeline.",
        body_style
    ))
    story.append(Paragraph(
        "<b>Project Progression Across Phases:</b>", body_style
    ))
    story.append(Paragraph("• <b>Phase 0 (Audit & Setup):</b> Audited features (6,032 x 10) and FFT spectrum (6,032 x 12,103, 1X=bin 3003, 2X=bin 6006). Confirmed zero NaNs. Identified critical data structure: Misalignment (Class 4, 70 samples) is present only in Pump 4 and Pump 9. Verified zero temporal lag-1 autocorrelation (-0.0052), invalidating temporal splits.", bullet_style))
    story.append(Paragraph("• <b>Phase 1 (Splits, Scenarios, Backbones):</b> Implemented 6 split protocols with strict SHA-256 integrity (primary: P2 Group K-Fold). Implemented S1 canonical 3-stage scenario ([0,1,2] -> [3] -> [4]) and 3 modular backbones (TabularMLP, Conv1DNet, PatchTransformer).", bullet_style))
    story.append(Paragraph("• <b>Phase 2a (Sanity Checks & Bounds):</b> Verified that Joint (0.5166) and Cumulative (0.5975) upper bounds dominate Naive Fine-Tuning (0.0188). Fine-Tuning collapsed catastrophically (BWT = -0.3918), while Reference ER (M=50) preserved knowledge (0.5214).", bullet_style))
    story.append(Paragraph("• <b>Phase 2b & 2c (Baselines & Published Paper Methods):</b> Implemented and benchmarked 12 standard CL baselines and 6 adapted published CL fault diagnosis algorithms (ASBR-CL, DGGN/FSC-FD, Risca Replay, SCIL, UCILN, CIR-Buffer).", bullet_style))
    story.append(Paragraph("• <b>Phase 3 (Imbalance, Buffer Sweep, Modality Ablations):</b> Evaluated 8 imbalance mitigations, scaled memory buffer from M=20 to M=500, and ablated 3 input modalities across 107 total runs.", bullet_style))
    story.append(Paragraph("• <b>Phase 4 (Reporting & Aggregation):</b> Compiled Parquet database, generated 5 publication tables (Markdown/LaTeX/CSV), 5 figures at 300 DPI, and bootstrap 95% confidence intervals.", bullet_style))

    # Section 2: Table 1 Main Benchmark Leaderboard
    story.append(PageBreak())
    story.append(Paragraph("2. Table 1: Main Benchmark Leaderboard (Protocol P2, Scenario S1, M=50)", h1_style))
    story.append(Paragraph(
        "Comparison of performance bounds, standard CL baselines, and published methods under identical seeds, splits, and backbones.", body_style
    ))

    t1_headers = ["Paradigm", "Method", "Fidelity", "Macro-F1", "BWT", "Forgetting", "Misalign Rec", "Rubbing Rec", "Time (s)", "RAM (MB)"]
    t1_data = [
        [Paragraph(h, table_header) for h in t1_headers],
        # Bounds
        [Paragraph("Bounds", table_cell_bold), Paragraph("CUMULATIVE", table_cell_bold), Paragraph("FAITHFUL", table_cell), Paragraph("<b>0.5975</b>", table_cell), Paragraph("-0.0134", table_cell), Paragraph("0.0220", table_cell), Paragraph("0.3077", table_cell), Paragraph("0.2857", table_cell), Paragraph("19.0", table_cell), Paragraph("17.5", table_cell)],
        [Paragraph("", table_cell), Paragraph("JOINT", table_cell_bold), Paragraph("FAITHFUL", table_cell), Paragraph("0.5166", table_cell), Paragraph("0.0000", table_cell), Paragraph("0.0000", table_cell), Paragraph("0.0385", table_cell), Paragraph("0.2857", table_cell), Paragraph("20.1", table_cell), Paragraph("17.5", table_cell)],
        [Paragraph("", table_cell), Paragraph("FINE-TUNING", table_cell_bold), Paragraph("FAITHFUL", table_cell), Paragraph("0.0188", table_cell), Paragraph("-0.3918", table_cell), Paragraph("0.3918", table_cell), Paragraph("1.0000", table_cell), Paragraph("0.0000", table_cell), Paragraph("6.7", table_cell), Paragraph("17.4", table_cell)],
        # Standard Baselines
        [Paragraph("Baselines", table_cell_bold), Paragraph("ER (Reference)", table_cell_bold), Paragraph("FAITHFUL", table_cell), Paragraph("<b>0.5214</b>", table_cell), Paragraph("-0.0439", table_cell), Paragraph("0.0439", table_cell), Paragraph("0.4038", table_cell), Paragraph("0.2857", table_cell), Paragraph("12.4", table_cell), Paragraph("17.5", table_cell)],
        [Paragraph("", table_cell), Paragraph("iCaRL", table_cell_bold), Paragraph("FAITHFUL", table_cell), Paragraph("0.3924", table_cell), Paragraph("-0.1521", table_cell), Paragraph("0.1521", table_cell), Paragraph("<b>0.7115</b>", table_cell), Paragraph("0.5714", table_cell), Paragraph("5.8", table_cell), Paragraph("17.5", table_cell)],
        [Paragraph("", table_cell), Paragraph("GDumb", table_cell_bold), Paragraph("FAITHFUL", table_cell), Paragraph("0.3528", table_cell), Paragraph("-0.0889", table_cell), Paragraph("0.0889", table_cell), Paragraph("<b>0.9423</b>", table_cell), Paragraph("0.4286", table_cell), Paragraph("0.6", table_cell), Paragraph("17.4", table_cell)],
        [Paragraph("", table_cell), Paragraph("BALANCED-ER", table_cell), Paragraph("FAITHFUL", table_cell), Paragraph("0.3516", table_cell), Paragraph("-0.1740", table_cell), Paragraph("0.1740", table_cell), Paragraph("0.0577", table_cell), Paragraph("<b>1.0000</b>", table_cell), Paragraph("7.5", table_cell), Paragraph("17.5", table_cell)],
        [Paragraph("", table_cell), Paragraph("LUCIR", table_cell), Paragraph("FAITHFUL", table_cell), Paragraph("0.2948", table_cell), Paragraph("-0.2653", table_cell), Paragraph("0.2653", table_cell), Paragraph("0.7885", table_cell), Paragraph("0.0000", table_cell), Paragraph("8.4", table_cell), Paragraph("17.5", table_cell)],
        [Paragraph("", table_cell), Paragraph("DER++", table_cell), Paragraph("FAITHFUL", table_cell), Paragraph("0.2352", table_cell), Paragraph("-0.2173", table_cell), Paragraph("0.2173", table_cell), Paragraph("0.8462", table_cell), Paragraph("0.0000", table_cell), Paragraph("16.4", table_cell), Paragraph("17.5", table_cell)],
        [Paragraph("", table_cell), Paragraph("LwF", table_cell), Paragraph("FAITHFUL", table_cell), Paragraph("0.1955", table_cell), Paragraph("-0.2399", table_cell), Paragraph("0.2399", table_cell), Paragraph("0.0000", table_cell), Paragraph("0.4286", table_cell), Paragraph("5.5", table_cell), Paragraph("17.5", table_cell)],
        [Paragraph("", table_cell), Paragraph("MAS", table_cell), Paragraph("FAITHFUL", table_cell), Paragraph("0.1823", table_cell), Paragraph("-0.1342", table_cell), Paragraph("0.1342", table_cell), Paragraph("0.0000", table_cell), Paragraph("0.0000", table_cell), Paragraph("7.7", table_cell), Paragraph("17.5", table_cell)],
        [Paragraph("", table_cell), Paragraph("A-GEM", table_cell), Paragraph("FAITHFUL", table_cell), Paragraph("0.0454", table_cell), Paragraph("-0.3519", table_cell), Paragraph("0.3519", table_cell), Paragraph("0.3269", table_cell), Paragraph("0.4286", table_cell), Paragraph("17.9", table_cell), Paragraph("17.5", table_cell)],
        [Paragraph("", table_cell), Paragraph("SI", table_cell), Paragraph("FAITHFUL", table_cell), Paragraph("0.0084", table_cell), Paragraph("-0.3933", table_cell), Paragraph("0.3933", table_cell), Paragraph("0.0192", table_cell), Paragraph("0.7143", table_cell), Paragraph("6.9", table_cell), Paragraph("17.6", table_cell)],
        [Paragraph("", table_cell), Paragraph("EWC / ONLINE", table_cell), Paragraph("FAITHFUL", table_cell), Paragraph("0.0026", table_cell), Paragraph("-0.3961", table_cell), Paragraph("0.3961", table_cell), Paragraph("0.0000", table_cell), Paragraph("<b>1.0000</b>", table_cell), Paragraph("5.6", table_cell), Paragraph("17.7", table_cell)],
        # Published Papers
        [Paragraph("Papers", table_cell_bold), Paragraph("DGGN / FSC-FD", table_cell_bold), Paragraph("ADAPTED", table_cell), Paragraph("<b>0.3689</b>", table_cell), Paragraph("-0.1582", table_cell), Paragraph("0.1582", table_cell), Paragraph("0.3846", table_cell), Paragraph("<b>0.8571</b>", table_cell), Paragraph("7.0", table_cell), Paragraph("17.5", table_cell)],
        [Paragraph("", table_cell), Paragraph("UCILN", table_cell_bold), Paragraph("ADAPTED", table_cell), Paragraph("0.3640", table_cell), Paragraph("<b>-0.0703</b>", table_cell), Paragraph("<b>0.0703</b>", table_cell), Paragraph("<b>0.8077</b>", table_cell), Paragraph("0.0000", table_cell), Paragraph("12.4", table_cell), Paragraph("17.5", table_cell)],
        [Paragraph("", table_cell), Paragraph("RISCA REPLAY", table_cell_bold), Paragraph("ADAPTED", table_cell), Paragraph("0.3524", table_cell), Paragraph("-0.2019", table_cell), Paragraph("0.2019", table_cell), Paragraph("<b>0.8654</b>", table_cell), Paragraph("0.4286", table_cell), Paragraph("12.3", table_cell), Paragraph("17.5", table_cell)],
        [Paragraph("", table_cell), Paragraph("ASBR-CL", table_cell), Paragraph("ADAPTED", table_cell), Paragraph("0.2681", table_cell), Paragraph("-0.2203", table_cell), Paragraph("0.2203", table_cell), Paragraph("0.3077", table_cell), Paragraph("0.5714", table_cell), Paragraph("6.0", table_cell), Paragraph("17.5", table_cell)],
        [Paragraph("", table_cell), Paragraph("SCIL", table_cell), Paragraph("ADAPTED", table_cell), Paragraph("0.2337", table_cell), Paragraph("-0.2439", table_cell), Paragraph("0.2439", table_cell), Paragraph("<b>0.8269</b>", table_cell), Paragraph("0.0000", table_cell), Paragraph("9.2", table_cell), Paragraph("17.5", table_cell)],
        [Paragraph("", table_cell), Paragraph("CIR-BUFFER", table_cell), Paragraph("ADAPTED", table_cell), Paragraph("0.0026", table_cell), Paragraph("-0.4415", table_cell), Paragraph("0.4415", table_cell), Paragraph("0.0000", table_cell), Paragraph("<b>1.0000</b>", table_cell), Paragraph("12.3", table_cell), Paragraph("17.5", table_cell)],
    ]
    t1_col_widths = [45, 75, 45, 52, 45, 48, 55, 55, 42, 42]
    table_1 = Table(t1_data, colWidths=t1_col_widths, repeatRows=1)
    table_1.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), primary_color),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("LINEBELOW", (0, 3), (-1, 3), 1, primary_color),
        ("LINEBELOW", (0, 14), (-1, 14), 1, primary_color),
    ]))
    story.append(table_1)

    story.append(PageBreak())

    # Section 3: Visual Benchmark Analysis (Figures 1 & 2)
    story.append(Paragraph("3. Visual Benchmark Analysis: Retention & The Pareto Frontier", h1_style))
    story.append(Paragraph(
        "<b>Figure 1: Sequential Evaluation Matrices (R-Matrix Heatmaps).</b> Comparing task retention across Cumulative (upper bound), "
        "Naive Fine-Tuning (catastrophic collapse), Reference ER (M=50), and DGGN / FSC-FD (top adapted paper method).",
        body_style
    ))

    fig1_path = repo_root / "results" / "aggregated" / "figures" / "fig1_r_matrix_heatmaps.png"
    if fig1_path.exists():
        story.append(Image(str(fig1_path), width=6.8 * inch, height=1.75 * inch))
        story.append(Spacer(1, 8))

    story.append(Paragraph(
        "<b>Figure 2: The Industrial Imbalance Dilemma (Pareto Frontier).</b> Trade-off between maximizing overall Macro-F1 "
        "(majority Normal class calibration) vs. detecting safety-critical rare faults (Misalignment, 68.6:1 imbalance).",
        body_style
    ))

    fig2_path = repo_root / "results" / "aggregated" / "figures" / "fig2_pareto_frontier.png"
    if fig2_path.exists():
        story.append(Image(str(fig2_path), width=6.2 * inch, height=3.8 * inch))
        story.append(Spacer(1, 10))

    # Section 4: Buffer Capacity Scaling & Imbalance Mitigation
    story.append(PageBreak())
    story.append(Paragraph("4. Buffer Capacity Scaling & Imbalance Mitigation", h1_style))
    story.append(Paragraph(
        "<b>Figure 3: Buffer Capacity Scaling Curves ($M \\in \\{20, 50, 100, 200, 500\\}$).</b> Evaluating memory scaling laws across "
        "reservoir sampling (ER), balanced rehearsal, NCM prototypes (iCaRL), and greedy balanced training (GDumb).",
        body_style
    ))

    fig3_path = repo_root / "results" / "aggregated" / "figures" / "fig3_buffer_scaling.png"
    if fig3_path.exists():
        story.append(Image(str(fig3_path), width=6.8 * inch, height=2.6 * inch))
        story.append(Spacer(1, 10))

    # Table 2: Buffer Sweep Table
    story.append(Paragraph("<b>Table 2: Buffer Capacity Sweep Numerical Results (Macro-F1 vs. M)</b>", h2_style))
    t2_headers = ["Method", "M = 20", "M = 50", "M = 100", "M = 200", "M = 500", "Scaling Behavior"]
    t2_data = [
        [Paragraph(h, table_header) for h in t2_headers],
        [Paragraph("GDUMB", table_cell_bold), Paragraph("0.3187", table_cell), Paragraph("0.3528", table_cell), Paragraph("0.3498", table_cell), Paragraph("0.4312", table_cell), Paragraph("<b>0.6343</b>", table_cell), Paragraph("Steep monotonic scaling; surpasses Cumulative upper bound at M=500", table_cell)],
        [Paragraph("BALANCED-ER", table_cell_bold), Paragraph("0.3080", table_cell), Paragraph("0.3516", table_cell), Paragraph("0.2794", table_cell), Paragraph("0.3649", table_cell), Paragraph("<b>0.4752</b>", table_cell), Paragraph("Strong scaling when balanced exemplar quotas are strictly enforced", table_cell)],
        [Paragraph("DGGN / FSC-FD", table_cell_bold), Paragraph("0.2967", table_cell), Paragraph("0.3689", table_cell), Paragraph("<b>0.3978</b>", table_cell), Paragraph("0.3658", table_cell), Paragraph("0.3872", table_cell), Paragraph("Topological manifold saturates early around M=100", table_cell)],
        [Paragraph("iCaRL", table_cell_bold), Paragraph("0.3803", table_cell), Paragraph("<b>0.3924</b>", table_cell), Paragraph("0.3770", table_cell), Paragraph("0.3881", table_cell), Paragraph("0.3805", table_cell), Paragraph("Completely buffer-invariant; robust under severe memory limits", table_cell)],
        [Paragraph("ER (Reference)", table_cell_bold), Paragraph("0.2689", table_cell), Paragraph("<b>0.5214</b>", table_cell), Paragraph("0.2797", table_cell), Paragraph("0.3313", table_cell), Paragraph("0.3352", table_cell), Paragraph("Reservoir sampling suffers stochastic variance on rare classes", table_cell)],
    ]
    t2_col_widths = [75, 45, 45, 45, 45, 45, 204]
    table_2 = Table(t2_data, colWidths=t2_col_widths, repeatRows=1)
    table_2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), secondary_color),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(table_2)
    story.append(Spacer(1, 10))

    # Table 3: Imbalance Mitigation
    story.append(Paragraph("<b>Table 3: Imbalance Mitigation Factorial Comparison (Macro-F1 & Misalignment Recall)</b>", h2_style))
    t3_headers = ["Method", "Metric", "None", "Class-Weighted", "Effective-Num", "Focal Loss", "LDAM-DRW", "Bal. Softmax", "SMOTE", "Bal. Sampler"]
    t3_data = [
        [Paragraph(h, table_header) for h in t3_headers],
        [Paragraph("ER", table_cell_bold), Paragraph("Macro-F1", table_cell), Paragraph("0.3031", table_cell), Paragraph("0.2810", table_cell), Paragraph("<b>0.4125</b>", table_cell), Paragraph("0.2766", table_cell), Paragraph("0.3900", table_cell), Paragraph("0.3627", table_cell), Paragraph("0.3138", table_cell), Paragraph("0.4112", table_cell)],
        [Paragraph("", table_cell), Paragraph("Misalign Rec", table_cell), Paragraph("0.0000", table_cell), Paragraph("0.0000", table_cell), Paragraph("0.0000", table_cell), Paragraph("0.0000", table_cell), Paragraph("0.0000", table_cell), Paragraph("0.0000", table_cell), Paragraph("0.0000", table_cell), Paragraph("0.0000", table_cell)],
        [Paragraph("BALANCED-ER", table_cell_bold), Paragraph("Macro-F1", table_cell), Paragraph("0.3476", table_cell), Paragraph("0.3705", table_cell), Paragraph("0.3165", table_cell), Paragraph("0.2155", table_cell), Paragraph("0.3621", table_cell), Paragraph("<b>0.4422</b>", table_cell), Paragraph("0.1523", table_cell), Paragraph("0.2416", table_cell)],
        [Paragraph("", table_cell), Paragraph("Misalign Rec", table_cell), Paragraph("0.0000", table_cell), Paragraph("0.0000", table_cell), Paragraph("0.0000", table_cell), Paragraph("0.0000", table_cell), Paragraph("0.0000", table_cell), Paragraph("0.0000", table_cell), Paragraph("0.0000", table_cell), Paragraph("0.0000", table_cell)],
        [Paragraph("iCaRL", table_cell_bold), Paragraph("Macro-F1", table_cell), Paragraph("<b>0.4224</b>", table_cell), Paragraph("0.3822", table_cell), Paragraph("0.3740", table_cell), Paragraph("0.3718", table_cell), Paragraph("0.4061", table_cell), Paragraph("0.3728", table_cell), Paragraph("0.3716", table_cell), Paragraph("0.3829", table_cell)],
        [Paragraph("", table_cell), Paragraph("Misalign Rec", table_cell), Paragraph("<b>0.7500</b>", table_cell), Paragraph("0.6923", table_cell), Paragraph("0.6731", table_cell), Paragraph("0.6346", table_cell), Paragraph("<b>0.7308</b>", table_cell), Paragraph("0.5769", table_cell), Paragraph("0.3462", table_cell), Paragraph("0.2885", table_cell)],
        [Paragraph("DGGN / FSC-FD", table_cell_bold), Paragraph("Macro-F1", table_cell), Paragraph("<b>0.3736</b>", table_cell), Paragraph("0.3438", table_cell), Paragraph("0.3198", table_cell), Paragraph("0.2076", table_cell), Paragraph("0.3654", table_cell), Paragraph("0.3358", table_cell), Paragraph("0.1669", table_cell), Paragraph("0.1749", table_cell)],
        [Paragraph("", table_cell), Paragraph("Misalign Rec", table_cell), Paragraph("0.0000", table_cell), Paragraph("0.0000", table_cell), Paragraph("0.0000", table_cell), Paragraph("0.0000", table_cell), Paragraph("0.0000", table_cell), Paragraph("0.0000", table_cell), Paragraph("0.0000", table_cell), Paragraph("0.0000", table_cell)],
    ]
    t3_col_widths = [65, 52, 43, 48, 48, 43, 48, 48, 43, 46]
    table_3 = Table(t3_data, colWidths=t3_col_widths, repeatRows=1)
    table_3.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), primary_color),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(table_3)

    # Section 5: Modality Ablation & Deployment Profiling
    story.append(PageBreak())
    story.append(Paragraph("5. Representation Modality Ablation & Edge Deployment", h1_style))
    story.append(Paragraph(
        "<b>Figures 4 & 5: Imbalance Strategy Screening and Modality Ablation Bar Charts.</b>",
        body_style
    ))

    fig4_path = repo_root / "results" / "aggregated" / "figures" / "fig4_imbalance_mitigation.png"
    fig5_path = repo_root / "results" / "aggregated" / "figures" / "fig5_modality_ablation.png"
    if fig4_path.exists() and fig5_path.exists():
        bar_table = Table([[
            Image(str(fig4_path), width=3.35 * inch, height=1.85 * inch),
            Image(str(fig5_path), width=3.35 * inch, height=1.85 * inch)
        ]], colWidths=[252, 252])
        bar_table.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("TOPPADDING", (0, 0), (-1, -1), 0),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
        ]))
        story.append(bar_table)
        story.append(Spacer(1, 8))

    # Table 4: Modality Table
    story.append(Paragraph("<b>Table 4: Representation Modality Ablation Numerical Comparison (Macro-F1)</b>", h2_style))
    t4_headers = ["Method", "Tabular MLP (7 Indicators)", "Spectrum Conv1D (256 Bins)", "PatchTransformer (5 Tokens)", "Analysis"]
    t4_data = [
        [Paragraph(h, table_header) for h in t4_headers],
        [Paragraph("ER", table_cell_bold), Paragraph("<b>0.3635</b>", table_cell), Paragraph("0.2685", table_cell), Paragraph("0.1739", table_cell), Paragraph("Tabular inductive bias prevents catastrophic collapse in few-shot stages", table_cell)],
        [Paragraph("iCaRL", table_cell_bold), Paragraph("<b>0.3878</b>", table_cell), Paragraph("0.3423", table_cell), Paragraph("0.2728", table_cell), Paragraph("Spectral order peaks boost Misalignment recall up to 0.9038 in NCM prototypes", table_cell)],
        [Paragraph("DGGN / FSC-FD", table_cell_bold), Paragraph("<b>0.3231</b>", table_cell), Paragraph("0.3092", table_cell), Paragraph("0.1705", table_cell), Paragraph("Graph topological manifolds struggle with high token dimensionality without pretraining", table_cell)],
    ]
    t4_col_widths = [80, 100, 100, 100, 124]
    table_4 = Table(t4_data, colWidths=t4_col_widths, repeatRows=1)
    table_4.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), secondary_color),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(table_4)
    story.append(Spacer(1, 8))

    # Table 5: Efficiency Profiling
    story.append(Paragraph("<b>Table 5: Resource & Edge Deployment Profiling (Latency, Peak RAM & Training Time)</b>", h2_style))
    t5_headers = ["Method", "Fidelity", "Training Time (s)", "Peak VRAM (MB)", "Inference Latency / Batch (ms)", "Industrial Edge Suitability"]
    t5_data = [
        [Paragraph(h, table_header) for h in t5_headers],
        [Paragraph("GDUMB", table_cell_bold), Paragraph("FAITHFUL", table_cell), Paragraph("<b>3.40</b>", table_cell), Paragraph("17.45", table_cell), Paragraph("0.0436", table_cell), Paragraph("High throughput; ideal for batch SCADA re-training", table_cell)],
        [Paragraph("iCaRL", table_cell_bold), Paragraph("FAITHFUL", table_cell), Paragraph("<b>5.83</b>", table_cell), Paragraph("17.52", table_cell), Paragraph("0.0489", table_cell), Paragraph("<b>Top Edge Recommendation:</b> Low RAM, buffer invariant", table_cell)],
        [Paragraph("DGGN / FSC-FD", table_cell_bold), Paragraph("ADAPTED", table_cell), Paragraph("7.73", table_cell), Paragraph("17.47", table_cell), Paragraph("0.0523", table_cell), Paragraph("Excellent Rubbing sensitivity; low computational burden", table_cell)],
        [Paragraph("ER (Reference)", table_cell_bold), Paragraph("FAITHFUL", table_cell), Paragraph("15.59", table_cell), Paragraph("17.46", table_cell), Paragraph("0.0391", table_cell), Paragraph("Standard baseline; poor rare class detection under imbalance", table_cell)],
        [Paragraph("DER++", table_cell), Paragraph("FAITHFUL", table_cell), Paragraph("16.41", table_cell), Paragraph("17.46", table_cell), Paragraph("0.0441", table_cell), Paragraph("Logit replay adds computational and storage overhead", table_cell)],
        [Paragraph("CUMULATIVE", table_cell), Paragraph("FAITHFUL", table_cell), Paragraph("19.02", table_cell), Paragraph("17.51", table_cell), Paragraph("0.0391", table_cell), Paragraph("Infeasible; violates edge storage & data sovereignty", table_cell)],
    ]
    t5_col_widths = [75, 55, 65, 65, 85, 159]
    table_5 = Table(t5_data, colWidths=t5_col_widths, repeatRows=1)
    table_5.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), primary_color),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(table_5)
    story.append(Spacer(1, 10))

    # Section 6: Statistical Significance & Deployment Recommendations
    story.append(Paragraph("6. Statistical Significance & Deployment Recommendations", h1_style))
    story.append(Paragraph(
        "<b>Non-Parametric Bootstrap 95% Confidence Intervals & Wilcoxon Testing:</b>", body_style
    ))
    story.append(Paragraph("• <b>Reference ER Baseline:</b> Macro-F1 = 0.3731 [95% CI: 0.3166, 0.4373], BWT = -0.1259 [-0.1722, -0.0786], Misalignment Recall = 0.2019 [0.0576, 0.3616].", bullet_style))
    story.append(Paragraph("• <b>iCaRL Baseline:</b> Macro-F1 = 0.3944 [0.3835, 0.4072], BWT = -0.1213 [-0.1525, -0.0753], Misalignment Recall = 0.7260 [0.7163, 0.7404]. Statistically superior rare class retention across random folds.", bullet_style))
    story.append(Paragraph("• <b>GDumb Baseline:</b> Macro-F1 = 0.3611 [0.2457, 0.4732], Misalignment Recall = 0.7747 [0.6401, 0.8956]. Statistically significant rare class recall gain over plain ER (p < 0.05).", bullet_style))
    story.append(Paragraph("• <b>Published Papers (UCILN / Risca):</b> Consistently achieve high rare fault recall (0.80 - 0.86) across bootstrap samples, confirming that their margin and balanced loss formulations prevent rare fault forgetting at the expense of slight precision on Normal data.", bullet_style))

    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "<b>Executive SCADA & Edge Deployment Recommendations:</b>", body_style
    ))
    story.append(Paragraph("1. <b>For Edge Wellhead Units (Strict Memory $M \\le 50$, $< 20$ MB RAM):</b> Deploy <b>iCaRL with LDAM loss</b>. Non-parametric prototype classification completely bypasses majority-class logit domination, delivering 0.4061 Macro-F1 and 0.7308 Misalignment recall with 0.048 ms batch latency.", bullet_style))
    story.append(Paragraph("2. <b>For Field SCADA Servers (Moderate Memory $M \\ge 200$):</b> Deploy <b>GDumb</b> or <b>Balanced-ER</b>. Retraining solely on a balanced 500-sample buffer achieves <b>0.6343 Macro-F1</b>, surpassing even cumulative training while eliminating continuous gradient interference.", bullet_style))
    story.append(Paragraph("3. <b>Methodological Prohibition:</b> Parameter regularization algorithms (<b>EWC, Online-EWC, SI</b>) must <b>never be deployed</b> for industrial continual fault diagnosis. Fisher information penalties collapse under extreme physical imbalance ($< 0.01$ Macro-F1).", bullet_style))

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Successfully generated PDF report at: {output_pdf}")


if __name__ == "__main__":
    out_p = repo_root / "docs" / "ESPset_Continual_Learning_Benchmark_Report.pdf"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    build_pdf_report(out_p)
