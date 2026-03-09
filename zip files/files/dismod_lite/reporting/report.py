"""
report.py — generate a professional PDF diagnostic report using ReportLab.

Structure
---------
Page 1 : Title page with run metadata
Page 2 : Input summary & validation issues
Page 3 : Results table (first 30 rows shown; full data appended as note)
Page 4+: Diagnostic plots (one plot per page)
Last   : Study harmonization summary (if study data was provided)
"""

from __future__ import annotations
import io
import datetime
from typing import Optional

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image, PageBreak, HRFlowable,
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT


# ---------------------------------------------------------------------------
# Colours
# ---------------------------------------------------------------------------
PRIMARY   = colors.HexColor("#2196F3")
DARK      = colors.HexColor("#1A237E")
LIGHT_BG  = colors.HexColor("#F5F7FA")
SUCCESS   = colors.HexColor("#4CAF50")
WARNING   = colors.HexColor("#FF9800")
DANGER    = colors.HexColor("#F44336")
GREY      = colors.HexColor("#757575")
LIGHT_GREY = colors.HexColor("#EEEEEE")


# ---------------------------------------------------------------------------
# Style sheet
# ---------------------------------------------------------------------------
def _make_styles():
    base = getSampleStyleSheet()
    styles = {
        "title": ParagraphStyle(
            "ReportTitle", fontSize=26, leading=32,
            textColor=DARK, alignment=TA_CENTER, spaceAfter=6,
        ),
        "subtitle": ParagraphStyle(
            "Subtitle", fontSize=13, leading=18,
            textColor=GREY, alignment=TA_CENTER, spaceAfter=20,
        ),
        "section": ParagraphStyle(
            "Section", fontSize=13, leading=16,
            textColor=PRIMARY, spaceBefore=14, spaceAfter=6,
            fontName="Helvetica-Bold",
        ),
        "body": ParagraphStyle(
            "Body", fontSize=9, leading=13,
            textColor=colors.black, spaceAfter=4,
        ),
        "small": ParagraphStyle(
            "Small", fontSize=8, leading=11,
            textColor=GREY,
        ),
        "warning": ParagraphStyle(
            "Warning", fontSize=9, leading=13,
            textColor=WARNING,
        ),
        "error": ParagraphStyle(
            "Error", fontSize=9, leading=13,
            textColor=DANGER,
        ),
        "ok": ParagraphStyle(
            "OK", fontSize=9, leading=13,
            textColor=SUCCESS,
        ),
    }
    return styles


# ---------------------------------------------------------------------------
# Helper: matplotlib Figure → ReportLab Image
# ---------------------------------------------------------------------------
def _fig_to_rl_image(fig: plt.Figure, width_cm: float = 16, dpi: int = 150) -> Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    img = Image(buf)
    aspect = img.imageHeight / img.imageWidth
    img_w = width_cm * cm
    img.drawWidth  = img_w
    img.drawHeight = img_w * aspect
    return img


# ---------------------------------------------------------------------------
# Helper: pandas DataFrame → ReportLab Table
# ---------------------------------------------------------------------------
def _df_to_rl_table(df: pd.DataFrame, max_rows: int = 35) -> Table:
    display = df.head(max_rows)
    header  = [str(c) for c in display.columns]
    rows    = [[_fmt(v) for v in row] for row in display.itertuples(index=False)]
    data    = [header] + rows

    col_widths = [max(2.5, 16 / len(header))] * len(header)
    col_widths = [w * cm for w in col_widths]

    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND",  (0, 0), (-1, 0),  PRIMARY),
        ("TEXTCOLOR",   (0, 0), (-1, 0),  colors.white),
        ("FONTNAME",    (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTSIZE",    (0, 0), (-1, -1), 7.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
        ("GRID",        (0, 0), (-1, -1), 0.3, LIGHT_GREY),
        ("ALIGN",       (0, 0), (-1, -1), "CENTER"),
        ("VALIGN",      (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING",  (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 3),
    ]))
    return t


def _fmt(v) -> str:
    if pd.isna(v):
        return "—"
    if isinstance(v, float):
        return f"{v:.5g}"
    return str(v)


# ---------------------------------------------------------------------------
# Main report builder
# ---------------------------------------------------------------------------
def build_report(
    output_path: str,
    results_df: pd.DataFrame,
    derived_params: list[str],
    residuals_df: Optional[pd.DataFrame],
    validation_summary: str,
    figures: dict[str, plt.Figure],
    harmonized_df: Optional[pd.DataFrame] = None,
    harmony_summary_df: Optional[pd.DataFrame] = None,
    run_label: str = "DisMod-Lite Analysis",
) -> str:
    """
    Build and save the PDF report.

    Parameters
    ----------
    output_path      : file path to write the PDF
    results_df       : solver output DataFrame
    derived_params   : list of parameter names that were computed (not supplied)
    residuals_df     : consistency residuals DataFrame (may be None)
    validation_summary : string from ValidationResult.summary()
    figures          : dict of name → matplotlib Figure  (already closed after use)
    harmonized_df    : study harmonization results (optional)
    harmony_summary_df : per-parameter fit summary (optional)
    run_label        : title shown on cover page

    Returns
    -------
    str : path to the saved PDF
    """
    styles = _make_styles()
    doc    = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        leftMargin=2*cm, rightMargin=2*cm,
        topMargin=2.5*cm, bottomMargin=2.5*cm,
    )
    story  = []
    W      = A4[0] - 4*cm   # usable width

    ts = datetime.datetime.now().strftime("%d %B %Y  %H:%M")

    # ══════════════════════════════════════════════════════════════════
    # COVER
    # ══════════════════════════════════════════════════════════════════
    story.append(Spacer(1, 3*cm))
    story.append(Paragraph("DisMod-Lite", styles["title"]))
    story.append(Paragraph("Epidemiological Parameter Estimation Report", styles["subtitle"]))
    story.append(HRFlowable(width=W, color=PRIMARY, thickness=1.5))
    story.append(Spacer(1, 0.5*cm))
    story.append(Paragraph(run_label, styles["subtitle"]))
    story.append(Spacer(1, 0.3*cm))
    story.append(Paragraph(f"Generated: {ts}", styles["small"]))
    story.append(Spacer(1, 1*cm))

    # Quick stats box
    n_ages   = len(results_df)
    n_known  = sum(1 for p in ["prevalence","incidence","remission",
                               "excess_mortality","background_mortality"]
                   if p in results_df and not results_df[p].isna().all())
    n_solved = len(derived_params)

    meta_data = [
        ["Age range",       f"{int(results_df['age'].min())} – {int(results_df['age'].max())} years"],
        ["Age points",      str(n_ages)],
        ["Known parameters", str(n_known - n_solved)],
        ["Derived parameters", f"{n_solved}  ({', '.join(derived_params) or 'none'})"],
    ]
    if harmonized_df is not None and not harmonized_df.empty:
        meta_data.append(["Study observations", str(len(harmonized_df))])

    meta_t = Table(meta_data, colWidths=[6*cm, 9*cm])
    meta_t.setStyle(TableStyle([
        ("BACKGROUND",  (0, 0), (0, -1), LIGHT_BG),
        ("FONTNAME",    (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE",    (0, 0), (-1, -1), 9),
        ("GRID",        (0, 0), (-1, -1), 0.3, LIGHT_GREY),
        ("TOPPADDING",  (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING",(0, 0),(-1, -1), 5),
    ]))
    story.append(meta_t)
    story.append(PageBreak())

    # ══════════════════════════════════════════════════════════════════
    # SECTION 1: Validation
    # ══════════════════════════════════════════════════════════════════
    story.append(Paragraph("1. Input Validation", styles["section"]))
    story.append(HRFlowable(width=W, color=PRIMARY, thickness=0.5))
    story.append(Spacer(1, 0.3*cm))

    for line in validation_summary.split("\n"):
        line = line.strip()
        if not line:
            continue
        if line.startswith("❌"):
            story.append(Paragraph(line, styles["error"]))
        elif line.startswith("⚠️"):
            story.append(Paragraph(line, styles["warning"]))
        elif line.startswith("✅"):
            story.append(Paragraph(line, styles["ok"]))
        else:
            story.append(Paragraph(line, styles["body"]))

    story.append(PageBreak())

    # ══════════════════════════════════════════════════════════════════
    # SECTION 2: Results table
    # ══════════════════════════════════════════════════════════════════
    story.append(Paragraph("2. Results Table", styles["section"]))
    story.append(HRFlowable(width=W, color=PRIMARY, thickness=0.5))
    story.append(Spacer(1, 0.3*cm))
    story.append(Paragraph(
        f"Showing first 35 of {len(results_df)} age rows. "
        "Derived parameters are marked with (*).",
        styles["small"],
    ))
    story.append(Spacer(1, 0.2*cm))

    # Mark derived cols
    display = results_df.copy()
    display.columns = [
        f"{c} (*)" if c in derived_params else c
        for c in display.columns
    ]
    # Round for display
    for col in display.select_dtypes("float").columns:
        display[col] = display[col].round(6)

    story.append(_df_to_rl_table(display, max_rows=35))
    story.append(PageBreak())

    # ══════════════════════════════════════════════════════════════════
    # SECTION 3: Consistency residuals
    # ══════════════════════════════════════════════════════════════════
    if residuals_df is not None and not residuals_df.empty:
        story.append(Paragraph("3. Consistency Residuals", styles["section"]))
        story.append(HRFlowable(width=W, color=PRIMARY, thickness=0.5))
        story.append(Spacer(1, 0.3*cm))

        max_err = residuals_df["relative_error"].max()
        mean_err = residuals_df["relative_error"].mean()
        story.append(Paragraph(
            f"Max relative error: {max_err:.2e} | Mean relative error: {mean_err:.2e}",
            styles["body"],
        ))
        story.append(Spacer(1, 0.2*cm))
        story.append(_df_to_rl_table(residuals_df.round(8), max_rows=35))
        story.append(PageBreak())

    # ══════════════════════════════════════════════════════════════════
    # SECTION 4: Diagnostic plots
    # ══════════════════════════════════════════════════════════════════
    section_num = 4
    story.append(Paragraph(f"{section_num}. Diagnostic Plots", styles["section"]))
    story.append(HRFlowable(width=W, color=PRIMARY, thickness=0.5))

    for name, fig in figures.items():
        story.append(Spacer(1, 0.4*cm))
        story.append(Paragraph(name.replace("_", " ").title(), styles["body"]))
        story.append(_fig_to_rl_image(fig, width_cm=16))
        story.append(Spacer(1, 0.3*cm))

    # ══════════════════════════════════════════════════════════════════
    # SECTION 5: Study harmonization
    # ══════════════════════════════════════════════════════════════════
    if harmonized_df is not None and not harmonized_df.empty:
        story.append(PageBreak())
        section_num += 1
        story.append(Paragraph(f"{section_num}. Study Harmonization", styles["section"]))
        story.append(HRFlowable(width=W, color=PRIMARY, thickness=0.5))
        story.append(Spacer(1, 0.3*cm))

        if harmony_summary_df is not None and not harmony_summary_df.empty:
            story.append(Paragraph("Per-parameter fit summary:", styles["body"]))
            story.append(Spacer(1, 0.2*cm))
            story.append(_df_to_rl_table(harmony_summary_df.round(5)))
            story.append(Spacer(1, 0.4*cm))

        story.append(Paragraph("Study-level residuals:", styles["body"]))
        story.append(Spacer(1, 0.2*cm))
        cols_to_show = [c for c in
                        ["study_id","parameter","age_start","age_end","value","se",
                         "model_predicted","residual","z_score","log_likelihood"]
                        if c in harmonized_df.columns]
        story.append(_df_to_rl_table(harmonized_df[cols_to_show].round(5)))

    doc.build(story)
    return output_path
