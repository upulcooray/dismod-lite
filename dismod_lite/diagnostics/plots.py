"""
plots.py — diagnostic plots for DisMod-Lite.

All plot functions return a matplotlib Figure object (never call plt.show()
internally) so that the UI layer can embed them in Streamlit or save to PDF.
"""

from __future__ import annotations
import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import Optional


# ---------------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------------
COLORS = {
    "prevalence":           "#2196F3",
    "incidence":            "#4CAF50",
    "remission":            "#FF9800",
    "excess_mortality":     "#F44336",
    "background_mortality": "#9C27B0",
    "case_fatality":        "#009688",
}

STYLE = {
    "linewidth": 2.0,
    "alpha":     0.9,
}


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------
def _fig_to_bytes(fig: plt.Figure, fmt="png", dpi=150) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


# ---------------------------------------------------------------------------
# 1. Parameter overview (now 6 panels including CFR)
# ---------------------------------------------------------------------------
def plot_parameters(df: pd.DataFrame, derived: list[str] | None = None) -> plt.Figure:
    """
    Six-panel plot of all estimated parameters vs age.
    Derived parameters are shown with a dashed line.
    """
    params = [
        "prevalence", "incidence", "remission",
        "excess_mortality", "case_fatality", "background_mortality",
    ]
    derived = derived or []

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    for ax, param in zip(axes, params):
        if param not in df.columns:
            ax.set_visible(False)
            continue

        col = df[param]
        if col.isna().all():
            ax.text(0.5, 0.5, f"{param}\n(not available)",
                    ha="center", va="center", transform=ax.transAxes, color="grey")
            continue

        ls = "--" if param in derived else "-"
        label = f"{param} (derived)" if param in derived else param

        ax.plot(df["age"], col, color=COLORS.get(param, "grey"),
                linestyle=ls, label=label, **STYLE)
        ax.set_xlabel("Age (years)", fontsize=10)
        ax.set_ylabel("Rate / proportion", fontsize=10)
        ax.set_title(param.replace("_", " ").title(), fontsize=11)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle("DisMod-Lite: Estimated Disease Parameters", fontsize=13, y=1.01)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 2. Consistency check
# ---------------------------------------------------------------------------
def plot_consistency(df: pd.DataFrame, residuals_df: pd.DataFrame | None = None) -> plt.Figure:
    """
    Two-panel plot:
      Left  : observed vs implied incidence
      Right : residual (I_obs − I_implied)

    Labels use 'model input' / 'steady-state implied' to avoid confusing
    incidence inputs with study observations.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # ── Panel 1: overlay ────────────────────────────────────────────────
    if residuals_df is not None and not residuals_df.empty:
        ax1.plot(residuals_df["age"], residuals_df["I_observed"],
                 color=COLORS["incidence"], label="Model input (I)", **STYLE)
        ax1.plot(residuals_df["age"], residuals_df["I_implied"],
                 color="#E91E63", linestyle="--",
                 label="Steady-state implied: (R+μ+χ)·P", **STYLE)
    elif "incidence" in df.columns and all(
        c in df.columns for c in ["remission", "background_mortality", "excess_mortality", "prevalence"]
    ):
        I_implied = (df["remission"] + df["background_mortality"] + df["excess_mortality"]) * df["prevalence"]
        ax1.plot(df["age"], df["incidence"], color=COLORS["incidence"], label="Model input (I)", **STYLE)
        ax1.plot(df["age"], I_implied, color="#E91E63", linestyle="--",
                 label="Steady-state implied", **STYLE)

    ax1.set_xlabel("Age (years)")
    ax1.set_ylabel("Incidence rate")
    ax1.set_title("Model Consistency: Incidence")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    # ── Panel 2: residuals ───────────────────────────────────────────────
    if residuals_df is not None and not residuals_df.empty and "residual" in residuals_df.columns:
        ax2.bar(residuals_df["age"], residuals_df["residual"],
                color=COLORS["incidence"], alpha=0.5, width=0.8)
        ax2.axhline(0, color="black", linewidth=1)
        ax2.set_xlabel("Age (years)")
        ax2.set_ylabel("Residual (I_obs − I_implied)")
        ax2.set_title("Consistency Residuals")
        ax2.grid(True, alpha=0.3)
    else:
        ax2.text(0.5, 0.5, "Residuals not available",
                 ha="center", va="center", transform=ax2.transAxes, color="grey")

    fig.suptitle("DisMod-Lite: Model Consistency Diagnostic", fontsize=13)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3. Background mortality
# ---------------------------------------------------------------------------
def plot_background_mortality(df: pd.DataFrame) -> plt.Figure:
    """Log-scale plot of background mortality (life-table overview)."""
    fig, ax = plt.subplots(figsize=(8, 4))

    if "background_mortality" in df.columns and not df["background_mortality"].isna().all():
        ax.semilogy(df["age"], df["background_mortality"],
                    color=COLORS["background_mortality"], **STYLE)
        ax.set_xlabel("Age (years)")
        ax.set_ylabel("Background mortality rate (log scale)")
        ax.set_title("Background (All-Cause) Mortality")
        ax.grid(True, which="both", alpha=0.3)
    else:
        ax.text(0.5, 0.5, "Background mortality not available",
                ha="center", va="center", transform=ax.transAxes, color="grey")

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 4. Case Fatality Rate
# ---------------------------------------------------------------------------
def plot_case_fatality(df: pd.DataFrame, derived: list[str] | None = None) -> plt.Figure:
    """
    Two-panel plot of Case Fatality Rate (CFR) and excess mortality,
    showing how they relate across age.

    CFR = chi / (R + chi + mu)  — the fraction of disease exits that are deaths.
    """
    derived = derived or []
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # ── Panel 1: CFR by age ──────────────────────────────────────────────
    if "case_fatality" in df.columns and not df["case_fatality"].isna().all():
        ls = "--" if "case_fatality" in derived else "-"
        label = "CFR (derived)" if "case_fatality" in derived else "CFR (supplied)"
        ax1.plot(df["age"], df["case_fatality"] * 100,
                 color=COLORS["case_fatality"], linestyle=ls, label=label, **STYLE)
        ax1.set_xlabel("Age (years)")
        ax1.set_ylabel("Case Fatality Rate (%)")
        ax1.set_title("Case Fatality Rate by Age")
        ax1.set_ylim(bottom=0)
        ax1.yaxis.set_major_formatter(
            plt.matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:.1f}%")
        )
        ax1.legend(fontsize=8)
        ax1.grid(True, alpha=0.3)
    else:
        ax1.text(0.5, 0.5, "CFR not available",
                 ha="center", va="center", transform=ax1.transAxes, color="grey")

    # ── Panel 2: excess mortality vs CFR overlay (dual y-axis) ───────────
    has_chi = "excess_mortality" in df.columns and not df["excess_mortality"].isna().all()
    has_cfr = "case_fatality" in df.columns and not df["case_fatality"].isna().all()

    if has_chi and has_cfr:
        color_chi = COLORS["excess_mortality"]
        color_cfr = COLORS["case_fatality"]

        ax2.plot(df["age"], df["excess_mortality"],
                 color=color_chi, label="Excess mortality (χ)", **STYLE)
        ax2.set_xlabel("Age (years)")
        ax2.set_ylabel("Excess mortality rate", color=color_chi)
        ax2.tick_params(axis="y", labelcolor=color_chi)

        ax2b = ax2.twinx()
        ax2b.plot(df["age"], df["case_fatality"] * 100,
                  color=color_cfr, linestyle="--", label="CFR (%)", **STYLE)
        ax2b.set_ylabel("Case Fatality Rate (%)", color=color_cfr)
        ax2b.tick_params(axis="y", labelcolor=color_cfr)
        ax2b.yaxis.set_major_formatter(
            plt.matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:.1f}%")
        )

        # Combine legends
        lines1, labels1 = ax2.get_legend_handles_labels()
        lines2, labels2 = ax2b.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper left")
        ax2.set_title("Excess Mortality vs CFR")
        ax2.grid(True, alpha=0.3)
    else:
        ax2.text(0.5, 0.5, "Need both excess_mortality\nand case_fatality for overlay",
                 ha="center", va="center", transform=ax2.transAxes, color="grey")

    fig.suptitle("DisMod-Lite: Case Fatality Analysis", fontsize=13)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 4. Study harmonization residuals
# ---------------------------------------------------------------------------
def plot_study_residuals(harmonized_df: pd.DataFrame) -> plt.Figure:
    """
    Scatter plot of observed vs model-predicted values per study observation.
    Separate panel per parameter, with 1:1 reference line.
    """
    if harmonized_df.empty:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No study data to display",
                ha="center", va="center", transform=ax.transAxes)
        return fig

    params = harmonized_df["parameter"].unique()
    n = len(params)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5), squeeze=False)
    axes = axes.flatten()

    for ax, param in zip(axes, params):
        sub = harmonized_df[harmonized_df["parameter"] == param]
        obs  = sub["value"].to_numpy()
        pred = sub["model_predicted"].to_numpy()

        ax.scatter(obs, pred, color=COLORS.get(param, "steelblue"),
                   s=60, alpha=0.8, edgecolors="white", linewidth=0.5)

        # Error bars if SE available
        if "se" in sub.columns:
            ax.errorbar(obs, pred, xerr=sub["se"].to_numpy(),
                        fmt="none", color="grey", alpha=0.4, linewidth=1)

        # 1:1 line
        lo = min(obs.min(), pred.min()) * 0.9
        hi = max(obs.max(), pred.max()) * 1.1
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1, alpha=0.5)

        ax.set_xlabel("Observed")
        ax.set_ylabel("Model predicted")
        ax.set_title(param.replace("_", " ").title())
        ax.grid(True, alpha=0.3)

    fig.suptitle("Study Harmonization: Observed vs Predicted", fontsize=12)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 5. Z-score forest plot
# ---------------------------------------------------------------------------
def plot_z_scores(harmonized_df: pd.DataFrame) -> plt.Figure:
    """Horizontal bar chart of z-scores (residual / SE) per study observation."""
    if harmonized_df.empty or "z_score" not in harmonized_df.columns:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No z-score data to display",
                ha="center", va="center", transform=ax.transAxes)
        return fig

    df = harmonized_df.dropna(subset=["z_score"]).copy()
    df["label"] = (
        df.get("study_id", pd.Series(["Study"] * len(df))).astype(str)
        + " · " + df["parameter"]
        + f"  [{df['age_start'].astype(int)}–{df['age_end'].astype(int)}]"
    )

    fig, ax = plt.subplots(figsize=(9, max(4, 0.35 * len(df))))
    colors = ["#F44336" if abs(z) > 2 else "#4CAF50" for z in df["z_score"]]
    ax.barh(df["label"], df["z_score"], color=colors, alpha=0.8)
    ax.axvline(0,  color="black",   linewidth=1)
    ax.axvline( 2, color="#FF9800", linewidth=1, linestyle="--", label="|z|=2")
    ax.axvline(-2, color="#FF9800", linewidth=1, linestyle="--")
    ax.set_xlabel("Z-score  (residual / SE)")
    ax.set_title("Study-Level Z-Scores")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis="x")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Convenience: save to bytes
# ---------------------------------------------------------------------------
def fig_to_bytes(fig: plt.Figure, dpi: int = 150) -> bytes:
    return _fig_to_bytes(fig, fmt="png", dpi=dpi)


# ---------------------------------------------------------------------------
# 6. Reconciliation: original vs adjusted parameters
# ---------------------------------------------------------------------------
def plot_reconciliation(adj_df: pd.DataFrame, adjusted_params: list[str]) -> plt.Figure:
    """
    For each adjusted parameter, overlay the original input (dashed) against
    the reconciled value (solid). Only plots parameters that were actually moved.
    """
    if not adjusted_params:
        fig, ax = plt.subplots(figsize=(7, 3))
        ax.text(0.5, 0.5, "No adjustment needed — inputs are consistent.",
                ha="center", va="center", transform=ax.transAxes, fontsize=11,
                color=COLORS["incidence"])
        ax.axis("off")
        return fig

    n = len(adjusted_params)
    fig, axes = plt.subplots(1, n, figsize=(6*n, 5), squeeze=False)
    axes = axes.flatten()

    for ax, param in zip(axes, adjusted_params):
        orig_col = param
        adj_col  = f"{param}_adjusted"
        color    = COLORS.get(param, "steelblue")

        if orig_col in adj_df.columns:
            ax.plot(adj_df["age"], adj_df[orig_col],
                    color=color, linestyle="--", alpha=0.55,
                    linewidth=1.8, label="Original input")
        if adj_col in adj_df.columns:
            ax.plot(adj_df["age"], adj_df[adj_col],
                    color=color, linestyle="-",
                    linewidth=2.2, label="Reconciled")

        ax.set_xlabel("Age (years)")
        ax.set_ylabel("Rate / proportion")
        ax.set_title(param.replace("_", " ").title())
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        "Consistency Reconciliation: Original vs Adjusted Parameters",
        fontsize=12,
    )
    fig.tight_layout()
    return fig
