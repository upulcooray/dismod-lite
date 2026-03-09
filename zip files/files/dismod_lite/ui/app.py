"""
DisMod-Lite — Streamlit Web Interface
======================================
Run with:
    streamlit run ui/app.py

Workflow
--------
1. Upload parameter file (CSV or Excel)
2. Optionally upload study data file
3. Configure options in sidebar
4. Run solver
5. Explore interactive results
6. Download PDF report
"""

from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import io
import tempfile
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core.disease_model import DiseaseModel
from core.solver import ParameterSolver
from core.parameter_graph import ParameterGraph
from ingest.reader import load_parameters, load_study_data
from ingest.validator import validate_parameters
from harmonization.study_model import StudyHarmonizer
from diagnostics.plots import (
    plot_parameters, plot_consistency,
    plot_background_mortality, plot_case_fatality,
    plot_study_residuals, plot_z_scores,
)
from reporting.report import build_report


# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DisMod-Lite",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1A237E;
        margin-bottom: 0;
    }
    .sub-header {
        font-size: 1rem;
        color: #757575;
        margin-top: 0;
    }
    .metric-card {
        background: #F5F7FA;
        border-left: 4px solid #2196F3;
        padding: 0.6rem 1rem;
        border-radius: 4px;
        margin-bottom: 0.5rem;
    }
    .derived-badge {
        background: #E3F2FD;
        color: #1565C0;
        border-radius: 3px;
        padding: 1px 6px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .stAlert { border-radius: 6px; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<p class="main-header">🔬 DisMod-Lite</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">Lightweight epidemiological parameter estimation '
    '— upload your data, solve missing parameters, download a full PDF report.</p>',
    unsafe_allow_html=True,
)
st.divider()


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar — configuration
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")

    st.subheader("Data upload")
    param_file  = st.file_uploader(
        "Parameter file (CSV or Excel)",
        type=["csv", "xlsx", "xls"],
        help="Must contain an 'age' column and at least 3 of the 5 DisMod parameters.",
    )
    study_file  = st.file_uploader(
        "Study data file (optional)",
        type=["csv", "xlsx", "xls"],
        help="Columns: parameter, age_start, age_end, value, se. "
             "Optional: study_id, population.",
    )

    st.subheader("Age integration")
    use_pop_weights = st.toggle(
        "Population-weighted age averaging",
        value=False,
        help="If your parameter file contains a 'population' column, use it as "
             "weights when integrating model values over study age groups.",
    )

    st.subheader("Report")
    run_label = st.text_input(
        "Analysis label",
        value="DisMod-Lite Analysis",
        help="Shown on the PDF cover page.",
    )

    st.divider()
    run_btn = st.button("▶ Run solver", type="primary", use_container_width=True)

    st.divider()
    st.caption(
        "DisMod-Lite implements the DisMod-MR steady-state constraint:\n"
        "I = (R + μ + χ) · P"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Helper: template download
# ─────────────────────────────────────────────────────────────────────────────
with st.expander("📥 Download input templates", expanded=False):
    col_t1, col_t2 = st.columns(2)

    with col_t1:
        age = np.arange(0, 101)
        template_df = pd.DataFrame({
            "age":                  age,
            "prevalence":           np.round(0.05 * np.exp(-((age - 60)**2) / 900), 6),
            "incidence":            np.round(0.01 * np.exp(-((age - 65)**2) / 800), 6),
            "remission":            np.zeros(len(age)),
            "excess_mortality":     [""] * len(age),   # leave blank = solve this
            "background_mortality": np.round(0.0005 * np.exp(age / 50), 6),
        })
        buf = io.BytesIO()
        template_df.to_excel(buf, index=False)
        st.download_button(
            "Parameter template (.xlsx)",
            data=buf.getvalue(),
            file_name="dismod_lite_parameters_template.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
        st.caption("Leave a cell blank or fill with empty string to mark a parameter as unknown (to be solved).")

    with col_t2:
        study_template = pd.DataFrame({
            "study_id":  ["Study_A", "Study_B"],
            "parameter": ["prevalence", "incidence"],
            "age_start": [40, 50],
            "age_end":   [60, 70],
            "value":     [0.035, 0.008],
            "se":        [0.003, 0.001],
            "population":[1000, 800],
        })
        buf2 = io.BytesIO()
        study_template.to_excel(buf2, index=False)
        st.download_button(
            "Study data template (.xlsx)",
            data=buf2.getvalue(),
            file_name="dismod_lite_study_template.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
        st.caption("One row per study observation. 'population' is optional for weighted averaging.")


# ─────────────────────────────────────────────────────────────────────────────
# Main workflow
# ─────────────────────────────────────────────────────────────────────────────
if param_file is None:
    st.info("👈  Upload a parameter file in the sidebar to get started.")
    st.stop()

# ── Load data ────────────────────────────────────────────────────────────────
with st.spinner("Loading data…"):
    try:
        # Write upload to a temp file so our reader can handle it
        suffix = pathlib.Path(param_file.name).suffix
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(param_file.read())
            tmp_path = tmp.name
        loaded = load_parameters(tmp_path)
    except Exception as e:
        st.error(f"❌ Failed to load parameter file: {e}")
        st.stop()

# Warnings from reader
if loaded["warnings"]:
    with st.expander("ℹ️ Data loading notes", expanded=True):
        for w in loaded["warnings"]:
            st.warning(w)

# ── Validation ───────────────────────────────────────────────────────────────
vr = validate_parameters(
    age                  = loaded["age"],
    prevalence           = loaded["prevalence"],
    incidence            = loaded["incidence"],
    remission            = loaded["remission"],
    excess_mortality     = loaded["excess_mortality"],
    background_mortality = loaded["background_mortality"],
    case_fatality        = loaded["case_fatality"],
)

with st.expander("✅ Validation report", expanded=not vr.is_valid):
    st.text(vr.summary())

if not vr.is_valid:
    st.error("Validation errors must be resolved before solving. See the validation report above.")
    st.stop()

# ── Build model ──────────────────────────────────────────────────────────────
model = DiseaseModel(
    age                  = loaded["age"],
    prevalence           = loaded["prevalence"],
    incidence            = loaded["incidence"],
    remission            = loaded["remission"],
    excess_mortality     = loaded["excess_mortality"],
    background_mortality = loaded["background_mortality"],
    case_fatality        = loaded["case_fatality"],
)

# Show model status before solving
st.subheader("📋 Model status")
col_k, col_u = st.columns(2)
with col_k:
    st.markdown("**Known parameters:**")
    for p in model.known_params():
        st.markdown(f"- `{p}`")
with col_u:
    st.markdown("**Parameters to solve:**")
    unknowns = model.unknown_params()
    for p in unknowns:
        st.markdown(f"- `{p}` <span class='derived-badge'>will be derived</span>", unsafe_allow_html=True)
    if not unknowns:
        st.success("All parameters are known — consistency check only.")

if not run_btn:
    st.info("Press **▶ Run solver** in the sidebar when ready.")
    st.stop()


# ── Solve ────────────────────────────────────────────────────────────────────
with st.spinner("Solving parameters…"):
    try:
        solver  = ParameterSolver(model)
        results = solver.solve()
    except ValueError as e:
        st.error(str(e))
        st.stop()

residuals = solver.consistency_report()

st.success(
    f"✅ Solved successfully. "
    f"Derived: **{', '.join(solver.derived) or 'none (all provided)'}**"
)


# ── Results tabs ─────────────────────────────────────────────────────────────
tab_res, tab_cons, tab_harm, tab_graph = st.tabs(
    ["📊 Results", "🔄 Consistency", "📚 Study Harmonization", "🕸️ Parameter Graph"]
)

# ── Tab 1: Results ────────────────────────────────────────────────────────────
with tab_res:
    st.subheader("Estimated parameters")

    # Metric strip
    cols = st.columns(6)
    param_names = ["prevalence","incidence","remission","excess_mortality",
                   "background_mortality","case_fatality"]
    for col, pname in zip(cols, param_names):
        series = results[pname] if pname in results else None
        with col:
            if series is not None and not series.isna().all():
                badge = " ✱" if pname in solver.derived else ""
                label = pname.replace("_"," ").title() + badge
                val = series.mean()
                # Show CFR as percentage
                fmt = f"{val*100:.2f}%" if pname == "case_fatality" else f"{val:.4f}"
                st.metric(
                    label=label,
                    value=fmt,
                    delta=f"range {series.min():.3f}–{series.max():.3f}",
                    delta_color="off",
                )
            else:
                st.metric(pname.replace("_"," ").title(), "—")

    st.caption("✱ = derived by solver | CFR shown as age-mean percentage")

    # Data table
    with st.expander("Show full results table"):
        st.dataframe(results.style.format("{:.6g}"), use_container_width=True)

    # Parameters plot
    fig_params = plot_parameters(results, derived=solver.derived)
    st.pyplot(fig_params, use_container_width=True)

    fig_cfr = plot_case_fatality(results, derived=solver.derived)
    st.pyplot(fig_cfr, use_container_width=True)

    fig_bg = plot_background_mortality(results)
    st.pyplot(fig_bg, use_container_width=True)


# ── Tab 2: Consistency ───────────────────────────────────────────────────────
with tab_cons:
    st.subheader("Steady-state consistency check")
    st.caption(
        "Compares the model input incidence (I) against the value implied by "
        "the steady-state constraint I = (R + μ + χ) · P."
    )
    fig_cons = plot_consistency(results, residuals)
    st.pyplot(fig_cons, use_container_width=True)

    if not residuals.empty:
        max_err = residuals["relative_error"].max()
        if max_err < 1e-6:
            st.success(f"Excellent consistency: max relative error = {max_err:.2e}")
        elif max_err < 0.01:
            st.warning(f"Acceptable consistency: max relative error = {max_err:.2e}")
        else:
            st.error(f"Poor consistency: max relative error = {max_err:.2e}. "
                     "Check input parameters for internal conflicts.")

        with st.expander("Residuals table"):
            st.dataframe(residuals.style.format("{:.6g}"), use_container_width=True)


# ── Tab 3: Study harmonization ────────────────────────────────────────────────
with tab_harm:
    st.subheader("Study harmonization")

    if study_file is None:
        st.info("Upload a study data file in the sidebar to enable harmonization.")
    else:
        with st.spinner("Running harmonization…"):
            try:
                suffix2 = pathlib.Path(study_file.name).suffix
                with tempfile.NamedTemporaryFile(suffix=suffix2, delete=False) as tmp2:
                    tmp2.write(study_file.read())
                    tmp2_path = tmp2.name
                study_df = load_study_data(tmp2_path)

                # Population weights
                pop = None
                if use_pop_weights and "population" in loaded["raw_df"].columns:
                    pop = loaded["raw_df"]["population"].to_numpy(dtype=float)
                elif use_pop_weights and "population" in study_df.columns:
                    st.info("Using per-study population column for weighting.")

                harmonizer   = StudyHarmonizer(loaded["age"], results, study_df, pop)
                harmonized   = harmonizer.harmonize()
                harmony_summ = harmonizer.summary(harmonized)

            except Exception as e:
                st.error(f"Harmonization failed: {e}")
                harmonized = pd.DataFrame()
                harmony_summ = pd.DataFrame()
                study_df = pd.DataFrame()

        if not harmonized.empty:
            st.subheader("Fit summary")
            st.dataframe(harmony_summ.style.format("{:.5g}"), use_container_width=True)

            fig_resid = plot_study_residuals(harmonized)
            st.pyplot(fig_resid, use_container_width=True)

            fig_z = plot_z_scores(harmonized)
            st.pyplot(fig_z, use_container_width=True)

            with st.expander("Study-level residuals table"):
                st.dataframe(harmonized.style.format("{:.5g}"), use_container_width=True)
        else:
            st.warning("No matching study observations found.")
            harmonized = pd.DataFrame()
            harmony_summ = pd.DataFrame()


# ── Tab 4: Parameter graph ────────────────────────────────────────────────────
with tab_graph:
    st.subheader("Parameter dependency graph")
    st.caption("Shows which parameters can be derived from which others.")
    pg  = ParameterGraph()
    fig_graph = pg.plot()
    st.pyplot(fig_graph, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# PDF Report generation
# ─────────────────────────────────────────────────────────────────────────────
st.divider()
st.subheader("📄 Download PDF Report")

with st.spinner("Building PDF report…"):
    # Collect all figures (already generated above)
    matplotlib.use("Agg")
    figs = {
        "parameter_estimates":    plot_parameters(results, derived=solver.derived),
        "case_fatality_analysis": plot_case_fatality(results, derived=solver.derived),
        "background_mortality":   plot_background_mortality(results),
        "consistency_diagnostic": plot_consistency(results, residuals),
        "parameter_graph":        ParameterGraph().plot(),
    }

    harm_df   = harmonized   if 'harmonized'   in dir() and not harmonized.empty   else None
    harm_summ = harmony_summ if 'harmony_summ' in dir() and not harmony_summ.empty else None

    if harm_df is not None:
        figs["study_residuals"] = plot_study_residuals(harm_df)
        figs["z_scores"]        = plot_z_scores(harm_df)

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as pdf_tmp:
        pdf_path = pdf_tmp.name

    build_report(
        output_path       = pdf_path,
        results_df        = results,
        derived_params    = solver.derived,
        residuals_df      = residuals if not residuals.empty else None,
        validation_summary = vr.summary(),
        figures           = figs,
        harmonized_df     = harm_df,
        harmony_summary_df = harm_summ,
        run_label         = run_label,
    )

    with open(pdf_path, "rb") as f:
        pdf_bytes = f.read()

st.download_button(
    label     = "⬇️ Download full PDF report",
    data      = pdf_bytes,
    file_name = "dismod_lite_report.pdf",
    mime      = "application/pdf",
    type      = "primary",
    use_container_width=True,
)

# CSV download
csv_bytes = results.to_csv(index=False).encode()
st.download_button(
    label     = "⬇️ Download results as CSV",
    data      = csv_bytes,
    file_name = "dismod_lite_results.csv",
    mime      = "text/csv",
    use_container_width=True,
)
