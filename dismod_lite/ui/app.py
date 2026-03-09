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
from core.reconciler import ConsistencyReconciler
from ingest.reader import load_parameters, load_study_data
from ingest.preprocess_grouped_ages import (
    convert_grouped_age_table,
    load_population_by_age,
    METHOD_PIECEWISE,
    METHOD_INTERPOLATED,
    METHOD_POPULATION,
)
from ingest.validator import validate_parameters
from harmonization.study_model import StudyHarmonizer
from diagnostics.plots import (
    plot_parameters, plot_consistency,
    plot_background_mortality, plot_case_fatality,
    plot_study_residuals, plot_z_scores, plot_reconciliation,
)
from reporting.report import build_report

BASE_PARAM_KEYS = [
    "prevalence", "incidence", "remission",
    "excess_mortality", "background_mortality", "case_fatality",
]


def _normalize_col(name: str) -> str:
    return name.strip().lower().replace(" ", "_").replace("-", "_")


def _group_candidate_columns(raw_df: pd.DataFrame, column_map: dict) -> list[str]:
    used = {v for v in column_map.values() if v is not None}
    banned_norm = {
        "age", "ages", "age_group", "age_range", "age_band", "source_age_group",
        "age_start", "age_end", "population", "pop",
    }
    out = []
    for c in raw_df.columns:
        n = _normalize_col(c)
        if c in used:
            continue
        if n in banned_norm or c.startswith("_"):
            continue
        out.append(c)
    return out


def _subset_to_loaded(sub_df: pd.DataFrame, column_map: dict) -> dict:
    age_col = column_map.get("age")
    if age_col is None or age_col not in sub_df.columns:
        raise ValueError("No usable age column found in stratified subset.")

    sdf = sub_df.copy()
    sdf[age_col] = pd.to_numeric(sdf[age_col], errors="coerce")
    sdf = sdf.sort_values(age_col).reset_index(drop=True)

    def _arr(canonical: str):
        col = column_map.get(canonical)
        if col is None or col not in sdf.columns:
            return None
        arr = pd.to_numeric(sdf[col], errors="coerce").to_numpy(dtype=float)
        return None if np.all(np.isnan(arr)) else arr

    return {
        "age":                  pd.to_numeric(sdf[age_col], errors="coerce").to_numpy(dtype=float),
        "prevalence":           _arr("prevalence"),
        "incidence":            _arr("incidence"),
        "remission":            _arr("remission"),
        "excess_mortality":     _arr("excess_mortality"),
        "background_mortality": _arr("background_mortality"),
        "case_fatality":        _arr("case_fatality"),
        "raw_df":               sdf,
        "column_map":           column_map,
        "warnings":             [],
    }


def _stratum_label(group_cols: list[str], key_vals) -> str:
    if not isinstance(key_vals, tuple):
        key_vals = (key_vals,)
    return " | ".join(f"{c}={v}" for c, v in zip(group_cols, key_vals))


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

    st.subheader("Grouped age conversion")
    convert_grouped_age = st.toggle(
        "Convert grouped ages to single-year ages",
        value=False,
        help="Enable this if your parameter file uses grouped ages like 10-15.",
    )
    conversion_method_label = st.selectbox(
        "Conversion method",
        options=[
            "Piecewise constant (same value for all ages in the band)",
            "Interpolated/smoothed across band boundaries",
            "Population-disaggregated (if within-band population available)",
        ],
        index=0,
        disabled=not convert_grouped_age,
    )
    if conversion_method_label.startswith("Population-disaggregated"):
        grouped_population_file = st.file_uploader(
            "Within-band population file (age + population)",
            type=["csv", "xlsx", "xls"],
            help="Required for population-disaggregated conversion.",
            disabled=not convert_grouped_age,
        )
    else:
        grouped_population_file = None

    st.subheader("Age integration")
    use_pop_weights = st.toggle(
        "Population-weighted age averaging",
        value=False,
        help="If your parameter file contains a 'population' column, use it as "
             "weights when integrating model values over study age groups.",
    )

    st.subheader("Consistency reconciliation")
    do_reconcile = st.toggle(
        "Auto-reconcile inconsistent inputs",
        value=True,
        help="If your supplied parameters violate the DisMod constraint "
             "I = (R + μ + χ)·P, find the minimum adjustment that makes them consistent.",
    )
    if do_reconcile:
        with st.expander("Parameter trust weights", expanded=False):
            st.caption(
                "Higher weight = trusted more = adjusted less. "
                "background_mortality is always pinned."
            )
            w_prev = st.slider("Prevalence weight",      0.1, 10.0, 1.0, 0.1)
            w_inc  = st.slider("Incidence weight",       0.1, 10.0, 1.0, 0.1)
            w_rem  = st.slider("Remission weight",       0.1, 10.0, 1.0, 0.1)
            w_chi  = st.slider("Excess mortality weight",0.1, 10.0, 1.0, 0.1)
    else:
        w_prev = w_inc = w_rem = w_chi = 1.0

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

        conversion_meta = None
        if convert_grouped_age:
            method_map = {
                "Piecewise constant (same value for all ages in the band)": METHOD_PIECEWISE,
                "Interpolated/smoothed across band boundaries": METHOD_INTERPOLATED,
                "Population-disaggregated (if within-band population available)": METHOD_POPULATION,
            }
            chosen_method = method_map[conversion_method_label]

            if suffix.lower() in (".xlsx", ".xls", ".xlsm"):
                grouped_df = pd.read_excel(tmp_path)
            else:
                grouped_df = pd.read_csv(tmp_path)

            pop_by_age = None
            if chosen_method == METHOD_POPULATION:
                if grouped_population_file is None:
                    raise ValueError(
                        "Population-disaggregated conversion selected, but no population file was uploaded."
                    )
                pop_suffix = pathlib.Path(grouped_population_file.name).suffix
                with tempfile.NamedTemporaryFile(suffix=pop_suffix, delete=False) as pop_tmp:
                    pop_tmp.write(grouped_population_file.read())
                    pop_path = pop_tmp.name
                pop_by_age = load_population_by_age(pop_path)

            converted_df, conversion_meta = convert_grouped_age_table(
                grouped_df,
                method=chosen_method,
                allow_duplicates=False,
                population_by_age=pop_by_age,
            )

            with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as conv_tmp:
                converted_df.to_csv(conv_tmp.name, index=False)
                converted_path = conv_tmp.name
            loaded = load_parameters(converted_path)
        else:
            loaded = load_parameters(tmp_path)
    except Exception as e:
        msg = str(e)
        if (not convert_grouped_age) and ("No 'age' column found" in msg):
            msg += " If your file has grouped ages (for example '10-15'), enable grouped age conversion in the sidebar."
        st.error(f"❌ Failed to load parameter file: {msg}")
        st.stop()

if conversion_meta is not None:
    st.info(
        "🔁 Grouped-age conversion completed. "
        f"Method: `{conversion_meta['method']}` | "
        f"Rows: {conversion_meta['input_rows']} -> {conversion_meta['output_rows']} | "
        f"Age range: {conversion_meta['age_min']}-{conversion_meta['age_max']}"
    )

# Warnings from reader
if loaded["warnings"]:
    with st.expander("ℹ️ Data loading notes", expanded=True):
        for w in loaded["warnings"]:
            st.warning(w)

# ── Optional stratification by group columns (up to 2) ─────────────────────
group_candidates = _group_candidate_columns(loaded["raw_df"], loaded["column_map"])
with st.sidebar:
    group_columns = st.multiselect(
        "Stratify by group columns (optional, up to 2)",
        options=group_candidates,
        default=[],
        max_selections=2,
        help="If selected, DisMod-Lite validates/solves each stratum independently.",
    )

if group_columns:
    st.subheader("🧩 Stratified setup")
    st.caption(
        "Running stratified by: "
        + ", ".join(f"`{c}`" for c in group_columns)
        + ". Each group combination is validated and solved independently."
    )
    strata_preview = (
        loaded["raw_df"]
        .groupby(group_columns, dropna=False)
        .size()
        .reset_index(name="rows")
    )
    st.dataframe(strata_preview, use_container_width=True, hide_index=True)
else:
    # Single-run validation preview before solve
    vr_preview = validate_parameters(
        age                  = loaded["age"],
        prevalence           = loaded["prevalence"],
        incidence            = loaded["incidence"],
        remission            = loaded["remission"],
        excess_mortality     = loaded["excess_mortality"],
        background_mortality = loaded["background_mortality"],
        case_fatality        = loaded["case_fatality"],
    )

    with st.expander("✅ Validation report", expanded=not vr_preview.is_valid):
        st.text(vr_preview.summary())

    if not vr_preview.is_valid:
        st.error("Validation errors must be resolved before solving. See the validation report above.")
        st.stop()

    # Single-run model status preview
    model_preview = DiseaseModel(
        age                  = loaded["age"],
        prevalence           = loaded["prevalence"],
        incidence            = loaded["incidence"],
        remission            = loaded["remission"],
        excess_mortality     = loaded["excess_mortality"],
        background_mortality = loaded["background_mortality"],
        case_fatality        = loaded["case_fatality"],
    )
    st.subheader("📋 Model status")
    col_k, col_u = st.columns(2)
    with col_k:
        st.markdown("**Known parameters:**")
        for p in model_preview.known_params():
            st.markdown(f"- `{p}`")
    with col_u:
        st.markdown("**Parameters to solve:**")
        unknowns = model_preview.unknown_params()
        for p in unknowns:
            st.markdown(f"- `{p}` <span class='derived-badge'>will be derived</span>", unsafe_allow_html=True)
        if not unknowns:
            st.success("All parameters are known — consistency check only.")

if not run_btn:
    st.info("Press **▶ Run solver** in the sidebar when ready.")
    st.stop()


# ── Solve ────────────────────────────────────────────────────────────────────
with st.spinner("Solving parameters…"):
    strata_outputs = {}
    solve_errors = []

    if group_columns:
        grouped = loaded["raw_df"].groupby(group_columns, dropna=False, sort=True)
        for key_vals, sub_df in grouped:
            label = _stratum_label(group_columns, key_vals)
            try:
                sub_loaded = _subset_to_loaded(sub_df, loaded["column_map"])
                vr_sub = validate_parameters(
                    age                  = sub_loaded["age"],
                    prevalence           = sub_loaded["prevalence"],
                    incidence            = sub_loaded["incidence"],
                    remission            = sub_loaded["remission"],
                    excess_mortality     = sub_loaded["excess_mortality"],
                    background_mortality = sub_loaded["background_mortality"],
                    case_fatality        = sub_loaded["case_fatality"],
                )
                if not vr_sub.is_valid:
                    solve_errors.append(f"[{label}] validation failed:\n{vr_sub.summary()}")
                    continue

                model_sub = DiseaseModel(
                    age                  = sub_loaded["age"],
                    prevalence           = sub_loaded["prevalence"],
                    incidence            = sub_loaded["incidence"],
                    remission            = sub_loaded["remission"],
                    excess_mortality     = sub_loaded["excess_mortality"],
                    background_mortality = sub_loaded["background_mortality"],
                    case_fatality        = sub_loaded["case_fatality"],
                )
                solver_sub = ParameterSolver(model_sub)
                results_sub = solver_sub.solve()
                residuals_sub = solver_sub.consistency_report()

                for c in group_columns:
                    results_sub[c] = sub_df[c].iloc[0]
                    if not residuals_sub.empty:
                        residuals_sub[c] = sub_df[c].iloc[0]

                strata_outputs[label] = {
                    "results": results_sub,
                    "residuals": residuals_sub,
                    "derived": solver_sub.derived,
                    "loaded": sub_loaded,
                    "validation_summary": vr_sub.summary(),
                    "group_values": {c: sub_df[c].iloc[0] for c in group_columns},
                }
            except Exception as e:
                solve_errors.append(f"[{label}] {e}")
    else:
        try:
            vr_single = validate_parameters(
                age                  = loaded["age"],
                prevalence           = loaded["prevalence"],
                incidence            = loaded["incidence"],
                remission            = loaded["remission"],
                excess_mortality     = loaded["excess_mortality"],
                background_mortality = loaded["background_mortality"],
                case_fatality        = loaded["case_fatality"],
            )
            model_single = DiseaseModel(
                age                  = loaded["age"],
                prevalence           = loaded["prevalence"],
                incidence            = loaded["incidence"],
                remission            = loaded["remission"],
                excess_mortality     = loaded["excess_mortality"],
                background_mortality = loaded["background_mortality"],
                case_fatality        = loaded["case_fatality"],
            )
            solver_single = ParameterSolver(model_single)
            results_single = solver_single.solve()
            residuals_single = solver_single.consistency_report()
            strata_outputs["All data"] = {
                "results": results_single,
                "residuals": residuals_single,
                "derived": solver_single.derived,
                "loaded": loaded,
                "validation_summary": vr_single.summary(),
                "group_values": {},
            }
        except Exception as e:
            solve_errors.append(str(e))

if solve_errors:
    st.error("❌ Failed to solve one or more strata.")
    with st.expander("Show solve errors", expanded=True):
        for err in solve_errors:
            st.code(err)
    st.stop()

if not strata_outputs:
    st.error("No strata were solved successfully.")
    st.stop()

if len(strata_outputs) > 1:
    st.success(f"✅ Solved {len(strata_outputs)} strata successfully.")
    active_label = st.selectbox("Active stratum for diagnostics/report", options=list(strata_outputs.keys()))
else:
    active_label = list(strata_outputs.keys())[0]
    st.success(
        f"✅ Solved successfully. "
        f"Derived: **{', '.join(strata_outputs[active_label]['derived']) or 'none (all provided)'}**"
    )

active = strata_outputs[active_label]
results = active["results"]
residuals = active["residuals"]
derived_params = active["derived"]
loaded_active = active["loaded"]
validation_summary_text = active["validation_summary"]
all_results = pd.concat([v["results"] for v in strata_outputs.values()], ignore_index=True)


# ── Results tabs ─────────────────────────────────────────────────────────────
tab_res, tab_recon, tab_cons, tab_harm, tab_graph = st.tabs(
    ["📊 Results", "🔧 Reconciliation", "🔄 Consistency", "📚 Study Harmonization", "🕸️ Parameter Graph"]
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
                badge = " ✱" if pname in derived_params else ""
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
    fig_params = plot_parameters(results, derived=derived_params)
    st.pyplot(fig_params, use_container_width=True)

    fig_cfr = plot_case_fatality(results, derived=derived_params)
    st.pyplot(fig_cfr, use_container_width=True)

    fig_bg = plot_background_mortality(results)
    st.pyplot(fig_bg, use_container_width=True)


# ── Tab 2: Reconciliation ─────────────────────────────────────────────────────
adj_df       = None
recon_report = None

with tab_recon:
    st.subheader("Consistency Reconciliation")
    st.caption(
        "When your supplied parameters violate the DisMod steady-state constraint "
        "**I = (R + μ + χ) · P**, the reconciler finds the *minimum adjustment* "
        "that makes them exactly consistent. Original inputs are preserved in the "
        "results table; adjusted values appear in separate `*_adjusted` columns."
    )

    if not do_reconcile:
        st.info("Reconciliation is disabled. Enable it in the sidebar to use this feature.")
    elif not residuals.empty and residuals["relative_error"].max() < 1e-6:
        st.success(
            "✅ Your inputs are already epidemiologically consistent "
            f"(max relative error = {residuals['relative_error'].max():.2e}). "
            "No adjustment needed."
        )
        adj_df = results.copy()
        for p in ["prevalence","incidence","remission","excess_mortality","case_fatality"]:
            if p in adj_df.columns:
                adj_df[f"{p}_adjusted"] = adj_df[p]
    else:
        with st.spinner("Running reconciliation optimisation (one SLSQP solve per age)…"):
            try:
                reconciler = ConsistencyReconciler(
                    weight_prevalence       = w_prev,
                    weight_incidence        = w_inc,
                    weight_remission        = w_rem,
                    weight_excess_mortality = w_chi,
                )
                # Only adjust parameters the user actually supplied
                supplied = [p for p in ["prevalence","incidence","remission","excess_mortality"]
                            if p not in derived_params]
                adj_df, recon_report = reconciler.reconcile(results, supplied)
            except Exception as e:
                st.error(f"Reconciliation failed: {e}")
                adj_df = None

        if adj_df is not None and recon_report is not None:
            # ── Reconciliation summary ──────────────────────────────────
            c1, c2, c3 = st.columns(3)
            c1.metric("Max error before", f"{recon_report.max_relative_error_before:.2e}")
            c2.metric("Max error after",  f"{recon_report.max_relative_error_after:.2e}",
                      delta=f"{recon_report.max_relative_error_after - recon_report.max_relative_error_before:.2e}",
                      delta_color="inverse")
            c3.metric("Ages converged",   f"{recon_report.converged_fraction:.0%}")

            if recon_report.adjusted_params:
                st.info(
                    f"Parameters adjusted: **{', '.join(recon_report.adjusted_params)}**\n\n"
                    "background_mortality was never modified (life-table anchor)."
                )
            else:
                st.success("Inputs were already consistent — no adjustment was necessary.")

            # ── Max adjustment per parameter ────────────────────────────
            st.subheader("Adjustment magnitude")
            adj_summary = pd.DataFrame([
                {"parameter": p,
                 "max |adjustment|":  f"{recon_report.max_abs_adjustment.get(p,0):.3e}",
                 "mean |adjustment|": f"{recon_report.mean_abs_adjustment.get(p,0):.3e}",
                 "weight applied":    str({"prevalence": w_prev, "incidence": w_inc,
                                           "remission": w_rem, "excess_mortality": w_chi}.get(p,"—"))}
                for p in ["prevalence","incidence","remission","excess_mortality"]
            ])
            st.dataframe(adj_summary, use_container_width=True, hide_index=True)

            # ── Overlay plot ────────────────────────────────────────────
            fig_recon = plot_reconciliation(adj_df, recon_report.adjusted_params)
            st.pyplot(fig_recon, use_container_width=True)

            # ── Full adjustment table ───────────────────────────────────
            with st.expander("Detailed adjustment table (rows with changes only)"):
                atbl = reconciler.adjustment_table(adj_df)
                if atbl.empty:
                    st.write("No meaningful adjustments were made.")
                else:
                    st.dataframe(atbl.style.format({
                        "original": "{:.7g}", "adjusted": "{:.7g}",
                        "absolute_change": "{:.3e}", "relative_change_%": "{:.3f}",
                    }), use_container_width=True)

            # ── Full adjusted results table ─────────────────────────────
            with st.expander("Full results with adjusted columns"):
                st.dataframe(adj_df.style.format("{:.6g}"), use_container_width=True)

            # Download adjusted results
            csv_adj = adj_df.to_csv(index=False).encode()
            st.download_button(
                "⬇️ Download reconciled results as CSV",
                data=csv_adj,
                file_name="dismod_lite_reconciled.csv",
                mime="text/csv",
            )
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
                if use_pop_weights and "population" in loaded_active["raw_df"].columns:
                    pop = loaded_active["raw_df"]["population"].to_numpy(dtype=float)
                elif use_pop_weights and "population" in study_df.columns:
                    st.info("Using per-study population column for weighting.")

                if group_columns and all(c in study_df.columns for c in group_columns):
                    for c, val in active["group_values"].items():
                        study_df = study_df[study_df[c] == val]
                elif group_columns:
                    st.warning(
                        "Study file does not contain all selected group columns. "
                        "Using all study rows for the active stratum."
                    )

                harmonizer   = StudyHarmonizer(loaded_active["age"], results, study_df, pop)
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
        "parameter_estimates":    plot_parameters(results, derived=derived_params),
        "case_fatality_analysis": plot_case_fatality(results, derived=derived_params),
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
        derived_params    = derived_params,
        residuals_df      = residuals if not residuals.empty else None,
        validation_summary = validation_summary_text,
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
csv_bytes = all_results.to_csv(index=False).encode()
st.download_button(
    label     = "⬇️ Download results as CSV",
    data      = csv_bytes,
    file_name = "dismod_lite_results.csv",
    mime      = "text/csv",
    use_container_width=True,
)
