"""
example_run.py — demonstrates DisMod-Lite without the UI.

Scenario: prevalence, incidence, and background_mortality are known.
         excess_mortality is unknown → to be solved.
         remission is set to zero (no recovery disease, e.g. cancer).
"""

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import numpy as np
import matplotlib
matplotlib.use("Agg")

from core.disease_model import DiseaseModel
from core.solver import ParameterSolver
from core.parameter_graph import ParameterGraph
from ingest.validator import validate_parameters
from diagnostics.plots import plot_parameters, plot_consistency
from reporting.report import build_report


# ─────────────────────────────────────────────────────────────────────────────
# 1. Define age vector and known parameters
# ─────────────────────────────────────────────────────────────────────────────
age = np.arange(0, 101, dtype=float)

prevalence           = 0.05  * np.exp(-((age - 60) ** 2) / 900)
incidence            = 0.01  * np.exp(-((age - 65) ** 2) / 800)
remission            = np.zeros_like(age)          # no recovery
background_mortality = 0.0005 * np.exp(age / 50)  # Gompertz-like

# excess_mortality is LEFT AS None → solver will derive it
excess_mortality = None


# ─────────────────────────────────────────────────────────────────────────────
# 2. Validate
# ─────────────────────────────────────────────────────────────────────────────
vr = validate_parameters(
    age, prevalence, incidence, remission, excess_mortality, background_mortality
)
print("=== Validation ===")
print(vr.summary())
print()

if not vr.is_valid:
    print("Fix validation errors before solving.")
    sys.exit(1)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Build model and solve
# ─────────────────────────────────────────────────────────────────────────────
model = DiseaseModel(
    age                  = age,
    prevalence           = prevalence,
    incidence            = incidence,
    remission            = remission,
    excess_mortality     = excess_mortality,
    background_mortality = background_mortality,
)
print(model)

solver  = ParameterSolver(model)
results = solver.solve()

print(f"\nDerived parameters: {solver.derived}")
print("\n=== Results (first 10 rows) ===")
print(results.head(10).to_string(index=False))

cons = solver.consistency_report()
print(f"\nMax consistency residual: {cons['relative_error'].max():.2e}")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Generate plots and PDF report
# ─────────────────────────────────────────────────────────────────────────────
figs = {
    "parameter_estimates":    plot_parameters(results, derived=solver.derived),
    "consistency_diagnostic": plot_consistency(results, cons),
    "parameter_graph":        ParameterGraph().plot(),
}

out_pdf = pathlib.Path(__file__).parent / "example_report.pdf"
build_report(
    output_path        = str(out_pdf),
    results_df         = results,
    derived_params     = solver.derived,
    residuals_df       = cons,
    validation_summary = vr.summary(),
    figures            = figs,
    run_label          = "Example: cancer-like disease",
)
print(f"\nPDF report saved to: {out_pdf}")
