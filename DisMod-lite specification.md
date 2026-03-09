# DisMod-Lite: Code-Aligned Technical Specification

## 1. Purpose and scope

DisMod-Lite is a Python framework for age-specific epidemiological parameter estimation under a steady-state disease model, with optional reconciliation of inconsistent inputs, study-data harmonization, diagnostics, and PDF reporting.

This specification reflects the implemented behavior in the current codebase under `/Users/upul/Work stuff/DISMOD_MR/dismod_lite`, not an aspirational design.

## 2. Implemented package structure

```text
dismod_lite/
├── core/
│   ├── disease_model.py
│   ├── equation_registry.py
│   ├── identifiability.py
│   ├── parameter_graph.py
│   ├── reconciler.py
│   └── solver.py
├── diagnostics/
│   └── plots.py
├── harmonization/
│   ├── age_integration.py
│   └── study_model.py
├── ingest/
│   ├── reader.py
│   └── validator.py
├── reporting/
│   └── report.py
├── ui/
│   └── app.py
├── examples/
│   ├── example_run.py
│   └── example_report.pdf
├── README.md
├── requirements.txt
└── example_input_parameters.xlsx
```

## 3. Dependencies

From `dismod_lite/requirements.txt`:

- numpy>=1.24
- pandas>=2.0
- scipy>=1.10
- matplotlib>=3.7
- networkx>=3.1
- reportlab>=4.0
- openpyxl>=3.1
- streamlit>=1.30

## 4. Epidemiological parameter system

### 4.1 Parameter set

The model tracks six age-specific parameters:

- `prevalence` (P)
- `incidence` (I)
- `remission` (R)
- `excess_mortality` (chi)
- `background_mortality` (mu)
- `case_fatality` (CFR)

### 4.2 Primary steady-state equation

Implemented in `core/equation_registry.py`:

- `I = (R + chi + mu) * P`

with division guard `EPSILON = 1e-12` when computing inverse forms.

### 4.3 Derived equations implemented

The registry supports solving:

- `incidence` from `prevalence, remission, excess_mortality, background_mortality`
- `remission` from `incidence, prevalence, excess_mortality, background_mortality`
- `excess_mortality` from `incidence, prevalence, remission, background_mortality`
- `prevalence` from `incidence, remission, excess_mortality, background_mortality`
- `case_fatality` from `excess_mortality, remission, background_mortality`

Additional inverse equation exists:

- `excess_mortality_from_cfr`: computes `excess_mortality` from `case_fatality, remission, background_mortality` via `writes_to = "excess_mortality"`.

### 4.4 Non-derivable input

`background_mortality` has `inputs=None` in the registry and is treated as externally required (life-table anchor).

## 5. Core model object (`core/disease_model.py`)

`DiseaseModel` stores an age vector and optional arrays/scalars for all six parameters.

Implemented behaviors:

- scalar inputs are broadcast to full age-length arrays
- unknown parameters remain `None`
- `known_params()` returns non-None parameter mapping
- `unknown_params()` returns missing parameter names
- `set_param(name, value)` updates named field
- `results()` returns DataFrame columns:
  - `age`
  - `prevalence`
  - `incidence`
  - `remission`
  - `excess_mortality`
  - `background_mortality`
  - `case_fatality`

## 6. Input ingestion (`ingest/reader.py`)

### 6.1 Parameter file loading

`load_parameters(path)` supports `.csv`, `.xlsx`, `.xls`, `.xlsm`.

Column mapping is alias-driven and case/spacing insensitive.

Canonical parameter columns recognized:

- `age`
- `prevalence`
- `incidence`
- `remission`
- `excess_mortality`
- `background_mortality`
- `case_fatality`

Optional standard error columns recognized:

- `se_prevalence`
- `se_incidence`
- `se_remission`
- `se_excess_mortality`
- `se_background_mortality`
- `se_case_fatality`

Return payload includes:

- parameter arrays or `None`
- SE arrays or `None`
- `raw_df`
- `column_map`
- `warnings`

Notes:

- unrecognized columns are ignored
- missing parameter columns are treated as unknown
- all-NaN parameter columns are treated as unknown
- missing `age` raises `ValueError`

### 6.2 Study file loading

`load_study_data(path)` supports CSV/Excel and requires normalized columns:

- `parameter`
- `age_start`
- `age_end`
- `value`
- `se`

Optional: `population`, `study_id`.

### 6.3 Grouped-age preprocessing utility

`ingest/preprocess_grouped_ages.py` converts grouped-age parameter files to
single-year rows for solver ingestion.

Supported conversion methods:

- `piecewise_constant`
- `interpolated_smoothed`
- `population_disaggregated` (requires single-year population input)

Supported grouped-age formats include:

- `10-15`
- `10 - 15`
- `10–15`
- `10 to 15`

CLI usage:

```bash
python ingest/preprocess_grouped_ages.py grouped_input.xlsx single_year_output.csv --method piecewise_constant
python ingest/preprocess_grouped_ages.py grouped_input.xlsx single_year_output.csv --method interpolated_smoothed
python ingest/preprocess_grouped_ages.py grouped_input.xlsx single_year_output.csv --method population_disaggregated --population-file population_by_age.csv
```

Behavior:

- expands each grouped row inclusively (`10-15` -> ages 10..15)
- copies parameter values to each expanded single-year row
- adds `source_age_group` for traceability
- raises on duplicate expanded ages by default
- `--allow-duplicates` can be used when duplicates are intentional

## 7. Validation (`ingest/validator.py`)

`validate_parameters(...)` returns `ValidationResult` containing `ValidationIssue` items (`error`/`warning`) and summary text.

Implemented checks:

- age strictly increasing
- age non-negative
- length consistency with age
- prevalence and CFR in [0, 1]
- all rate parameters >= 0
- NaN burden warnings/errors (>50% as error)
- CFR-vs-chi consistency warning when both are supplied with remission and background mortality (warning threshold max discrepancy > 0.05)
- missing `background_mortality` is an error

Validation does not auto-impute values; it reports issues.

## 8. Identifiability (`core/identifiability.py`)

`check_identifiability(data)` performs dependency propagation using equation registry and returns `IdentifiabilityResult`:

- `is_identifiable`
- `unknown`
- `solvable`
- `unsolvable`
- `message`

The result is truthy only when identifiable.

## 9. Solver (`core/solver.py`)

`ParameterSolver.solve()` workflow:

1. Extract current model arrays.
2. Run identifiability check; raise `ValueError` if not identifiable.
3. Iteratively apply registry equations while new targets can be solved.
4. If `chi`, `R`, and `mu` are known, compute CFR even if not explicit target in loop.
5. Write solved values back to model for all six parameters.
6. Compute consistency residual table.

Outputs:

- return value: model results DataFrame
- `self.derived`: list of solved parameter names
- `consistency_report()`: DataFrame with
  - `age`
  - `I_observed`
  - `I_implied`
  - `residual`
  - `relative_error`

Residual convention: `residual = I_observed - I_implied`.

## 10. Reconciliation (`core/reconciler.py`)

Purpose: when user-supplied parameters violate the steady-state constraint, adjust supplied parameters minimally while holding `background_mortality` fixed.

Method:

- per-age constrained optimization (`scipy.optimize.minimize`, SLSQP)
- objective: weighted squared distance from observed `[P, I, R, chi]`
- equality constraint: `I - (R + chi + mu) * P = 0`
- bounds: `P in [0,1]`, `I,R,chi >= 0`

API:

- `ConsistencyReconciler(...weights...).reconcile(df, supplied_params)`
  - returns adjusted DataFrame with appended columns:
    - `prevalence_adjusted`
    - `incidence_adjusted`
    - `remission_adjusted`
    - `excess_mortality_adjusted`
    - `case_fatality_adjusted`
  - returns `ReconciliationReport` including convergence fraction and before/after max relative consistency errors
- `adjustment_table(adj_df)` returns long-format rows where non-trivial changes occurred

Design detail:

- parameters not supplied by the user are effectively frozen with near-infinite weight (`1e10`).

## 11. Harmonization (`harmonization/*`)

### 11.1 Age integration (`age_integration.py`)

`integrate_age_group(...)` computes model value over `[age_start, age_end]` as:

- simple mean (default)
- population-weighted mean if `population` provided

NaN handling is explicit; returns `np.nan` when no valid points.

`integrate_all_studies(...)` enriches matching study rows with:

- `model_predicted`
- `residual = observed - predicted`
- `z_score = residual / se` (if `se` exists)

### 11.2 Population-weighted usage pattern

Population-weighted integration is enabled by passing a single-year population
array aligned to the model age vector.

Example (implemented API usage):

```python
from harmonization.study_model import StudyHarmonizer

# Uniform integration (default behavior)
h_uniform = StudyHarmonizer(age, results_df, study_df, population=None)
uniform = h_uniform.harmonize()

# Population-weighted integration
h_weighted = StudyHarmonizer(age, results_df, study_df, population=population)
weighted = h_weighted.harmonize()
```

Operational requirements:

- `population` length must match `age` length.
- Weights are applied only within each study row's `[age_start, age_end]`.
- Non-finite values are excluded before averaging.
- If no valid weighted values exist in a band, prediction is `NaN`.

### 11.3 Likelihood and orchestration (`study_model.py`)

- `gaussian_likelihood(...) = -0.5 * ((obs - pred)/se)^2` (up to constant)
- `total_log_likelihood(...)` sums non-NaN log-likelihoods

`StudyHarmonizer.harmonize()` processes each supported parameter and appends per-observation log-likelihood where SE is present.

`StudyHarmonizer.summary(...)` returns per-parameter aggregates:

- `n_studies`
- `mean_residual`
- `rmse`
- `mean_z`
- `total_log_likelihood`

## 12. Diagnostics (`diagnostics/plots.py`)

Implemented plotting functions return `matplotlib.figure.Figure`:

- `plot_parameters(...)` (six-panel overview including CFR)
- `plot_consistency(...)` (observed vs implied incidence and residuals)
- `plot_background_mortality(...)` (semilog)
- `plot_case_fatality(...)` (CFR curve + chi/CFR overlay)
- `plot_study_residuals(...)` (observed vs predicted scatter)
- `plot_z_scores(...)` (horizontal z-score bars)
- `plot_reconciliation(...)` (original vs reconciled overlays)
- `fig_to_bytes(...)`

## 13. Reporting (`reporting/report.py`)

`build_report(...)` generates a multi-page PDF using ReportLab.

Implemented sections:

1. cover + run metadata
2. validation summary
3. results table (first 35 rows)
4. consistency residuals (if available)
5. diagnostic plots
6. optional study harmonization summary/residual table

Inputs include figures, derived parameter list, validation summary, and optional harmonization tables.

## 14. Streamlit UI (`ui/app.py`)

Implemented interface includes:

- parameter file upload
- optional study file upload
- toggle for population-weighted integration
- toggle for auto-reconciliation
- reconciliation trust-weight sliders
- run label for report
- grouped-age conversion toggle with three method choices:
  - piecewise constant
  - interpolated/smoothed
  - population-disaggregated (with population file uploader)
- on-screen conversion notification showing method, row expansion, and age range

Runtime sequence:

1. load parameter file to temp path
2. validate inputs
3. construct `DiseaseModel`
4. run `ParameterSolver`
5. render tabs for results/reconciliation/consistency/harmonization/graph
6. generate downloadable PDF and CSV outputs

Stratification behavior:

- user can select up to two group columns from the parameter file
- app runs validation + solving independently per group stratum
- one active stratum is selectable for detailed diagnostics and PDF generation
- CSV download contains combined results across all solved strata

Downloads:

- `dismod_lite_report.pdf`
- `dismod_lite_results.csv`
- optional `dismod_lite_reconciled.csv`

Implementation note: although a `tab_cons` tab is created, consistency display code is currently rendered inside the reconciliation tab block.

## 15. CLI example (`examples/example_run.py`)

Demonstrates non-UI usage:

- constructs synthetic age-series data
- validates inputs
- solves unknown `excess_mortality`
- prints summary and residual diagnostics
- generates `examples/example_report.pdf`

## 16. Current behavioral constraints

From implemented logic:

- missing `background_mortality` blocks solving
- solver assumes steady-state formulation only (no dynamic time evolution)
- division safeguards force finite outputs in low-prevalence or near-zero denominator regions
- harmonization likelihood is Gaussian and uses provided SE directly
- report table output is truncated for display length (first 35 rows)

## 17. Public interfaces (code-level)

Primary callable interfaces:

- `ingest.reader.load_parameters`
- `ingest.reader.load_study_data`
- `ingest.validator.validate_parameters`
- `core.disease_model.DiseaseModel`
- `core.solver.ParameterSolver`
- `core.reconciler.ConsistencyReconciler`
- `harmonization.study_model.StudyHarmonizer`
- `reporting.report.build_report`
- plotting functions in `diagnostics.plots`

These define the current operational contract for DisMod-Lite.
