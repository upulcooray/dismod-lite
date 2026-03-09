# DisMod-Lite

A lightweight epidemiological parameter estimation framework inspired by IHME DisMod-MR.

## Quick start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch the web app
```bash
streamlit run ui/app.py
```

Then open http://localhost:8501 in your browser.

### 3. Or run from the command line
```bash
python examples/example_run.py
```

### 4. Population-weighted age averaging example
```bash
python examples/population_weighted_example.py
```

### 5. Convert grouped-age inputs to single-year
```bash
python ingest/preprocess_grouped_ages.py grouped_input.xlsx single_year_input.csv
```

---

## Input file format

Your parameter file (CSV or Excel) needs:

| Column | Required | Notes |
|--------|----------|-------|
| `age` | ✅ | Single-year ages, e.g. 0–100 |
| `prevalence` | ⬜ | Leave blank to solve |
| `incidence` | ⬜ | Leave blank to solve |
| `remission` | ⬜ | Leave blank to solve |
| `excess_mortality` | ⬜ | Leave blank to solve |
| `background_mortality` | ✅* | Must be supplied (cannot be derived) |
| `group_1` / `group_2` (any names) | ⬜ | Optional stratification columns (up to two) |

*`background_mortality` requires external life-table data.

**At most ONE parameter can be left blank for solving** (given the single DisMod constraint).

If your file has grouped ages (for example `0-10`, `11-15`, `16-25`), convert it first:

```bash
python ingest/preprocess_grouped_ages.py grouped_input.csv grouped_input_single_year.csv
```

Methods available:

- `piecewise_constant`: same value for all ages in each band
- `interpolated_smoothed`: smooth transition across adjacent band boundaries
- `population_disaggregated`: smooth profile then re-scales each band using single-year population weights

Examples:

```bash
python ingest/preprocess_grouped_ages.py grouped_input.csv output.csv --method piecewise_constant
python ingest/preprocess_grouped_ages.py grouped_input.csv output.csv --method interpolated_smoothed
python ingest/preprocess_grouped_ages.py grouped_input.csv output.csv --method population_disaggregated --population-file population_by_age.csv
```

Notes:

- accepted grouped-age strings include `10-15`, `10 - 15`, `10–15`, `10 to 15`
- each grouped row is expanded inclusively (`10-15` becomes ages 10,11,12,13,14,15)
- by default, duplicate single-year ages raise an error
- use `--allow-duplicates` only if duplicate ages are intentional

Optional flags:

```bash
python ingest/preprocess_grouped_ages.py input.xlsx output.xlsx --age-column age_group
python ingest/preprocess_grouped_ages.py input.csv output.csv --allow-duplicates
```

---

## Study data format

Optional second file for harmonization:

| Column | Required | Notes |
|--------|----------|-------|
| `parameter` | ✅ | One of the five parameter names |
| `age_start` | ✅ | Start of age group |
| `age_end` | ✅ | End of age group |
| `value` | ✅ | Observed value |
| `se` | ✅ | Standard error |
| `study_id` | ⬜ | Label for the study |
| `population` | ⬜ | For population-weighted averaging |

---

## Epidemiological model

The DisMod steady-state constraint:

```
I = (R + μ + χ) · P
```

Where:
- **I** = incidence
- **R** = remission  
- **μ** = background mortality
- **χ** = excess mortality
- **P** = prevalence

---

## Project structure

```
dismod_lite/
├── core/               Core model, solver, equations, identifiability
├── ingest/             CSV/Excel reader and input validator
├── harmonization/      Age integration and study likelihood
├── diagnostics/        All diagnostic plots
├── reporting/          PDF report generator
├── ui/                 Streamlit web app
└── examples/           Example script + input templates
```

---

## Population-weighted age averaging

DisMod-Lite supports two age-integration modes for study harmonization:

- `uniform` (default): simple mean over all single-year ages in `[age_start, age_end]`
- `weighted`: weighted mean using a single-year population vector

Use weighted integration when:

- study age bands are wide (for example 20-40, 50-70)
- the modeled parameter changes strongly with age
- age composition is not approximately uniform

### UI usage

1. Upload your parameter file.
2. Upload study data.
3. Enable **Population-weighted age averaging** in the sidebar.
4. Ensure your parameter file has a `population` column aligned to each single-year age.

### Python API usage

```python
import numpy as np
from harmonization.study_model import StudyHarmonizer

# Unweighted
harm_uniform = StudyHarmonizer(age, results_df, study_df, population=None)
uniform_df = harm_uniform.harmonize()

# Weighted
population = np.asarray(population_by_age, dtype=float)
harm_weighted = StudyHarmonizer(age, results_df, study_df, population=population)
weighted_df = harm_weighted.harmonize()
```

Notes:

- `population` must have the same length/order as the model `age` vector.
- Non-finite values are dropped during averaging.
- If all weights in a band are zero (or invalid), prediction for that row is `NaN`.

---

## Stratified runs by group (up to 2 variables)

If your parameter file includes group columns (for example `sex`, `SES`), you can select up to two group columns in the sidebar using:

- **Stratify by group columns (optional, up to 2)**

When selected, DisMod-Lite:

- validates each stratum independently
- solves each stratum independently
- runs diagnostics/reconciliation per active stratum
- exports combined CSV results across all solved strata

For study harmonization, if the study file contains the same group columns, the app filters study rows to the active stratum automatically.
