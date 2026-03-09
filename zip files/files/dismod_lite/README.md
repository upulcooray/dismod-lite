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

*`background_mortality` requires external life-table data.

**At most ONE parameter can be left blank for solving** (given the single DisMod constraint).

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
