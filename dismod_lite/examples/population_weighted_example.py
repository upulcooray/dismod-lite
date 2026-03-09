"""
population_weighted_example.py

Demonstrates why population-weighted age averaging can matter for study
harmonization when parameter values vary strongly by age.

Run:
    python examples/population_weighted_example.py
"""

import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import numpy as np
import pandas as pd

from harmonization.study_model import StudyHarmonizer


# Single-year ages used by the model
age = np.arange(0, 81, dtype=float)

# Synthetic model outputs with steep age pattern (incidence rises with age)
results_df = pd.DataFrame(
    {
        "age": age,
        "prevalence": 0.01 + 0.0003 * age,
        "incidence": 0.0002 + 0.00015 * age,
        "remission": np.full_like(age, 0.01),
        "excess_mortality": 0.0005 + 0.00008 * age,
        "background_mortality": 0.0004 * np.exp(age / 45.0),
    }
)

# Study observations over broad age bands
study_df = pd.DataFrame(
    {
        "study_id": ["Survey_A", "Survey_B"],
        "parameter": ["incidence", "incidence"],
        "age_start": [20, 50],
        "age_end": [40, 70],
        "value": [0.0042, 0.0098],
        "se": [0.0005, 0.0008],
    }
)

# Population weights by single-year age (younger-heavy distribution)
population = np.exp(-age / 40.0)

# 1) Uniform (simple mean) integration
harm_uniform = StudyHarmonizer(age, results_df, study_df, population=None)
uniform_df = harm_uniform.harmonize()

# 2) Population-weighted integration
harm_weighted = StudyHarmonizer(age, results_df, study_df, population=population)
weighted_df = harm_weighted.harmonize()

comparison = uniform_df[["study_id", "parameter", "age_start", "age_end", "model_predicted"]].copy()
comparison = comparison.rename(columns={"model_predicted": "predicted_uniform"})
comparison["predicted_weighted"] = weighted_df["model_predicted"].values
comparison["difference"] = comparison["predicted_weighted"] - comparison["predicted_uniform"]
comparison["difference_pct"] = np.where(
    comparison["predicted_uniform"].abs() > 1e-12,
    100.0 * comparison["difference"] / comparison["predicted_uniform"],
    np.nan,
)

print("=== Population-Weighted Age Averaging Example ===")
print("Model parameter: incidence")
print("Population pattern: younger ages have larger weights")
print("\nPredicted study-level incidence (uniform vs weighted):")
print(comparison.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

print("\nInterpretation:")
print(
    "- Weighted predictions shift toward ages with more population mass.\n"
    "- If your study age band is wide and the parameter changes with age,\n"
    "  weighting can change residuals and likelihood materially."
)
