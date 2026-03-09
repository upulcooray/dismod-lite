"""
age_integration.py — map model single-year estimates to study age groups.

Two averaging modes
-------------------
uniform  : simple arithmetic mean over the age range (default)
weighted : population-weighted mean (requires a population array)
"""

from __future__ import annotations
import numpy as np
from typing import Optional


def integrate_age_group(
    age: np.ndarray,
    values: np.ndarray,
    age_start: float,
    age_end: float,
    population: Optional[np.ndarray] = None,
) -> float:
    """
    Compute the model-predicted value for a study age group [age_start, age_end].

    Parameters
    ----------
    age        : single-year age vector
    values     : model-predicted parameter values (same length as age)
    age_start  : lower bound of the study age group (inclusive)
    age_end    : upper bound of the study age group (inclusive)
    population : (optional) population weights for each age (same length as age).
                 If provided, a population-weighted mean is returned.

    Returns
    -------
    float
        The age-group-averaged model prediction.
        Returns np.nan if no ages fall in the requested range.
    """
    mask = (age >= age_start) & (age <= age_end)

    if not np.any(mask):
        return np.nan

    vals_in_range = values[mask]

    # Remove NaN ages before averaging
    if population is not None:
        pop_in_range = population[mask]
        finite_mask = np.isfinite(vals_in_range) & np.isfinite(pop_in_range)
        if not np.any(finite_mask):
            return np.nan
        weights = pop_in_range[finite_mask]
        total_weight = weights.sum()
        if total_weight == 0:
            return np.nan
        return float(np.average(vals_in_range[finite_mask], weights=weights))
    else:
        finite_vals = vals_in_range[np.isfinite(vals_in_range)]
        if len(finite_vals) == 0:
            return np.nan
        return float(np.mean(finite_vals))


def integrate_all_studies(
    age: np.ndarray,
    model_values: np.ndarray,
    study_df,
    parameter: str,
    population: Optional[np.ndarray] = None,
) -> "pd.DataFrame":
    """
    For every row in study_df matching `parameter`, compute the model-predicted
    age-group average and return an enriched DataFrame.

    Adds columns:
        model_predicted : age-group-averaged model value
        residual        : observed − predicted
        z_score         : residual / se  (if se column present)
    """
    import pandas as pd

    rows = study_df[study_df["parameter"] == parameter].copy()
    if rows.empty:
        return rows

    predicted = []
    for _, row in rows.iterrows():
        pred = integrate_age_group(
            age, model_values,
            float(row["age_start"]), float(row["age_end"]),
            population=population,
        )
        predicted.append(pred)

    rows["model_predicted"] = predicted
    rows["residual"] = rows["value"] - rows["model_predicted"]

    if "se" in rows.columns:
        rows["z_score"] = rows["residual"] / rows["se"].replace(0, np.nan)

    return rows.reset_index(drop=True)
