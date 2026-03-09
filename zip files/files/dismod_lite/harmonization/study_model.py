"""
study_model.py — compare model outputs with study-level observations.

Provides
--------
gaussian_likelihood()  : log-likelihood for a single observation
StudyHarmonizer        : orchestrates integration + likelihood for all studies
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Optional
from harmonization.age_integration import integrate_age_group, integrate_all_studies


# ---------------------------------------------------------------------------
# Likelihood function
# ---------------------------------------------------------------------------

def gaussian_likelihood(
    observed: float | np.ndarray,
    predicted: float | np.ndarray,
    se: float | np.ndarray,
) -> float | np.ndarray:
    """
    Gaussian log-likelihood (up to a constant).

    ℓ = -0.5 * ((observed − predicted) / se)²

    Parameters
    ----------
    observed  : study-reported value
    predicted : model-predicted value
    se        : standard error of the study observation

    Returns
    -------
    Log-likelihood scalar or array.
    """
    se = np.where(np.asarray(se) == 0, np.nan, se)
    return -0.5 * ((np.asarray(observed) - np.asarray(predicted)) / se) ** 2


def total_log_likelihood(
    observed: np.ndarray,
    predicted: np.ndarray,
    se: np.ndarray,
) -> float:
    """Sum of Gaussian log-likelihoods over all studies (ignores NaN)."""
    ll = gaussian_likelihood(observed, predicted, se)
    return float(np.nansum(ll))


# ---------------------------------------------------------------------------
# StudyHarmonizer
# ---------------------------------------------------------------------------

class StudyHarmonizer:
    """
    Compares model predictions against study-level observations across all
    DisMod parameters, with optional population-weighted age integration.

    Parameters
    ----------
    age        : single-year model age vector
    results_df : model results DataFrame from ParameterSolver.solve()
    study_df   : study data (from ingest.reader.load_study_data)
    population : optional population weights per single-year age
    """

    PARAMETER_COLS = {
        "prevalence":           "prevalence",
        "incidence":            "incidence",
        "remission":            "remission",
        "excess_mortality":     "excess_mortality",
        "background_mortality": "background_mortality",
    }

    def __init__(
        self,
        age: np.ndarray,
        results_df: pd.DataFrame,
        study_df: pd.DataFrame,
        population: Optional[np.ndarray] = None,
    ):
        self.age        = age
        self.results    = results_df
        self.study_df   = study_df
        self.population = population

    def harmonize(self) -> pd.DataFrame:
        """
        Run age integration for all study observations and compute residuals.

        Returns a DataFrame with one row per study observation, enriched with:
            model_predicted, residual, z_score, log_likelihood
        """
        parts = []

        for param in self.PARAMETER_COLS:
            if param not in self.results.columns:
                continue
            model_values = self.results[param].to_numpy()

            enriched = integrate_all_studies(
                self.age, model_values,
                self.study_df, param,
                population=self.population,
            )
            if enriched.empty:
                continue

            # Log-likelihood per observation
            if "se" in enriched.columns:
                enriched["log_likelihood"] = gaussian_likelihood(
                    enriched["value"].to_numpy(),
                    enriched["model_predicted"].to_numpy(),
                    enriched["se"].to_numpy(),
                )

            parts.append(enriched)

        if not parts:
            return pd.DataFrame()

        return pd.concat(parts, ignore_index=True)

    def summary(self, harmonized_df: pd.DataFrame) -> pd.DataFrame:
        """
        Per-parameter summary of fit: mean residual, RMSE, total log-likelihood.
        """
        if harmonized_df.empty:
            return pd.DataFrame()

        rows = []
        for param, grp in harmonized_df.groupby("parameter"):
            row = {"parameter": param, "n_studies": len(grp)}
            if "residual" in grp:
                row["mean_residual"] = grp["residual"].mean()
                row["rmse"]          = np.sqrt((grp["residual"] ** 2).mean())
            if "z_score" in grp:
                row["mean_z"] = grp["z_score"].mean()
            if "log_likelihood" in grp:
                row["total_log_likelihood"] = grp["log_likelihood"].sum()
            rows.append(row)

        return pd.DataFrame(rows)
