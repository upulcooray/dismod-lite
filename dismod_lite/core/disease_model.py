"""
DiseaseModel: stores and validates the five core epidemiological parameters.

All parameters are stored as numpy arrays aligned on the same age vector.
Any parameter can be None (unknown) before solving.
"""

import numpy as np
import pandas as pd


class DiseaseModel:
    """
    Container for the five DisMod parameters over an age vector.

    Parameters
    ----------
    age : array-like
        Single-year age values (e.g. 0–100).
    prevalence : array-like or None
        Proportion of population with disease (dimensionless, 0–1).
    incidence : array-like or None
        Rate of new cases per person-year.
    remission : array-like or None
        Recovery rate per person-year.
    excess_mortality : array-like or None
        Mortality attributable to disease per person-year.
    background_mortality : array-like or None
        Baseline (all-cause) mortality per person-year.
    """

    PARAM_NAMES = [
        "prevalence",
        "incidence",
        "remission",
        "excess_mortality",
        "background_mortality",
        "case_fatality",
    ]

    def __init__(
        self,
        age,
        prevalence=None,
        incidence=None,
        remission=None,
        excess_mortality=None,
        background_mortality=None,
        case_fatality=None,
    ):
        self.age = np.asarray(age, dtype=float)
        n = len(self.age)

        self.P   = self._coerce(prevalence, n)
        self.I   = self._coerce(incidence, n)
        self.R   = self._coerce(remission, n)
        self.chi = self._coerce(excess_mortality, n)
        self.mu  = self._coerce(background_mortality, n)
        self.cfr = self._coerce(case_fatality, n)

    @staticmethod
    def _coerce(value, n):
        """Convert a value to a float numpy array, or return None."""
        if value is None:
            return None
        arr = np.asarray(value, dtype=float)
        if arr.ndim == 0:
            arr = np.full(n, float(arr))
        return arr

    def known_params(self):
        """Return dict of parameter name → array for known (non-None) parameters."""
        mapping = {
            "prevalence":           self.P,
            "incidence":            self.I,
            "remission":            self.R,
            "excess_mortality":     self.chi,
            "background_mortality": self.mu,
            "case_fatality":        self.cfr,
        }
        return {k: v for k, v in mapping.items() if v is not None}

    def unknown_params(self):
        """Return list of parameter names that are currently None."""
        mapping = {
            "prevalence":           self.P,
            "incidence":            self.I,
            "remission":            self.R,
            "excess_mortality":     self.chi,
            "background_mortality": self.mu,
            "case_fatality":        self.cfr,
        }
        return [k for k, v in mapping.items() if v is None]

    def set_param(self, name: str, value):
        """Set a parameter by name after solving."""
        _map = {
            "prevalence":           "P",
            "incidence":            "I",
            "remission":            "R",
            "excess_mortality":     "chi",
            "background_mortality": "mu",
            "case_fatality":        "cfr",
        }
        if name not in _map:
            raise ValueError(f"Unknown parameter: {name}")
        setattr(self, _map[name], self._coerce(value, len(self.age)))

    def results(self) -> pd.DataFrame:
        """
        Return a DataFrame of all parameters.
        Unknown parameters appear as NaN columns.
        """

        def _col(arr):
            return arr if arr is not None else np.full(len(self.age), np.nan)

        return pd.DataFrame(
            {
                "age":                  self.age,
                "prevalence":           _col(self.P),
                "incidence":            _col(self.I),
                "remission":            _col(self.R),
                "excess_mortality":     _col(self.chi),
                "background_mortality": _col(self.mu),
                "case_fatality":        _col(self.cfr),
            }
        )

    def __repr__(self):
        known = list(self.known_params().keys())
        unknown = self.unknown_params()
        return (
            f"DiseaseModel(ages={int(self.age[0])}–{int(self.age[-1])}, "
            f"known={known}, unknown={unknown})"
        )
