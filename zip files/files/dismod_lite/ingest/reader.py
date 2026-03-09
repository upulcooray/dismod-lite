"""
reader.py — ingest CSV or Excel files and map columns to DisMod parameters.

Expected column names (case-insensitive, underscores/spaces interchangeable):
    age
    prevalence   (or prev)
    incidence    (or inc)
    remission    (or rem)
    excess_mortality   (or excess_mort, chi)
    background_mortality (or background_mort, mu, bg_mortality)

Any column not recognised is silently ignored.
Missing parameter columns are returned as None (unknown → to be solved).
"""

from __future__ import annotations
import pathlib
import numpy as np
import pandas as pd
from typing import Dict, Optional


# ---------------------------------------------------------------------------
# Column name aliases
# ---------------------------------------------------------------------------
ALIASES: Dict[str, list] = {
    "age":                  ["age", "ages", "age_years"],
    "prevalence":           ["prevalence", "prev", "p"],
    "incidence":            ["incidence", "inc", "i"],
    "remission":            ["remission", "rem", "r"],
    "excess_mortality":     ["excess_mortality", "excess_mort", "chi", "χ", "excess"],
    "background_mortality": [
        "background_mortality", "background_mort",
        "bg_mortality", "bg_mort", "mu", "μ", "background",
    ],
    "case_fatality": [
        "case_fatality", "cfr", "case_fatality_rate",
        "fatality_rate", "fatality", "cf",
    ],
}

# Standard errors: optional, used for study harmonization
SE_ALIASES: Dict[str, list] = {
    "se_prevalence":           ["se_prevalence", "se_prev", "prevalence_se"],
    "se_incidence":            ["se_incidence",  "se_inc",  "incidence_se"],
    "se_remission":            ["se_remission",  "se_rem",  "remission_se"],
    "se_excess_mortality":     ["se_excess_mortality", "se_chi", "excess_mortality_se"],
    "se_background_mortality": ["se_background_mortality", "se_mu", "background_mortality_se"],
    "se_case_fatality":        ["se_case_fatality", "se_cfr", "case_fatality_se", "cfr_se"],
}


def _normalise_col(name: str) -> str:
    return name.strip().lower().replace(" ", "_").replace("-", "_")


def _map_columns(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    """
    Return a mapping  canonical_name → raw column name  for each recognised param.
    Value is None if the column does not exist.
    """
    normalised = {_normalise_col(c): c for c in df.columns}
    mapping: Dict[str, Optional[str]] = {}

    all_aliases = {**ALIASES, **SE_ALIASES}
    for canonical, aliases in all_aliases.items():
        found = None
        for alias in aliases:
            if _normalise_col(alias) in normalised:
                found = normalised[_normalise_col(alias)]
                break
        mapping[canonical] = found

    return mapping


def load_parameters(path: str | pathlib.Path) -> Dict:
    """
    Load a CSV or Excel file and return a dict ready to pass to DiseaseModel.

    Returns
    -------
    dict with keys:
        age, prevalence, incidence, remission,
        excess_mortality, background_mortality  → np.ndarray or None
        se_*  → np.ndarray or None  (standard errors, if present)
        raw_df  → original DataFrame
        column_map  → detected column mapping
        warnings  → list of warning strings
    """
    path = pathlib.Path(path)
    suffix = path.suffix.lower()

    if suffix in (".xlsx", ".xls", ".xlsm"):
        df = pd.read_excel(path)
    elif suffix == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(
            f"Unsupported file type '{suffix}'. Please provide a .csv or .xlsx file."
        )

    col_map = _map_columns(df)
    warnings = []

    # ── Age (required) ──────────────────────────────────────────────────
    if col_map["age"] is None:
        raise ValueError(
            "No 'age' column found. Please ensure your file has an 'age' column."
        )
    age = df[col_map["age"]].to_numpy(dtype=float)

    # ── Parameters ──────────────────────────────────────────────────────
    params = {}
    for pname in ["prevalence", "incidence", "remission",
                  "excess_mortality", "background_mortality", "case_fatality"]:
        col = col_map.get(pname)
        if col is None:
            params[pname] = None
            if pname != "case_fatality":   # CFR absence is not a warning; it's always derived
                warnings.append(f"'{pname}' column not found — will attempt to solve.")
        else:
            arr = df[col].to_numpy(dtype=float)
            if np.all(np.isnan(arr)):
                params[pname] = None
                warnings.append(
                    f"'{pname}' column is all NaN — treating as unknown."
                )
            else:
                params[pname] = arr

    # ── Standard errors ─────────────────────────────────────────────────
    se_params = {}
    for se_name in ["se_prevalence", "se_incidence", "se_remission",
                    "se_excess_mortality", "se_background_mortality", "se_case_fatality"]:
        col = col_map.get(se_name)
        se_params[se_name] = (
            df[col].to_numpy(dtype=float) if col is not None else None
        )

    return {
        "age":                  age,
        "prevalence":           params["prevalence"],
        "incidence":            params["incidence"],
        "remission":            params["remission"],
        "excess_mortality":     params["excess_mortality"],
        "background_mortality": params["background_mortality"],
        "case_fatality":        params["case_fatality"],
        **se_params,
        "raw_df":    df,
        "column_map": col_map,
        "warnings":  warnings,
    }


def load_study_data(path: str | pathlib.Path) -> pd.DataFrame:
    """
    Load a study-level data file for harmonization.

    Expected columns:
        parameter   : one of the five DisMod parameters
        age_start   : start of the age group
        age_end     : end of the age group
        value       : observed value
        se          : standard error
        population  : (optional) population weight for the age group
        study_id    : (optional) label for the study
    """
    path = pathlib.Path(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)

    # Normalise column names
    df.columns = [_normalise_col(c) for c in df.columns]

    required = {"parameter", "age_start", "age_end", "value", "se"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Study data file is missing required columns: {missing}. "
            f"Found: {list(df.columns)}"
        )

    return df
