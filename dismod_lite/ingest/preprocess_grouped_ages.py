"""
preprocess_grouped_ages.py

Convert grouped-age parameter files (for example "10-15") into single-year
rows suitable for DisMod-Lite parameter ingestion.

Supported methods:
    - piecewise_constant
    - interpolated_smoothed
    - population_disaggregated

Usage:
    python ingest/preprocess_grouped_ages.py input.xlsx output.csv
    python ingest/preprocess_grouped_ages.py input.csv output.xlsx --method interpolated_smoothed
    python ingest/preprocess_grouped_ages.py input.csv output.csv --method population_disaggregated --population-file pop.csv
"""

from __future__ import annotations

import argparse
import pathlib
import re
from typing import Optional

import numpy as np
import pandas as pd


METHOD_PIECEWISE = "piecewise_constant"
METHOD_INTERPOLATED = "interpolated_smoothed"
METHOD_POPULATION = "population_disaggregated"
METHODS = [METHOD_PIECEWISE, METHOD_INTERPOLATED, METHOD_POPULATION]

AGE_GROUP_CANDIDATES = [
    "age_group",
    "age_range",
    "age_band",
    "ageband",
    "ages",
    "age",
]

POPULATION_COL_CANDIDATES = ["population", "pop", "weight", "weights"]


def _normalize(name: str) -> str:
    return name.strip().lower().replace(" ", "_").replace("-", "_")


def _read_table(path: pathlib.Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in (".xlsx", ".xls", ".xlsm"):
        return pd.read_excel(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported input file type: {suffix}")


def _write_table(df: pd.DataFrame, path: pathlib.Path) -> None:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        df.to_csv(path, index=False)
        return
    if suffix in (".xlsx", ".xls", ".xlsm"):
        df.to_excel(path, index=False)
        return
    raise ValueError(f"Unsupported output file type: {suffix}")


def _find_column(df: pd.DataFrame, candidates: list[str], override: str | None, label: str) -> str:
    if override:
        if override not in df.columns:
            raise ValueError(
                f"Specified {label} column '{override}' not found. "
                f"Available columns: {list(df.columns)}"
            )
        return override

    normalized = {_normalize(c): c for c in df.columns}
    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]

    raise ValueError(
        f"Could not detect {label} column. "
        f"Available columns: {list(df.columns)}"
    )


def _parse_age_bounds(value) -> tuple[int, int]:
    if pd.isna(value):
        raise ValueError("Empty age-group value encountered.")

    text = str(value).strip().lower()
    text = text.replace("–", "-").replace("—", "-")
    text = text.replace(" to ", "-")
    text = text.replace("+", "")

    nums = re.findall(r"\d+(?:\.\d+)?", text)
    if not nums:
        raise ValueError(f"Could not parse age-group value: '{value}'")

    if len(nums) == 1:
        lo = hi = float(nums[0])
    else:
        lo = float(nums[0])
        hi = float(nums[1])

    if not lo.is_integer() or not hi.is_integer():
        raise ValueError(
            f"Age-group bounds must be integers for single-year expansion: '{value}'"
        )

    lo_i = int(lo)
    hi_i = int(hi)
    if lo_i < 0 or hi_i < 0:
        raise ValueError(f"Age bounds must be non-negative: '{value}'")
    if hi_i < lo_i:
        raise ValueError(f"Upper age is smaller than lower age: '{value}'")
    return lo_i, hi_i


def _prepare_group_rows(df: pd.DataFrame, age_column: str) -> pd.DataFrame:
    rows = df.copy()
    bounds = rows[age_column].apply(_parse_age_bounds)
    rows["_age_lo"] = bounds.apply(lambda x: x[0])
    rows["_age_hi"] = bounds.apply(lambda x: x[1])
    rows["_age_mid"] = 0.5 * (rows["_age_lo"] + rows["_age_hi"])
    rows = rows.sort_values(["_age_lo", "_age_hi"]).reset_index(drop=True)
    return rows


def _assert_non_overlapping(groups: pd.DataFrame) -> None:
    prev_hi = None
    for _, r in groups.iterrows():
        lo = int(r["_age_lo"])
        hi = int(r["_age_hi"])
        if prev_hi is not None and lo <= prev_hi:
            raise ValueError(
                "Age bands overlap. Interpolated and population-disaggregated "
                "methods require non-overlapping grouped ages."
            )
        prev_hi = hi


def _expand_piecewise(groups: pd.DataFrame, age_column: str, allow_duplicates: bool) -> pd.DataFrame:
    expanded_rows = []
    for _, row in groups.iterrows():
        lo = int(row["_age_lo"])
        hi = int(row["_age_hi"])
        for age in range(lo, hi + 1):
            out = row.drop(labels=["_age_lo", "_age_hi", "_age_mid"]).to_dict()
            out["age"] = age
            out["source_age_group"] = str(row[age_column])
            expanded_rows.append(out)

    out_df = pd.DataFrame(expanded_rows)
    preferred = ["age", "source_age_group"]
    remaining = [c for c in out_df.columns if c not in preferred]
    out_df = out_df[preferred + remaining]

    if not allow_duplicates and out_df["age"].duplicated().any():
        dup_ages = sorted(out_df.loc[out_df["age"].duplicated(), "age"].unique().tolist())
        preview = dup_ages[:15]
        more = "..." if len(dup_ages) > 15 else ""
        raise ValueError(
            "Expanded output contains duplicate ages. "
            "This usually means overlapping age groups or multiple rows per band. "
            f"Duplicate ages: {preview}{more}. "
            "Use --allow-duplicates only if duplicates are expected."
        )

    return out_df


def _numeric_parameter_columns(df: pd.DataFrame, age_column: str) -> list[str]:
    cols = []
    excluded_norm = {
        _normalize(age_column),
        "age",
        "age_group",
        "age_range",
        "age_band",
        "source_age_group",
    }
    excluded_prefix = ("population", "pop", "weight")

    for c in df.columns:
        n = _normalize(c)
        if c.startswith("_"):
            continue
        if n in excluded_norm:
            continue
        if n.startswith(excluded_prefix):
            continue
        numeric = pd.to_numeric(df[c], errors="coerce")
        if numeric.notna().any():
            cols.append(c)
    return cols


def _apply_interpolation(groups: pd.DataFrame, base_df: pd.DataFrame, age_column: str) -> pd.DataFrame:
    _assert_non_overlapping(groups)
    out = base_df.copy()
    value_cols = _numeric_parameter_columns(groups, age_column)
    mids = groups["_age_mid"].to_numpy(float)
    age_values = out["age"].to_numpy(float)

    for col in value_cols:
        y = pd.to_numeric(groups[col], errors="coerce").to_numpy(float)
        mask = np.isfinite(y) & np.isfinite(mids)
        if np.sum(mask) == 0:
            continue
        if np.sum(mask) == 1:
            out[col] = y[mask][0]
            continue
        out[col] = np.interp(age_values, mids[mask], y[mask])
    return out


def _build_population_series(
    population_df: pd.DataFrame,
    age_col: str | None = None,
    population_col: str | None = None,
) -> pd.Series:
    age_col = _find_column(population_df, AGE_GROUP_CANDIDATES, age_col, "population age")
    population_col = _find_column(
        population_df, POPULATION_COL_CANDIDATES, population_col, "population value"
    )
    age = pd.to_numeric(population_df[age_col], errors="coerce")
    pop = pd.to_numeric(population_df[population_col], errors="coerce")
    valid = age.notna() & pop.notna()
    if not valid.any():
        raise ValueError("Population file has no valid (age, population) rows.")
    age_i = age[valid].astype(int)
    if (age_i < 0).any():
        raise ValueError("Population ages must be non-negative.")
    pop_s = pop[valid].groupby(age_i).sum().sort_index()
    return pop_s


def _apply_population_disaggregation(
    groups: pd.DataFrame,
    base_df: pd.DataFrame,
    age_column: str,
    population_by_age: pd.Series,
) -> pd.DataFrame:
    _assert_non_overlapping(groups)
    out = base_df.copy()
    value_cols = _numeric_parameter_columns(groups, age_column)
    pop_s = population_by_age.copy()
    pop_s.index = pop_s.index.astype(int)

    for _, row in groups.iterrows():
        lo = int(row["_age_lo"])
        hi = int(row["_age_hi"])
        age_mask = (out["age"] >= lo) & (out["age"] <= hi)
        ages = out.loc[age_mask, "age"].astype(int).to_numpy()
        weights = pop_s.reindex(ages).to_numpy(float)
        if not np.isfinite(weights).any() or np.nansum(weights) <= 0:
            raise ValueError(
                f"Population weights missing or zero for age band {lo}-{hi}. "
                "Provide single-year population values for every age in each band."
            )
        weights = np.where(np.isfinite(weights), weights, 0.0)

        for col in value_cols:
            target = pd.to_numeric(pd.Series([row[col]]), errors="coerce").iloc[0]
            if not np.isfinite(target):
                continue
            baseline = pd.to_numeric(out.loc[age_mask, col], errors="coerce").to_numpy(float)
            if not np.isfinite(baseline).any():
                out.loc[age_mask, col] = float(target)
                continue

            baseline = np.where(np.isfinite(baseline), baseline, np.nanmean(baseline))
            denom = float(np.average(baseline, weights=weights))
            if abs(denom) < 1e-12:
                out.loc[age_mask, col] = float(target)
            else:
                out.loc[age_mask, col] = baseline * (float(target) / denom)
    return out


def convert_grouped_age_table(
    df: pd.DataFrame,
    method: str = METHOD_PIECEWISE,
    age_column: str | None = None,
    allow_duplicates: bool = False,
    population_by_age: Optional[pd.Series] = None,
) -> tuple[pd.DataFrame, dict]:
    """
    Convert grouped-age rows into single-year rows according to the selected method.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown conversion method '{method}'. Choose one of: {METHODS}")

    src_col = _find_column(df, AGE_GROUP_CANDIDATES, age_column, "age-group")
    groups = _prepare_group_rows(df, src_col)
    piecewise = _expand_piecewise(groups, src_col, allow_duplicates=allow_duplicates)

    if method == METHOD_PIECEWISE:
        out = piecewise
    elif method == METHOD_INTERPOLATED:
        out = _apply_interpolation(groups, piecewise, src_col)
    else:
        if population_by_age is None:
            raise ValueError(
                "population_disaggregated method requires population_by_age values."
            )
        interpolated = _apply_interpolation(groups, piecewise, src_col)
        out = _apply_population_disaggregation(
            groups, interpolated, src_col, population_by_age
        )

    meta = {
        "method": method,
        "age_column": src_col,
        "input_rows": len(df),
        "output_rows": len(out),
        "age_min": int(out["age"].min()),
        "age_max": int(out["age"].max()),
    }
    return out, meta


def expand_grouped_ages(
    df: pd.DataFrame,
    age_column: str | None = None,
    allow_duplicates: bool = False,
) -> pd.DataFrame:
    """
    Backward-compatible wrapper for piecewise constant expansion.
    """
    out, _ = convert_grouped_age_table(
        df,
        method=METHOD_PIECEWISE,
        age_column=age_column,
        allow_duplicates=allow_duplicates,
    )
    return out


def load_population_by_age(
    path: pathlib.Path | str,
    age_column: str | None = None,
    population_column: str | None = None,
) -> pd.Series:
    df = _read_table(pathlib.Path(path))
    return _build_population_series(df, age_col=age_column, population_col=population_column)


def _default_output_path(input_path: pathlib.Path) -> pathlib.Path:
    return input_path.with_name(f"{input_path.stem}_single_year{input_path.suffix}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Convert grouped-age DisMod parameter files into single-year age rows."
        )
    )
    parser.add_argument("input_path", help="Input CSV/XLSX file with grouped ages.")
    parser.add_argument(
        "output_path",
        nargs="?",
        help="Output CSV/XLSX path (default: <input>_single_year.<ext>).",
    )
    parser.add_argument(
        "--method",
        choices=METHODS,
        default=METHOD_PIECEWISE,
        help="Age conversion method.",
    )
    parser.add_argument(
        "--age-column",
        default=None,
        help="Column containing grouped ages like '10-15' (auto-detected if omitted).",
    )
    parser.add_argument(
        "--allow-duplicates",
        action="store_true",
        help="Allow duplicate ages in output (off by default).",
    )
    parser.add_argument(
        "--population-file",
        default=None,
        help="CSV/XLSX with single-year age and population (required for population_disaggregated).",
    )
    parser.add_argument("--population-age-column", default=None, help="Age column in population file.")
    parser.add_argument("--population-value-column", default=None, help="Population value column in population file.")

    args = parser.parse_args()

    input_path = pathlib.Path(args.input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    output_path = (
        pathlib.Path(args.output_path)
        if args.output_path
        else _default_output_path(input_path)
    )

    population_by_age = None
    if args.method == METHOD_POPULATION:
        if not args.population_file:
            raise ValueError("--population-file is required for population_disaggregated.")
        population_by_age = load_population_by_age(
            args.population_file,
            age_column=args.population_age_column,
            population_column=args.population_value_column,
        )

    df = _read_table(input_path)
    out_df, meta = convert_grouped_age_table(
        df,
        method=args.method,
        age_column=args.age_column,
        allow_duplicates=args.allow_duplicates,
        population_by_age=population_by_age,
    )
    _write_table(out_df, output_path)

    print(f"Method: {meta['method']}")
    print(f"Input rows: {meta['input_rows']}")
    print(f"Output rows: {meta['output_rows']}")
    print(f"Age range: {meta['age_min']}-{meta['age_max']}")
    print(f"Wrote: {output_path}")


if __name__ == "__main__":
    main()
