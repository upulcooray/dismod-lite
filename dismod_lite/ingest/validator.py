"""
validator.py — range-checks and data-quality validation for DisMod inputs.

Returns a list of ValidationIssue objects rather than raising immediately,
so the UI can display all problems to the user at once.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional
import numpy as np


@dataclass
class ValidationIssue:
    level: str       # 'error' | 'warning'
    parameter: str
    message: str

    def __str__(self):
        icon = "❌" if self.level == "error" else "⚠️"
        return f"{icon} [{self.parameter}] {self.message}"


class ValidationResult:
    def __init__(self, issues: List[ValidationIssue]):
        self.issues = issues

    @property
    def errors(self):
        return [i for i in self.issues if i.level == "error"]

    @property
    def warnings(self):
        return [i for i in self.issues if i.level == "warning"]

    @property
    def is_valid(self):
        return len(self.errors) == 0

    def summary(self) -> str:
        if self.is_valid and not self.warnings:
            return "✅ All inputs passed validation."
        lines = []
        for issue in self.issues:
            lines.append(str(issue))
        return "\n".join(lines)


def validate_parameters(
    age: np.ndarray,
    prevalence: Optional[np.ndarray],
    incidence: Optional[np.ndarray],
    remission: Optional[np.ndarray],
    excess_mortality: Optional[np.ndarray],
    background_mortality: Optional[np.ndarray],
    case_fatality: Optional[np.ndarray] = None,
) -> ValidationResult:
    """
    Validate DisMod input arrays.

    Checks performed
    ----------------
    - age must be strictly increasing and non-negative
    - prevalence ∈ [0, 1]
    - case_fatality ∈ [0, 1]
    - all rates (incidence, remission, excess_mortality, background_mortality) ≥ 0
    - arrays must be the same length as age
    - NaN fraction reported as a warning if > 5 %
    - CFR and excess_mortality consistency check (if both supplied)
    """
    issues: List[ValidationIssue] = []
    n = len(age)

    # ── Age vector ───────────────────────────────────────────────────────
    if np.any(np.diff(age) <= 0):
        issues.append(ValidationIssue(
            "error", "age",
            "Age vector must be strictly increasing. Check for duplicates or out-of-order values."
        ))
    if np.any(age < 0):
        issues.append(ValidationIssue("error", "age", "Age values must be non-negative."))

    # ── Per-parameter checks ─────────────────────────────────────────────
    checks = {
        "prevalence":           (prevalence,           0.0, 1.0,  True),
        "incidence":            (incidence,            0.0, None, True),
        "remission":            (remission,            0.0, None, True),
        "excess_mortality":     (excess_mortality,     0.0, None, True),
        "background_mortality": (background_mortality, 0.0, None, True),
        "case_fatality":        (case_fatality,        0.0, 1.0,  True),
    }

    for pname, (arr, lo, hi, _) in checks.items():
        if arr is None:
            continue

        # Length check
        if len(arr) != n:
            issues.append(ValidationIssue(
                "error", pname,
                f"Length {len(arr)} does not match age length {n}."
            ))
            continue

        # NaN check
        nan_count = int(np.sum(np.isnan(arr)))
        if nan_count > 0:
            frac = nan_count / n
            lvl = "error" if frac > 0.5 else "warning"
            issues.append(ValidationIssue(
                lvl, pname,
                f"{nan_count} NaN values ({frac:.0%} of ages). "
                + ("Too many to solve reliably." if lvl == "error"
                   else "These ages will produce NaN outputs.")
            ))

        # Range checks on finite values
        finite = arr[np.isfinite(arr)]
        if len(finite) == 0:
            continue

        if lo is not None and np.any(finite < lo):
            bad = int(np.sum(finite < lo))
            issues.append(ValidationIssue(
                "error", pname,
                f"{bad} value(s) below minimum {lo}. {pname} must be ≥ {lo}."
            ))

        if hi is not None and np.any(finite > hi):
            bad = int(np.sum(finite > hi))
            issues.append(ValidationIssue(
                "error", pname,
                f"{bad} value(s) above maximum {hi}. {pname} must be ≤ {hi}."
            ))

    # ── CFR + excess_mortality consistency (warn if both supplied and conflict) ─
    if (case_fatality is not None and excess_mortality is not None
            and remission is not None and background_mortality is not None):
        denom = remission + excess_mortality + background_mortality
        cfr_implied = np.where(denom > 1e-12, excess_mortality / denom, 0.0)
        finite_mask = np.isfinite(case_fatality) & np.isfinite(cfr_implied)
        if finite_mask.any():
            max_disc = float(np.max(np.abs(case_fatality[finite_mask] - cfr_implied[finite_mask])))
            if max_disc > 0.05:
                issues.append(ValidationIssue(
                    "warning", "case_fatality",
                    f"Supplied CFR and excess_mortality are inconsistent "
                    f"(max discrepancy = {max_disc:.4f}). "
                    "When both are provided, excess_mortality takes precedence "
                    "and CFR will be recomputed."
                ))

    # ── Warn if background_mortality is missing (cannot be derived) ──────
    if background_mortality is None:
        issues.append(ValidationIssue(
            "error", "background_mortality",
            "background_mortality is required and cannot be derived from the "
            "DisMod equations alone. Please supply life-table values."
        ))

    return ValidationResult(issues)
