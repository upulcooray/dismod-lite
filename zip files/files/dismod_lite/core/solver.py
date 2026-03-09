"""
ParameterSolver: iteratively resolves unknown DisMod parameters.

Fixes vs original spec
-----------------------
1. Writes ALL five parameters back to the model (not just three).
2. Calls check_identifiability() before solving and raises a clear error
   if the system cannot be resolved.
3. Tracks which parameters were derived vs. supplied.
4. Applies consistency check after solving and returns residuals.
"""

import numpy as np
import pandas as pd
from core.equation_registry import EQUATIONS
from core.identifiability import check_identifiability


class ParameterSolver:

    def __init__(self, model):
        self.model = model
        self.derived = []      # parameters that were solved (not supplied)
        self.residuals = None  # consistency residuals after solving

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def solve(self) -> pd.DataFrame:
        """
        Solve for all unknown parameters and return a results DataFrame.

        Raises
        ------
        ValueError
            If the system is not identifiable given the known parameters.
        """
        data = self._extract_data()

        # ── Identifiability check ──────────────────────────────────────
        id_result = check_identifiability(data)
        if not id_result:
            raise ValueError(
                f"Cannot solve — system is not identifiable.\n{id_result.message}"
            )

        self.derived = []

        # ── Iterative propagation ──────────────────────────────────────
        changed = True
        while changed:
            changed = False
            for eq_key, rule in EQUATIONS.items():
                if rule["inputs"] is None:
                    continue

                # 'writes_to' lets an equation write to a different param
                # (used for excess_mortality_from_cfr → excess_mortality)
                target = rule.get("writes_to", eq_key)

                if data.get(target) is not None:
                    continue

                deps = rule["inputs"]
                if all(data.get(d) is not None for d in deps):
                    args = [data[d] for d in deps]
                    data[target] = rule["function"](*args)
                    if target not in self.derived:
                        self.derived.append(target)
                    changed = True

        # ── Always derive CFR once chi, R, mu are all known ───────────
        chi = data.get("excess_mortality")
        R   = data.get("remission")
        mu  = data.get("background_mortality")
        if chi is not None and R is not None and mu is not None:
            from core.equation_registry import EPSILON
            cfr = np.where(
                (R + chi + mu) > EPSILON,
                chi / np.maximum(R + chi + mu, EPSILON),
                0.0,
            )
            if data.get("case_fatality") is None:
                data["case_fatality"] = cfr
                self.derived.append("case_fatality")
            else:
                # CFR was supplied — store it but don't mark as derived
                data["case_fatality"] = data["case_fatality"]

        # ── Write ALL parameters back to model ─────────────────────────
        for name in ["prevalence", "incidence", "remission",
                     "excess_mortality", "background_mortality", "case_fatality"]:
            if data.get(name) is not None:
                self.model.set_param(name, data[name])

        # ── Consistency residuals ──────────────────────────────────────
        self.residuals = self._compute_residuals(data)

        return self.model.results()

    def consistency_report(self) -> pd.DataFrame:
        """
        Return a DataFrame comparing observed incidence with the value
        implied by the steady-state constraint I = (R + mu + chi) * P.
        """
        if self.residuals is None:
            raise RuntimeError("Call solve() before requesting consistency_report().")
        return self.residuals

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _extract_data(self) -> dict:
        return {
            "prevalence":           self.model.P,
            "incidence":            self.model.I,
            "remission":            self.model.R,
            "excess_mortality":     self.model.chi,
            "background_mortality": self.model.mu,
            "case_fatality":        self.model.cfr,
        }

    def _compute_residuals(self, data: dict) -> pd.DataFrame:
        """Compute I_observed − I_implied for each age."""
        P   = data.get("prevalence")
        R   = data.get("remission")
        chi = data.get("excess_mortality")
        mu  = data.get("background_mortality")
        I   = data.get("incidence")

        if any(v is None for v in [P, R, chi, mu, I]):
            return pd.DataFrame()

        I_implied = (R + chi + mu) * P
        residual  = I - I_implied
        rel_error = np.where(
            np.abs(I) > 1e-12,
            np.abs(residual) / np.abs(I),
            0.0,
        )

        return pd.DataFrame(
            {
                "age":          self.model.age,
                "I_observed":   I,
                "I_implied":    I_implied,
                "residual":     residual,
                "relative_error": rel_error,
            }
        )
