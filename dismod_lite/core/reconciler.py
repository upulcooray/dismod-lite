"""
reconciler.py — adjust epidemiologically inconsistent input parameters.

Problem
-------
When all five DisMod parameters are supplied but do not satisfy the
steady-state constraint  I = (R + μ + χ) · P,  the results table would
otherwise show the raw (inconsistent) inputs unchanged.

This module finds the *minimum adjustment* to the supplied parameters
that makes them exactly consistent, subject to:
  - Each parameter stays within its epidemiological bounds (≥0, prevalence ≤1)
  - Parameters the user trusts more are adjusted less (controlled by weights)
  - background_mortality is never adjusted (it comes from a life table)

Method
------
For each age point independently, we minimise a weighted least-squares
objective:

    min  Σ  w_k * (θ_k - θ_k^obs)²
    s.t. I = (R + μ + χ) · P          (DisMod constraint, exact)
         θ_k ≥ 0  for all k
         P ≤ 1

Because the constraint is linear in (I, R, χ, P) for fixed μ, this is
a quadratic programme at each age, which scipy.optimize.minimize solves
efficiently.

Usage
-----
    reconciler = ConsistencyReconciler(weight_prevalence=2.0)
    adj_df, report = reconciler.reconcile(results_df, supplied_params)
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass
from scipy.optimize import minimize

ADJUSTABLE = ["prevalence", "incidence", "remission", "excess_mortality"]
EPSILON = 1e-12


@dataclass
class ReconciliationReport:
    """Summary statistics from the reconciliation run."""
    n_ages: int
    max_abs_adjustment: dict
    mean_abs_adjustment: dict
    max_relative_error_before: float
    max_relative_error_after: float
    converged_fraction: float
    adjusted_params: list


def _reconcile_one_age(P_obs, I_obs, R_obs, chi_obs, mu, w_opt):
    """
    Reconcile one age point via SLSQP.
    x = [P, I, R, chi]; mu is fixed.
    Returns (P, I, R, chi, converged).
    """
    obs = np.array([P_obs, I_obs, R_obs, chi_obs], dtype=float)
    if np.any(np.isnan(obs)) or np.isnan(mu):
        return P_obs, I_obs, R_obs, chi_obs, False

    # Already consistent?
    if abs(I_obs - (R_obs + chi_obs + mu) * P_obs) < EPSILON * max(abs(I_obs), 1e-8):
        return P_obs, I_obs, R_obs, chi_obs, True

    def obj(x):  return float(np.sum(w_opt * (x - obs) ** 2))
    def jac(x):  return 2.0 * w_opt * (x - obs)

    constraints = [{"type": "eq",
                    "fun": lambda x: x[1] - (x[2] + x[3] + mu) * x[0],
                    "jac": lambda x: np.array([-(x[2]+x[3]+mu), 1.0, -x[0], -x[0]])}]
    bounds = [(0.0, 1.0), (0.0, None), (0.0, None), (0.0, None)]

    res = minimize(obj, obs.copy(), jac=jac, method="SLSQP",
                   bounds=bounds, constraints=constraints,
                   options={"maxiter": 300, "ftol": 1e-13})

    if res.success or res.fun < 1e-10:
        return float(res.x[0]), float(res.x[1]), float(res.x[2]), float(res.x[3]), True
    return P_obs, I_obs, R_obs, chi_obs, False


class ConsistencyReconciler:
    """
    Adjusts supplied DisMod parameters to satisfy the steady-state constraint.

    Parameters
    ----------
    weight_* : float
        Trust weights. Higher → that parameter is adjusted less.
        background_mortality is always pinned (never adjusted).
    """

    def __init__(self, weight_prevalence=1.0, weight_incidence=1.0,
                 weight_remission=1.0, weight_excess_mortality=1.0):
        self.user_weights = {
            "prevalence":       weight_prevalence,
            "incidence":        weight_incidence,
            "remission":        weight_remission,
            "excess_mortality": weight_excess_mortality,
        }

    def reconcile(self, df: pd.DataFrame, supplied_params: list[str]):
        """
        Run per-age reconciliation.

        Parameters
        ----------
        df : DataFrame with all six parameter columns present.
        supplied_params : list of params originally provided by the user
                         (derived params get effectively infinite weight —
                          we don't want to disturb what the solver just computed).

        Returns
        -------
        adj_df : DataFrame — original columns preserved; adjusted values in
                 new '*_adjusted' columns.
        report : ReconciliationReport
        """
        for col in ["prevalence","incidence","remission","excess_mortality","background_mortality"]:
            if col not in df.columns:
                raise ValueError(f"Missing column: {col}")

        age  = df["age"].to_numpy()
        P_o  = df["prevalence"].to_numpy(float)
        I_o  = df["incidence"].to_numpy(float)
        R_o  = df["remission"].to_numpy(float)
        c_o  = df["excess_mortality"].to_numpy(float)
        mu   = df["background_mortality"].to_numpy(float)
        n    = len(age)

        # Effective weights: params NOT supplied get near-inf weight
        w = []
        for p in ADJUSTABLE:
            if p not in supplied_params:
                w.append(1e10)
            else:
                w.append(max(self.user_weights.get(p, 1.0), EPSILON))
        w_opt = np.array(w, dtype=float)

        P_a  = P_o.copy();  I_a = I_o.copy()
        R_a  = R_o.copy();  c_a = c_o.copy()
        conv = np.zeros(n, bool)

        for i in range(n):
            P_a[i], I_a[i], R_a[i], c_a[i], conv[i] = \
                _reconcile_one_age(P_o[i], I_o[i], R_o[i], c_o[i], mu[i], w_opt)

        # Build output
        adj_df = df.copy()
        adj_df["prevalence_adjusted"]       = P_a
        adj_df["incidence_adjusted"]        = I_a
        adj_df["remission_adjusted"]        = R_a
        adj_df["excess_mortality_adjusted"] = c_a
        denom = R_a + c_a + mu
        adj_df["case_fatality_adjusted"] = np.where(
            denom > EPSILON, c_a / np.maximum(denom, EPSILON), 0.0)

        # Report
        pairs = [("prevalence",P_o,P_a),("incidence",I_o,I_a),
                 ("remission",R_o,R_a),("excess_mortality",c_o,c_a)]
        max_abs, mean_abs, actually_adj = {}, {}, []
        for name, orig, adj in pairs:
            d = np.abs(adj - orig)
            max_abs[name]  = float(np.nanmax(d))
            mean_abs[name] = float(np.nanmean(d))
            if max_abs[name] > 1e-10:
                actually_adj.append(name)

        I_before = (R_o + c_o + mu) * P_o
        I_after  = (R_a + c_a + mu) * P_a
        rerr_b = np.where(np.abs(I_o)>EPSILON, np.abs(I_o-I_before)/np.abs(I_o), 0.0)
        rerr_a = np.where(np.abs(I_a)>EPSILON, np.abs(I_a-I_after)/np.abs(I_a), 0.0)

        report = ReconciliationReport(
            n_ages=n,
            max_abs_adjustment=max_abs,
            mean_abs_adjustment=mean_abs,
            max_relative_error_before=float(np.nanmax(rerr_b)),
            max_relative_error_after=float(np.nanmax(rerr_a)),
            converged_fraction=float(conv.mean()),
            adjusted_params=actually_adj,
        )
        return adj_df, report

    def adjustment_table(self, adj_df: pd.DataFrame) -> pd.DataFrame:
        """
        Return a long-format comparison table showing only rows where
        a meaningful adjustment was made.
        """
        rows = []
        pairs = [("prevalence","prevalence_adjusted"),
                 ("incidence","incidence_adjusted"),
                 ("remission","remission_adjusted"),
                 ("excess_mortality","excess_mortality_adjusted")]
        for orig_col, adj_col in pairs:
            if orig_col not in adj_df or adj_col not in adj_df:
                continue
            orig = adj_df[orig_col].to_numpy()
            adj  = adj_df[adj_col].to_numpy()
            diff = adj - orig
            rel  = np.where(np.abs(orig)>EPSILON, 100.0*diff/np.abs(orig), np.nan)
            for i, age_val in enumerate(adj_df["age"]):
                if abs(diff[i]) > 1e-10:
                    rows.append({
                        "age":               int(age_val),
                        "parameter":         orig_col,
                        "original":          round(float(orig[i]), 7),
                        "adjusted":          round(float(adj[i]),  7),
                        "absolute_change":   round(float(diff[i]), 8),
                        "relative_change_%": round(float(rel[i]),  4) if not np.isnan(rel[i]) else None,
                    })
        return pd.DataFrame(rows)
