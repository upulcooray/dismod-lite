"""
Equation registry: symbolic definitions of the DisMod steady-state relationships.

Steady-state constraint:  I = (R + mu + chi) * P

All equations include a division guard (EPSILON) to prevent division by zero
when prevalence approaches 0 at young ages.

Each entry maps a derivable parameter to:
    inputs : ordered list of parameter names fed to the function
    function: vectorised numpy lambda that computes the parameter
"""

import numpy as np

# Small floor applied when dividing by prevalence to avoid NaN / inf.
EPSILON = 1e-12


EQUATIONS = {

    "incidence": {
        "inputs": ["prevalence", "remission", "excess_mortality", "background_mortality"],
        "function": lambda P, R, chi, mu: (R + chi + mu) * np.clip(P, 0, None),
        "description": "I = (R + chi + mu) * P",
    },

    "remission": {
        "inputs": ["incidence", "prevalence", "excess_mortality", "background_mortality"],
        "function": lambda I, P, chi, mu: np.where(
            P > EPSILON, I / np.maximum(P, EPSILON) - chi - mu, 0.0
        ),
        "description": "R = I/P - chi - mu",
    },

    "excess_mortality": {
        "inputs": ["incidence", "prevalence", "remission", "background_mortality"],
        "function": lambda I, P, R, mu: np.where(
            P > EPSILON, I / np.maximum(P, EPSILON) - R - mu, 0.0
        ),
        "description": "chi = I/P - R - mu",
    },

    "prevalence": {
        "inputs": ["incidence", "remission", "excess_mortality", "background_mortality"],
        "function": lambda I, R, chi, mu: np.where(
            (R + chi + mu) > EPSILON,
            I / np.maximum(R + chi + mu, EPSILON),
            0.0,
        ),
        "description": "P = I / (R + chi + mu)",
    },

    # background_mortality cannot be derived from the DisMod constraint alone —
    # it requires external life-table data.  We expose a placeholder so the
    # identifiability checker can report a meaningful error.
    "background_mortality": {
        "inputs": None,   # marks as externally required
        "function": None,
        "description": "mu must be supplied from a life table (not derivable)",
    },

    # ── Case Fatality Rate ────────────────────────────────────────────────────
    # CFR = chi / (R + chi + mu)
    # Interpretation: probability that a diseased person dies from the disease
    # (as opposed to recovering or dying from other causes).
    "case_fatality": {
        "inputs": ["excess_mortality", "remission", "background_mortality"],
        "function": lambda chi, R, mu: np.where(
            (R + chi + mu) > EPSILON,
            chi / np.maximum(R + chi + mu, EPSILON),
            0.0,
        ),
        "description": "CFR = chi / (R + chi + mu)",
    },

    # Inverse: derive excess_mortality from CFR when chi is unknown but CFR is supplied.
    # chi = CFR * (R + mu) / (1 - CFR)
    # Note: this equation is only used by the solver when excess_mortality is None
    # and case_fatality is provided. The standard excess_mortality equation
    # (from the DisMod constraint) takes precedence when incidence and prevalence
    # are known; this path handles the CFR-only scenario.
    "excess_mortality_from_cfr": {
        "inputs": ["case_fatality", "remission", "background_mortality"],
        "function": lambda cfr, R, mu: np.where(
            cfr < (1.0 - EPSILON),
            cfr * (R + mu) / np.maximum(1.0 - cfr, EPSILON),
            np.inf,   # CFR=1 → chi → ∞ (instant death, no recovery possible)
        ),
        "description": "chi = CFR * (R + mu) / (1 - CFR)  [inverse CFR formula]",
        # Special: this equation writes to 'excess_mortality', not its own key.
        "writes_to": "excess_mortality",
    },
}
