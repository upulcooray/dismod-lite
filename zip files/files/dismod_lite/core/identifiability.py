"""
Identifiability analysis for the DisMod-Lite parameter system.

Returns a structured result rather than a bare boolean, so the solver
and UI can give the user a meaningful message about what is missing.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional
from core.equation_registry import EQUATIONS


@dataclass
class IdentifiabilityResult:
    is_identifiable: bool
    unknown: List[str]
    solvable: List[str]
    unsolvable: List[str]
    message: str

    def __bool__(self):
        return self.is_identifiable


def check_identifiability(data: Dict[str, Optional[object]]) -> IdentifiabilityResult:
    """
    Assess whether the system of equations can resolve all unknown parameters.

    Parameters
    ----------
    data : dict
        Maps parameter name → array (known) or None (unknown).

    Returns
    -------
    IdentifiabilityResult
    """
    # Core solvable parameters (exclude virtual keys like excess_mortality_from_cfr)
    CORE_PARAMS = [
        "prevalence", "incidence", "remission",
        "excess_mortality", "background_mortality", "case_fatality",
    ]

    unknown = [k for k in CORE_PARAMS if data.get(k) is None]

    solvable = []
    unsolvable = []

    # Build a working copy of what's known, then simulate propagation
    known = {k for k, v in data.items() if v is not None}

    changed = True
    while changed:
        changed = False
        for eq_key, rule in EQUATIONS.items():
            if rule["inputs"] is None:
                continue
            target = rule.get("writes_to", eq_key)
            if target in known:
                continue
            deps = rule["inputs"]
            if all(d in known for d in deps):
                known.add(target)
                if target in unknown and target not in solvable:
                    solvable.append(target)
                changed = True

    unsolvable = [p for p in unknown if p not in solvable]

    # case_fatality is always derivable once chi, R, mu are known —
    # mark it solvable even if not in equations as a direct target
    if "case_fatality" in unsolvable:
        if all(p in known for p in ["excess_mortality", "remission", "background_mortality"]):
            unsolvable.remove("case_fatality")
            solvable.append("case_fatality")

    is_identifiable = len(unsolvable) == 0

    if is_identifiable:
        if not unknown:
            message = "All parameters are known — no solving required."
        else:
            message = f"System is identifiable. Will solve: {solvable}."
    else:
        lines = [f"System is NOT identifiable. Cannot solve: {unsolvable}."]
        for p in unsolvable:
            rule = EQUATIONS.get(p)
            if rule and rule["inputs"] is None:
                lines.append(
                    f"  • '{p}' requires external data (life table) — it cannot be derived."
                )
            else:
                all_deps = []
                for eq_key, r in EQUATIONS.items():
                    if r.get("writes_to", eq_key) == p and r["inputs"]:
                        all_deps.append(r["inputs"])
                missing = [d for deps in all_deps for d in deps if data.get(d) is None]
                lines.append(
                    f"  • '{p}' cannot be solved — missing inputs: {list(set(missing))}."
                )
        message = "\n".join(lines)

    return IdentifiabilityResult(
        is_identifiable=is_identifiable,
        unknown=unknown,
        solvable=solvable,
        unsolvable=unsolvable,
        message=message,
    )
