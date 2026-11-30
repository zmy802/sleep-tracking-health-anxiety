"""VIF diagnostics for the fully adjusted competitive model.

The diagnostic sample is defined exactly as the regression sample: a row must
have non-missing values for the outcome and every predictor in the fully
adjusted model.  VIF itself is calculated from the predictor matrix only.
"""

from __future__ import annotations

if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run_all import run_group

    run_group("vif")
    raise SystemExit


from functools import lru_cache

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

from analysis import core as ac


PREDICTORS = [*ac.COGNITIVE, *ac.FULL_CONTROLS]


def assess_vif(vif: float) -> str:
    """Return a concise descriptive category for a VIF value."""
    if vif < 3:
        return "Low (<3)"
    if vif < 5:
        return "Acceptable, monitor (3–<5)"
    if vif < 10:
        return "Further review needed (5–<10)"
    return "High risk (≥10)"


def calculate_vif(frame: pd.DataFrame, predictors: list[str]) -> pd.DataFrame:
    """Calculate VIF, tolerance, and auxiliary R-squared for predictors."""
    design = sm.add_constant(frame[predictors], has_constant="add")
    matrix = design.to_numpy(dtype=float)
    rows: list[dict[str, object]] = []

    for index, predictor in enumerate(design.columns):
        if predictor == "const":
            continue

        vif = float(variance_inflation_factor(matrix, index))
        tolerance = 0.0 if np.isinf(vif) else 1.0 / vif
        rows.append(
            {
                "Variable": predictor,
                "Predictor": ac.LABELS[predictor],
                "VIF": vif,
                "Tolerance": tolerance,
                "Auxiliary R squared": 1.0 - tolerance,
                "Assessment": assess_vif(vif),
                "Analysis sample n": len(frame),
            }
        )

    return pd.DataFrame(rows)


@lru_cache(maxsize=1)
def calculate():
    data = ac.load_data()
    required = [ac.MEDIATOR, *PREDICTORS]
    numeric = data[required].apply(pd.to_numeric, errors="coerce")
    model_data = numeric.dropna().copy()
    if model_data.empty:
        raise ValueError("No complete cases remain for the fully adjusted model.")
    if len(model_data) <= len(PREDICTORS) + 1:
        raise ValueError("Too few complete cases for stable VIF estimation.")
    missingness = pd.DataFrame(
        {
            "Variable": required,
            "Label": [ac.LABELS[name] for name in required],
            "Missing n": [int(numeric[name].isna().sum()) for name in required],
        }
    )
    diagnostics = calculate_vif(model_data, PREDICTORS)
    core_diagnostics = diagnostics[
        diagnostics["Variable"].isin(ac.COGNITIVE)
    ].reset_index(drop=True)
    return diagnostics, core_diagnostics, missingness
