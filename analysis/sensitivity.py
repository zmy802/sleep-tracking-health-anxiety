"""Distribution checks, Spearman sensitivity, and hierarchical regression.

All analyses use the same 180-person core sample. No records are removed and
no variables are recoded. Sleep data-related health anxiety uses the revised
six-item score that excludes HA5, as defined in analysis_common.py.
"""

from __future__ import annotations

if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run_all import run_group

    run_group("sensitivity")
    raise SystemExit


from functools import lru_cache

from pathlib import Path


import numpy as np
import pandas as pd
import statsmodels.api as sm

from analysis import core as ac


MODEL_SPECS = [
    ("Model 1", [ac.MEDIATOR]),
    ("Model 2", [ac.MEDIATOR, ac.GENERAL_ANXIETY, "prior_sleep_problem"]),
    ("Model 3", [ac.MEDIATOR, ac.GENERAL_ANXIETY, "prior_sleep_problem", *ac.COGNITIVE]),
    ("Model 4", [
        ac.MEDIATOR,
        ac.GENERAL_ANXIETY,
        "prior_sleep_problem",
        *ac.COGNITIVE,
        "age",
        "gender_female",
        "use_duration",
        "view_frequency",
    ]),
]


def hierarchical_regression(data: pd.DataFrame):
    required = ["subjective_sleep_quality", *MODEL_SPECS[-1][1]]
    frame = data[required].apply(pd.to_numeric, errors="coerce").dropna()
    if len(frame) != 180:
        raise ValueError(f"All hierarchical models must use n=180; found n={len(frame)}.")
    z = (frame - frame.mean()) / frame.std(ddof=0)

    coefficient_rows = []
    fit_rows = []
    models = {}
    previous_r2 = 0.0
    for model_name, predictors in MODEL_SPECS:
        design = sm.add_constant(z[predictors], has_constant="add")
        model = sm.OLS(z["subjective_sleep_quality"], design).fit(cov_type="HC3", use_t=True)
        models[model_name] = model
        confidence = model.conf_int()
        for predictor in predictors:
            coefficient_rows.append({
                "Model": model_name,
                "Predictor": ac.LABELS[predictor],
                "Standardized beta": float(model.params[predictor]),
                "HC3 SE": float(model.bse[predictor]),
                "t": float(model.tvalues[predictor]),
                "p": float(model.pvalues[predictor]),
                "CI lower": float(confidence.loc[predictor, 0]),
                "CI upper": float(confidence.loc[predictor, 1]),
                "n": len(frame),
            })
        fit_rows.append({
            "Model": model_name,
            "Predictors": "; ".join(ac.LABELS[name] for name in predictors),
            "n": len(frame),
            "R squared": float(model.rsquared),
            "Adjusted R squared": float(model.rsquared_adj),
            "Delta R squared": float(model.rsquared - previous_r2),
            "F": float(model.fvalue),
            "Model p": float(model.f_pvalue),
        })
        previous_r2 = model.rsquared

    coefficients = pd.DataFrame(coefficient_rows)
    key = coefficients[coefficients["Predictor"].isin([
        ac.LABELS[ac.MEDIATOR], ac.LABELS[ac.GENERAL_ANXIETY]
    ])].copy()
    return frame, z, models, coefficients, key, pd.DataFrame(fit_rows)


def influential_point_sensitivity(frame: pd.DataFrame) -> pd.DataFrame:
    """Re-estimate Model 4 after excluding observations with Cook's D > 4/n."""
    predictors = MODEL_SPECS[-1][1]
    full_z = (frame - frame.mean()) / frame.std(ddof=0)
    full_design = sm.add_constant(full_z[predictors], has_constant="add")
    diagnostic_model = sm.OLS(full_z["subjective_sleep_quality"], full_design).fit()
    cooks = diagnostic_model.get_influence().cooks_distance[0]
    threshold = 4 / len(full_z)
    keep = cooks <= threshold

    reduced = frame.loc[keep].copy()
    reduced_z = (reduced - reduced.mean()) / reduced.std(ddof=0)
    reduced_model = sm.OLS(
        reduced_z["subjective_sleep_quality"],
        sm.add_constant(reduced_z[predictors], has_constant="add"),
    ).fit(cov_type="HC3", use_t=True)
    full_model = sm.OLS(
        full_z["subjective_sleep_quality"],
        full_design,
    ).fit(cov_type="HC3", use_t=True)

    rows = []
    for analysis, model, n_value, excluded in [
        ("Full Model 4", full_model, len(full_z), 0),
        ("Exclude Cook's D > 4/n", reduced_model, len(reduced_z), int((~keep).sum())),
    ]:
        for predictor in [ac.MEDIATOR, ac.GENERAL_ANXIETY]:
            interval = model.conf_int().loc[predictor]
            rows.append({
                "Analysis": analysis,
                "Predictor": ac.LABELS[predictor],
                "Standardized beta": float(model.params[predictor]),
                "HC3 SE": float(model.bse[predictor]),
                "t": float(model.tvalues[predictor]),
                "p": float(model.pvalues[predictor]),
                "CI lower": float(interval.iloc[0]),
                "CI upper": float(interval.iloc[1]),
                "n": n_value,
                "Excluded n": excluded,
                "Cook's D threshold": threshold,
                "R squared": float(model.rsquared),
                "Adjusted R squared": float(model.rsquared_adj),
            })
    result = pd.DataFrame(rows)
    full_health = result[
        (result["Analysis"] == "Full Model 4")
        & (result["Predictor"] == ac.LABELS[ac.MEDIATOR])
    ]["Standardized beta"].iloc[0]
    result["Change in health-anxiety beta vs full model"] = np.where(
        result["Analysis"].eq("Exclude Cook's D > 4/n")
        & result["Predictor"].eq(ac.LABELS[ac.MEDIATOR]),
        result["Standardized beta"] - full_health,
        np.nan,
    )
    return result


@lru_cache(maxsize=1)
def hierarchical():
    return hierarchical_regression(ac.load_data())
