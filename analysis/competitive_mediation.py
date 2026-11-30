"""Competitive indirect effects using the 180-person, HA5-deleted dataset."""

from __future__ import annotations

if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run_all import run_group

    run_group("competitive_mediation")
    raise SystemExit


from functools import lru_cache


import numpy as np
import pandas as pd
import statsmodels.api as sm

from analysis import core as ac


STRESSORS = list(ac.COGNITIVE)
MEDIATOR = ac.MEDIATOR
OUTCOMES = list(ac.OUTCOMES)
COVARIATES = list(ac.FULL_CONTROLS)


def standardize(frame: pd.DataFrame) -> pd.DataFrame:
    return (frame - frame.mean()) / frame.std(ddof=0)


def empirical_p(values: np.ndarray) -> float:
    left = (np.sum(values <= 0) + 1) / (len(values) + 1)
    right = (np.sum(values >= 0) + 1) / (len(values) + 1)
    return float(min(1.0, 2 * min(left, right)))


@lru_cache(maxsize=1)
def calculate(bootstrap=5000, seed=20260829):
    needed = [*STRESSORS, MEDIATOR, *OUTCOMES, *COVARIATES]
    data = ac.load_data()[needed].apply(pd.to_numeric, errors="coerce").dropna()
    if len(data) != 180:
        raise ValueError(f"Expected 180 complete cases, found {len(data)}.")
    z = standardize(data)
    a_predictors = [*STRESSORS, *COVARIATES]
    y_predictors = [*STRESSORS, MEDIATOR, *COVARIATES]
    a_model = sm.OLS(z[MEDIATOR], sm.add_constant(z[a_predictors])).fit(cov_type="HC3")
    y_models = {
        outcome: sm.OLS(z[outcome], sm.add_constant(z[y_predictors])).fit(cov_type="HC3")
        for outcome in OUTCOMES
    }
    rng = np.random.default_rng(seed)
    n = len(z)
    a_design = np.column_stack([np.ones(n), z[a_predictors].to_numpy()])
    y_design = np.column_stack([np.ones(n), z[y_predictors].to_numpy()])
    mediator_values = z[MEDIATOR].to_numpy()
    outcome_values = z[OUTCOMES].to_numpy()
    draws = np.empty((bootstrap, len(OUTCOMES), len(STRESSORS)))
    b_position = 1 + len(STRESSORS)
    for replication in range(bootstrap):
        indices = rng.integers(0, n, n)
        a_fit = np.linalg.lstsq(a_design[indices], mediator_values[indices], rcond=None)[0]
        y_fit = np.linalg.lstsq(y_design[indices], outcome_values[indices], rcond=None)[0]
        draws[replication] = y_fit[b_position, :, None] * a_fit[1:b_position]

    rows = []
    for outcome_index, outcome in enumerate(OUTCOMES):
        b_value = float(y_models[outcome].params[MEDIATOR])
        for stressor_index, stressor in enumerate(STRESSORS):
            values = draws[:, outcome_index, stressor_index]
            lower, upper = np.quantile(values, [.025, .975])
            rows.append({
                "Predictor": ac.LABELS[stressor],
                "Mediator": ac.LABELS[MEDIATOR],
                "Outcome": ac.LABELS[outcome],
                "Path a": float(a_model.params[stressor]),
                "Path b": b_value,
                "Indirect effect ab": float(a_model.params[stressor] * b_value),
                "Bootstrap CI lower": float(lower),
                "Bootstrap CI upper": float(upper),
                "Bootstrap p": empirical_p(values),
                "Conclusion": "CI excludes zero" if lower > 0 or upper < 0 else "CI includes zero",
                "n": n,
                "Bootstrap resamples": bootstrap,
                "Covariates": "; ".join(ac.LABELS[name] for name in COVARIATES),
            })
    result = pd.DataFrame(rows)
    path_rows = []
    for stressor in STRESSORS:
        path_rows.append({
            "Model": "Mediator model",
            "Path": "a",
            "Predictor": ac.LABELS[stressor],
            "Outcome": ac.LABELS[MEDIATOR],
            "Standardized beta": float(a_model.params[stressor]),
            "HC3 SE": float(a_model.bse[stressor]),
            "p": float(a_model.pvalues[stressor]),
            "n": n,
        })
    for outcome in OUTCOMES:
        path_rows.append({
            "Model": f"Outcome model: {ac.LABELS[outcome]}",
            "Path": "b",
            "Predictor": ac.LABELS[MEDIATOR],
            "Outcome": ac.LABELS[outcome],
            "Standardized beta": float(y_models[outcome].params[MEDIATOR]),
            "HC3 SE": float(y_models[outcome].bse[MEDIATOR]),
            "p": float(y_models[outcome].pvalues[MEDIATOR]),
            "n": n,
        })
    return result, pd.DataFrame(path_rows)
