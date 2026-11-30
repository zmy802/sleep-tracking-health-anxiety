"""Recalculate ESS descriptives and manuscript Table 4 only.

The script uses the fixed 180-person dataset and the revised six-item health
anxiety score that excludes HA5. It does not rerun unrelated analyses.
"""

from __future__ import annotations

if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run_all import run_group

    run_group("ess")
    raise SystemExit


from functools import lru_cache

import numpy as np
import pandas as pd

from analysis import core as ac


OUTCOME = ac.MEDIATOR
BASELINE_PREDICTORS = list(ac.BASE_CONTROLS)
COMPETITIVE_PREDICTORS = [*ac.COGNITIVE, *ac.BASE_CONTROLS]
FULLY_ADJUSTED_PREDICTORS = [*ac.COGNITIVE, *ac.FULL_CONTROLS]


def significance_stars(p_value: float) -> str:
    if p_value < .001:
        return "***"
    if p_value < .01:
        return "**"
    if p_value < .05:
        return "*"
    return ""


def ess_descriptives(data: pd.DataFrame) -> pd.DataFrame:
    ess = pd.to_numeric(data["daytime_sleepiness"], errors="coerce").dropna()
    q1 = float(ess.quantile(.25))
    median = float(ess.quantile(.50))
    q3 = float(ess.quantile(.75))
    above = int((ess > 10).sum())
    return pd.DataFrame([{
        "Variable": "Daytime sleepiness (ESS)",
        "n": len(ess),
        "Median": median,
        "Q1": q1,
        "Q3": q3,
        "IQR": q3 - q1,
        "Minimum": float(ess.min()),
        "Maximum": float(ess.max()),
        "ESS > 10 n": above,
        "ESS > 10 percent": above / len(ess) * 100,
    }])


def fit_model(data: pd.DataFrame, model_name: str, predictors: list[str]):
    model, model_data = ac.fit_hc3(data, OUTCOME, predictors)
    if len(model_data) != 180:
        raise ValueError(f"{model_name} must use n=180; found n={len(model_data)}.")
    return model, model_data


def vif_with_model(model_data: pd.DataFrame, predictors: list[str], model_name: str) -> pd.DataFrame:
    table = ac.vif_frame(model_data, predictors)
    table.insert(0, "Model", model_name)
    table["Tolerance"] = 1 / table["VIF"]
    table["n"] = len(model_data)
    return table


def focal_rows(
    model,
    model_name: str,
    model_group: str,
    focal_predictors: list[str],
    r_squared: float,
    delta_r_squared: float,
    delta_reference: str,
    vif_table: pd.DataFrame,
    n: int,
) -> list[dict[str, object]]:
    confidence = model.conf_int()
    vif_map = vif_table.set_index("Predictor")["VIF"].to_dict()
    rows = []
    for predictor in focal_predictors:
        label = ac.LABELS[predictor]
        p_value = float(model.pvalues[predictor])
        rows.append({
            "Model group": model_group,
            "Model": model_name,
            "Outcome": ac.LABELS[OUTCOME],
            "Predictor": label,
            "Standardized beta": float(model.params[predictor]),
            "HC3 SE": float(model.bse[predictor]),
            "t": float(model.tvalues[predictor]),
            "p": p_value,
            "Significance": significance_stars(p_value),
            "95% CI lower": float(confidence.loc[predictor, 0]),
            "95% CI upper": float(confidence.loc[predictor, 1]),
            "R squared": r_squared,
            "Delta R squared": delta_r_squared,
            "Delta R squared reference": delta_reference,
            "VIF": float(vif_map[label]),
            "N": n,
        })
    return rows


def model_fit_row(
    model,
    model_name: str,
    model_group: str,
    predictors: list[str],
    delta_r_squared: float,
    delta_reference: str,
    n: int,
) -> dict[str, object]:
    return {
        "Model group": model_group,
        "Model": model_name,
        "Predictors": "; ".join(ac.LABELS[name] for name in predictors),
        "N": n,
        "R squared": float(model.rsquared),
        "Adjusted R squared": float(model.rsquared_adj),
        "Delta R squared": delta_r_squared,
        "Delta R squared reference": delta_reference,
        "F": float(model.fvalue),
        "Model p": float(model.f_pvalue),
    }


def table4_analysis(data: pd.DataFrame):
    baseline, baseline_data = fit_model(data, "Baseline controls", BASELINE_PREDICTORS)
    baseline_r2 = float(baseline.rsquared)

    table4_rows: list[dict[str, object]] = []
    fit_rows = [model_fit_row(
        baseline,
        "Baseline controls",
        "Baseline",
        BASELINE_PREDICTORS,
        np.nan,
        "Not applicable",
        len(baseline_data),
    )]
    vif_tables = [vif_with_model(baseline_data, BASELINE_PREDICTORS, "Baseline controls")]

    for predictor in ac.COGNITIVE:
        predictors = [predictor, *BASELINE_PREDICTORS]
        model_name = f"Separate: {ac.LABELS[predictor]}"
        model, model_data = fit_model(data, model_name, predictors)
        vif = vif_with_model(model_data, predictors, model_name)
        delta = float(model.rsquared - baseline_r2)
        table4_rows.extend(focal_rows(
            model, model_name, "Separate", [predictor], float(model.rsquared), delta,
            "Baseline controls (general anxiety + prior sleep problems)", vif, len(model_data)
        ))
        fit_rows.append(model_fit_row(
            model, model_name, "Separate", predictors, delta,
            "Baseline controls", len(model_data)
        ))
        vif_tables.append(vif)

    competitive, competitive_data = fit_model(
        data, "Competitive model", COMPETITIVE_PREDICTORS
    )
    competitive_vif = vif_with_model(
        competitive_data, COMPETITIVE_PREDICTORS, "Competitive model"
    )
    competitive_delta = float(competitive.rsquared - baseline_r2)
    table4_rows.extend(focal_rows(
        competitive,
        "Competitive model",
        "Competitive",
        list(ac.COGNITIVE),
        float(competitive.rsquared),
        competitive_delta,
        "Baseline controls (general anxiety + prior sleep problems)",
        competitive_vif,
        len(competitive_data),
    ))
    fit_rows.append(model_fit_row(
        competitive,
        "Competitive model",
        "Competitive",
        COMPETITIVE_PREDICTORS,
        competitive_delta,
        "Baseline controls",
        len(competitive_data),
    ))
    vif_tables.append(competitive_vif)

    fully, fully_data = fit_model(
        data, "Fully adjusted model", FULLY_ADJUSTED_PREDICTORS
    )
    fully_vif = vif_with_model(
        fully_data, FULLY_ADJUSTED_PREDICTORS, "Fully adjusted model"
    )
    fully_delta = float(fully.rsquared - competitive.rsquared)
    table4_rows.extend(focal_rows(
        fully,
        "Fully adjusted model",
        "Fully adjusted",
        list(ac.COGNITIVE),
        float(fully.rsquared),
        fully_delta,
        "Competitive model",
        fully_vif,
        len(fully_data),
    ))
    fit_rows.append(model_fit_row(
        fully,
        "Fully adjusted model",
        "Fully adjusted",
        FULLY_ADJUSTED_PREDICTORS,
        fully_delta,
        "Competitive model",
        len(fully_data),
    ))
    vif_tables.append(fully_vif)

    return (
        pd.DataFrame(table4_rows),
        pd.DataFrame(fit_rows),
        pd.concat(vif_tables, ignore_index=True),
    )


@lru_cache(maxsize=1)
def regression():
    return table4_analysis(ac.load_data())
