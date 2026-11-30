from __future__ import annotations

if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run_all import run_group

    run_group("core")
    raise SystemExit


import math
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import pearsonr
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

from analysis.survey import CSV_PATH, PUBLIC_WORKBOOK_PATH, WORKBOOK_PATH, read_rows


ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = WORKBOOK_PATH
ANALYSIS_DATA = ROOT / "data" / "private" / "analysis_data.csv"

COGNITIVE = [
    "inaccuracy",
    "data_perception_discrepancy",
    "pursuit_perfect_data",
]
MEDIATOR = "sleep_data_health_anxiety"
GENERAL_ANXIETY = "general_anxiety"
OUTCOMES = ["subjective_sleep_quality", "daytime_sleepiness"]
BASE_CONTROLS = [GENERAL_ANXIETY, "prior_sleep_problem"]
FULL_CONTROLS = [
    "age",
    "gender_female",
    "use_duration",
    "view_frequency",
    GENERAL_ANXIETY,
    "prior_sleep_problem",
]

LABELS = {
    "inaccuracy": "Inaccuracy",
    "data_perception_discrepancy": "Data-perception discrepancy",
    "pursuit_perfect_data": "Pursuit of perfect data",
    "sleep_data_health_anxiety": "Sleep data–related health anxiety",
    "general_anxiety": "General anxiety",
    "subjective_sleep_quality": "Subjective sleep quality",
    "daytime_sleepiness": "Daytime sleepiness",
    "prior_sleep_problem": "Prior sleep problems",
    "age": "Age",
    "gender_female": "Female",
    "use_duration": "Device-use duration",
    "view_frequency": "Data-viewing frequency",
}

SCALE_ITEMS = {
    "inaccuracy": [f"inaccuracy_item_{i}" for i in range(1, 4)],
    "data_perception_discrepancy": [f"data_perception_discrepancy_item_{i}" for i in range(1, 4)],
    "pursuit_perfect_data": [f"pursuit_perfect_data_item_{i}" for i in range(1, 4)],
    # HA5 is retained as a raw item column for traceability, but excluded from
    # the revised six-item composite and all reliability calculations.
    "sleep_data_health_anxiety": [
        f"sleep_data_health_anxiety_item_{i}" for i in (1, 2, 3, 4, 6, 7)
    ],
    "general_anxiety": [f"general_anxiety_item_{i}" for i in range(1, 5)],
    "daytime_sleepiness": [f"daytime_sleepiness_item_{i}" for i in range(1, 9)],
}


def _first_number(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype("string").str.extract(r"(-?\d+(?:\.\d+)?)", expand=False),
        errors="coerce",
    ).astype(float)


def _normalized_text(series: pd.Series) -> pd.Series:
    return (
        series.astype("string")
        .str.strip()
        .str.replace("–", "-", regex=False)
        .str.replace("—", "-", regex=False)
    )


AGREEMENT = {
    "完全不同意": 1, "不同意": 2, "比较不同意": 3, "既不同意也不反对": 4,
    "比较同意": 5, "同意": 6, "完全同意": 7,
}
ITEM_OPTIONS = {
    **dict.fromkeys(COGNITIVE, AGREEMENT),
    MEDIATOR: {"完全不符合": 1, "比较不符合": 2, "一般": 3, "比较符合": 4, "完全符合": 5},
    GENERAL_ANXIETY: {"非常不符合": 1, "比较不符合": 2, "一般": 3, "比较符合": 4, "非常符合": 5},
    "daytime_sleepiness": {"从来不打瞌睡": 0, "有点可能打瞌睡": 1, "中等可能打瞌睡": 2, "很大可能打瞌睡": 3},
}


def item_score(series, scale):
    values = series.astype("string").str.strip()
    numeric = pd.to_numeric(values, errors="coerce").astype(float)
    return numeric.fillna(values.map(ITEM_OPTIONS[scale]))


def survey_source() -> Path:
    for source in (INPUT_FILE, PUBLIC_WORKBOOK_PATH, CSV_PATH):
        if source.is_file():
            return source
    raise FileNotFoundError("请将问卷放到 data/问卷答卷_公开版.xlsx 或 data/private/问卷终.xlsx。")


def load_survey() -> pd.DataFrame:
    source = survey_source()
    if source == CSV_PATH:
        return pd.read_csv(source, encoding="utf-8-sig")
    fields, rows = read_rows(source)
    return pd.DataFrame(rows, columns=fields)


@lru_cache(maxsize=1)
def prepare_analysis_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create the 180-person core dataset and exclude HA5 from its scale mean."""
    raw = load_survey()

    data = pd.DataFrame(index=raw.index)
    data["record_id"] = pd.to_numeric(raw["record_id"], errors="coerce")
    data["gender"] = raw["gender"].astype("string").str.strip()
    data["gender_code"] = data["gender"].map({"男": 1.0, "女": 2.0})
    data["gender_female"] = (data["gender_code"] == 2).astype(float)
    data["age"] = _first_number(raw["age"])
    data["branch"] = raw["device_status"].astype("string").str.strip()
    data["is_current_user"] = data["branch"].str.contains("目前仍在使用", na=False)
    data["attention_response"] = raw["attention_response"].astype("string").str.strip()
    data["attention_pass"] = data["attention_response"].eq("比较同意")

    duration = _normalized_text(raw["use_duration"])
    duration_map = {"不足1个月": 1.0, "1-3个月": 2.0, "4-6个月": 3.0, "7-12个月": 4.0, "1年以上": 5.0}
    data["use_duration"] = duration.map(duration_map)

    frequency = _normalized_text(raw["view_frequency"])
    frequency_map = {"每天多次": 1.0, "每天一次": 2.0, "每周3-6次": 3.0, "每周1-2次": 4.0, "少于每周1次": 5.0}
    data["view_frequency"] = frequency.map(frequency_map)

    prior = raw["prior_sleep_problem"].astype("string").str.strip()
    prior_map = {
        "从未或基本没有": 1.0,
        "偶尔存在": 2.0,
        "经常存在": 3.0,
        "曾被医生或其他专业人员诊断为睡眠障碍": 4.0,
        "不确定": 5.0,
    }
    data["prior_sleep_problem"] = prior.map(prior_map)

    for scale, scored_items in SCALE_ITEMS.items():
        items = list(scored_items)
        if scale == MEDIATOR:
            items.insert(4, f"{MEDIATOR}_item_5")
        for column in items:
            data[column] = item_score(raw[column], scale)
        if scale == "daytime_sleepiness":
            data[scale] = data[items].sum(axis=1, min_count=len(items))
        elif scale == "sleep_data_health_anxiety":
            data[scale] = data[scored_items].mean(axis=1, skipna=False)
        else:
            data[scale] = data[items].mean(axis=1, skipna=False)

    data["subjective_sleep_quality"] = _first_number(raw["subjective_sleep_quality"])
    data["sleep_quality_problem_reversed"] = 10 - data["subjective_sleep_quality"]

    eligible_attention = data["is_current_user"] & data["attention_pass"]
    valid_age = data["age"].between(15, 100)
    core = data[eligible_attention & valid_age].copy()
    core = core.reset_index(drop=True)

    required = [*COGNITIVE, MEDIATOR, GENERAL_ANXIETY, *OUTCOMES]
    if core[required].isna().any().any():
        missing = core[required].isna().sum()
        raise ValueError(f"Core variables contain missing values:\n{missing[missing > 0]}")
    if len(core) != 180:
        raise ValueError(f"Unexpected core sample size: {len(core)} (expected 180).")

    flow = pd.DataFrame(
        [
            {"Sample": "All responses", "n": len(raw)},
            {"Sample": "Current users", "n": int(data["is_current_user"].sum())},
            {"Sample": "Former users", "n": int(data["branch"].str.contains("已经停用", na=False).sum())},
            {"Sample": "Never-users", "n": int(data["branch"].str.contains("从未使用", na=False).sum())},
            {"Sample": "Passed attention check", "n": int(eligible_attention.sum())},
            {"Sample": "Failed attention check", "n": int((data["is_current_user"] & ~data["attention_pass"]).sum())},
            {"Sample": "Missing or invalid age", "n": int((eligible_attention & ~valid_age).sum())},
            {"Sample": "Core analytic sample", "n": len(core)},
        ]
    )
    return core, flow


def load_data() -> pd.DataFrame:
    return prepare_analysis_data()[0].copy()


def cronbach_alpha(frame: pd.DataFrame) -> float:
    x = frame.apply(pd.to_numeric, errors="coerce").dropna()
    k = x.shape[1]
    if len(x) < 2 or k < 2:
        return math.nan
    total_variance = x.sum(axis=1).var(ddof=1)
    if not np.isfinite(total_variance) or total_variance <= 0:
        return math.nan
    return float(k / (k - 1) * (1 - x.var(axis=0, ddof=1).sum() / total_variance))


def omega_total(frame: pd.DataFrame) -> float:
    x = frame.apply(pd.to_numeric, errors="coerce").dropna()
    if len(x) < 5 or x.shape[1] < 2:
        return math.nan
    z = (x - x.mean()) / x.std(ddof=1)
    correlation = z.corr().to_numpy(dtype=float)
    p = correlation.shape[0]
    eigenvalues, eigenvectors = np.linalg.eigh(correlation)
    loading0 = eigenvectors[:, -1] * math.sqrt(max(eigenvalues[-1] - 1.0, 0.2))
    if loading0.sum() < 0:
        loading0 *= -1
    start = np.r_[loading0, np.log(np.clip(1 - loading0**2, 0.15, 1.5))]

    def objective(parameters: np.ndarray) -> float:
        loadings = parameters[:p]
        uniqueness = np.exp(parameters[p:])
        sigma = np.outer(loadings, loadings) + np.diag(uniqueness)
        sign, logdet = np.linalg.slogdet(sigma)
        if sign <= 0:
            return 1e12
        try:
            trace = np.trace(correlation @ np.linalg.inv(sigma))
        except np.linalg.LinAlgError:
            return 1e12
        sign_s, logdet_s = np.linalg.slogdet(correlation + np.eye(p) * 1e-10)
        if sign_s <= 0:
            return 1e12
        return float(logdet + trace - logdet_s - p)

    result = minimize(
        objective,
        start,
        method="L-BFGS-B",
        bounds=[(-2.0, 2.0)] * p + [(math.log(1e-4), math.log(4.0))] * p,
        options={"maxiter": 3000},
    )
    loadings = result.x[:p]
    uniqueness = np.exp(result.x[p:])
    numerator = float(loadings.sum() ** 2)
    denominator = numerator + float(uniqueness.sum())
    return numerator / denominator if denominator > 0 else math.nan


def benjamini_hochberg(values: Sequence[float]) -> np.ndarray:
    p_values = np.asarray(values, dtype=float)
    order = np.argsort(p_values)
    ranked = p_values[order]
    adjusted_ranked = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted_ranked = np.minimum.accumulate(adjusted_ranked[::-1])[::-1]
    adjusted = np.empty_like(adjusted_ranked)
    adjusted[order] = np.clip(adjusted_ranked, 0, 1)
    return adjusted


def pearson_details(data: pd.DataFrame, variables: Sequence[str]) -> pd.DataFrame:
    rows = []
    for index, left in enumerate(variables):
        for right in variables[index + 1:]:
            pair = data[[left, right]].dropna()
            estimate, p_value = pearsonr(pair[left], pair[right])
            rows.append({
                "Variable 1": LABELS[left],
                "Variable 2": LABELS[right],
                "r": float(estimate),
                "p": float(p_value),
                "n": len(pair),
            })
    result = pd.DataFrame(rows)
    result["FDR-adjusted p"] = benjamini_hochberg(result["p"])
    return result


def fit_hc3(data: pd.DataFrame, outcome: str, predictors: Sequence[str]):
    needed = [outcome, *predictors]
    model_data = data[needed].apply(pd.to_numeric, errors="coerce").dropna()
    standardized = model_data.copy()
    for column in needed:
        sd = standardized[column].std(ddof=0)
        if not np.isfinite(sd) or sd == 0:
            raise ValueError(f"Variable has zero variance: {column}")
        standardized[column] = (standardized[column] - standardized[column].mean()) / sd
    design = sm.add_constant(standardized[list(predictors)], has_constant="add")
    model = sm.OLS(standardized[outcome], design).fit(cov_type="HC3", use_t=True)
    return model, model_data


def coefficient_frame(model, outcome: str, predictors: Sequence[str], model_name: str, n: int) -> pd.DataFrame:
    interval = model.conf_int()
    rows = []
    for predictor in predictors:
        rows.append({
            "Model": model_name,
            "Outcome": LABELS[outcome],
            "Predictor": LABELS[predictor],
            "Standardized beta": float(model.params[predictor]),
            "HC3 SE": float(model.bse[predictor]),
            "t": float(model.tvalues[predictor]),
            "p": float(model.pvalues[predictor]),
            "CI lower": float(interval.loc[predictor, 0]),
            "CI upper": float(interval.loc[predictor, 1]),
            "n": n,
        })
    return pd.DataFrame(rows)


def model_fit_row(model, model_name: str, outcome: str, n: int) -> dict[str, object]:
    return {
        "Model": model_name,
        "Outcome": LABELS[outcome],
        "n": n,
        "R squared": float(model.rsquared),
        "Adjusted R squared": float(model.rsquared_adj),
        "F": float(model.fvalue),
        "Model p": float(model.f_pvalue),
    }


def vif_frame(data: pd.DataFrame, predictors: Sequence[str]) -> pd.DataFrame:
    frame = data[list(predictors)].dropna()
    design = sm.add_constant(frame, has_constant="add")
    rows = []
    for index, predictor in enumerate(design.columns):
        if predictor == "const":
            continue
        rows.append({
            "Predictor": LABELS[predictor],
            "VIF": float(variance_inflation_factor(design.to_numpy(), index)),
        })
    return pd.DataFrame(rows)


def _standardized(frame: pd.DataFrame) -> pd.DataFrame:
    return (frame - frame.mean()) / frame.std(ddof=0)


def bootstrap_mediation(
    data: pd.DataFrame,
    predictor: str,
    outcome: str,
    controls: Sequence[str] = BASE_CONTROLS,
    iterations: int = 5000,
    seed: int = 20260829,
) -> dict[str, object]:
    needed = [predictor, MEDIATOR, outcome, *controls]
    frame = data[needed].apply(pd.to_numeric, errors="coerce").dropna()
    z = _standardized(frame)
    n = len(z)
    a_names = [predictor, *controls]
    b_names = [MEDIATOR, predictor, *controls]
    total_names = [predictor, *controls]

    a_design = np.column_stack([np.ones(n), z[a_names]])
    b_design = np.column_stack([np.ones(n), z[b_names]])
    total_design = np.column_stack([np.ones(n), z[total_names]])
    a_fit = np.linalg.lstsq(a_design, z[MEDIATOR], rcond=None)[0]
    b_fit = np.linalg.lstsq(b_design, z[outcome], rcond=None)[0]
    total_fit = np.linalg.lstsq(total_design, z[outcome], rcond=None)[0]

    a_model, _ = fit_hc3(frame, MEDIATOR, a_names)
    b_model, _ = fit_hc3(frame, outcome, b_names)
    total_model, _ = fit_hc3(frame, outcome, total_names)

    mediator_values = z[MEDIATOR].to_numpy()
    outcome_values = z[outcome].to_numpy()
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(iterations):
        indices = rng.integers(0, n, n)
        try:
            a_boot = np.linalg.lstsq(a_design[indices], mediator_values[indices], rcond=None)[0]
            b_boot = np.linalg.lstsq(b_design[indices], outcome_values[indices], rcond=None)[0]
            value = float(a_boot[1] * b_boot[1])
            if np.isfinite(value):
                values.append(value)
        except np.linalg.LinAlgError:
            continue
    lower, upper = np.quantile(values, [0.025, 0.975])
    values_array = np.asarray(values)
    left = (np.sum(values_array <= 0) + 1) / (len(values_array) + 1)
    right = (np.sum(values_array >= 0) + 1) / (len(values_array) + 1)
    return {
        "Predictor": LABELS[predictor],
        "Mediator": LABELS[MEDIATOR],
        "Outcome": LABELS[outcome],
        "n": n,
        "Bootstrap resamples": iterations,
        "Path a": float(a_fit[1]),
        "Path a HC3 SE": float(a_model.bse[predictor]),
        "Path a p": float(a_model.pvalues[predictor]),
        "Path b": float(b_fit[1]),
        "Path b HC3 SE": float(b_model.bse[MEDIATOR]),
        "Path b p": float(b_model.pvalues[MEDIATOR]),
        "Indirect effect ab": float(a_fit[1] * b_fit[1]),
        "Bootstrap CI lower": float(lower),
        "Bootstrap CI upper": float(upper),
        "Bootstrap p": min(1.0, 2 * min(left, right)),
        "Direct effect c-prime": float(b_fit[2]),
        "Direct effect HC3 SE": float(b_model.bse[predictor]),
        "Direct effect p": float(b_model.pvalues[predictor]),
        "Total effect c": float(total_fit[1]),
        "Total effect HC3 SE": float(total_model.bse[predictor]),
        "Total effect p": float(total_model.pvalues[predictor]),
        "Conclusion": "CI excludes zero" if lower > 0 or upper < 0 else "CI includes zero",
    }


def significance_stars(p_value: float) -> str:
    if p_value < .001:
        return "***"
    if p_value < .01:
        return "**"
    if p_value < .05:
        return "*"
    return ""


def english_plot_style() -> None:
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "font.size": 10,
        "axes.unicode_minus": False,
        "figure.dpi": 140,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })
