if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run_all import run_group

    run_group("paper")
    raise SystemExit


import pandas as pd

from analysis import (
    competitive_mediation,
    core,
    descriptive,
    ess,
    pearson,
    sensitivity,
    single_mediation,
    sleep_models,
)


def descriptive_table():
    data = core.load_data()
    scores, reliability, characteristics = descriptive.calculate()
    participant = characteristics.loc[characteristics["Variable"].isin(["Gender", "Age"])].copy()
    participant["Variable"] = participant["Variable"].replace({"Gender": "Sex"})
    participant["Category"] = participant["Category"].replace({"Female": "Women", "Male": "Men"})
    age = data["age"]
    participant.loc[participant["Variable"].eq("Age"), "n"] = age.count()
    extra = [
        {"Variable": "Age", "Category": "Median", "n": age.count(), "Value": age.median()},
        {"Variable": "Age", "Category": "Range", "n": age.count(), "Value": f"{age.min():g}–{age.max():g}"},
    ]
    categories = [
        ("use_duration", "Sleep-tracking duration",
         ["Less than 1 month", "1–3 months", "4–6 months", "7–12 months", "1 year or longer"]),
        ("view_frequency", "Checking frequency",
         ["More than once/day", "Once/day", "3–6 times/week", "1–2 times/week", "Less than once/week"]),
    ]
    for field, label, options in categories:
        counts = data[field].value_counts()
        for code, option in enumerate(options, start=1):
            n = int(counts.get(code, 0))
            extra.append({"Variable": label, "Category": option, "n": n, "Percent": 100 * n / len(data)})
    participant = pd.concat([participant, pd.DataFrame(extra)], ignore_index=True)
    participant["Panel"] = "A. Participant characteristics"
    scales = scores.merge(reliability, on=["Variable", "n"], how="left")
    scales["Panel"] = "B. Descriptive statistics and reliability"
    daytime = ess.ess_descriptives(data).assign(Panel="C. ESS distribution")
    result = pd.concat([participant, scales, daytime], ignore_index=True)
    return result[["Panel", *result.columns.drop("Panel")]]


def pearson_table():
    details, matrix, _ = pearson.calculate()
    labels = matrix.index.tolist()
    adjusted = {(row["Variable 1"], row["Variable 2"]): row["FDR-adjusted p"]
                for _, row in details.iterrows()}
    rows = []
    for i, left in enumerate(labels):
        cells = []
        for j, right in enumerate(labels):
            if i > j:
                cells.append(f"{matrix.loc[left, right]:.3f}{core.significance_stars(adjusted[(right, left)])}")
            else:
                cells.append("—" if i == j else "")
        rows.append(cells)
    result = pd.DataFrame(rows, index=[f"{i}. {label}" for i, label in enumerate(labels, 1)],
                          columns=range(1, len(labels) + 1))
    result.index.name = "Variable"
    return result


def sleep_table():
    coefficients, fit, _ = sleep_models.calculate()
    full = coefficients.loc[coefficients["Model"].str.startswith("Fully adjusted:")]
    rows = []
    for outcome, predictors in [
        ("subjective_sleep_quality", [core.MEDIATOR, core.GENERAL_ANXIETY]),
        ("daytime_sleepiness", [core.MEDIATOR, "data_perception_discrepancy", core.GENERAL_ANXIETY]),
    ]:
        selected = full.loc[full["Outcome"].eq(core.LABELS[outcome])].set_index("Predictor")
        rows.append(selected.loc[[core.LABELS[p] for p in predictors]].reset_index())
    result = pd.concat(rows, ignore_index=True).merge(
        fit[["Model", "R squared"]], on="Model", how="left", validate="many_to_one"
    )
    return result[["Outcome", "Predictor", "Standardized beta", "CI lower", "CI upper", "p", "R squared", "n"]]


def indirect_table(competitive):
    frame = competitive_mediation.calculate()[0] if competitive else single_mediation.calculate()
    cols = ["Predictor", "Outcome", "Indirect effect ab", "Bootstrap CI lower",
            "Bootstrap CI upper", "Bootstrap p", "n"]
    result = frame[cols].copy()
    supported = (result["Bootstrap CI lower"] > 0) | (result["Bootstrap CI upper"] < 0)
    result["Result"] = supported.map({True: "Supported", False: "Not supported"})
    return result


def sleep_sensitivity_table():
    coefficients = sensitivity.hierarchical()[4]
    excluded = sensitivity.influential_point_sensitivity(sensitivity.hierarchical()[0])
    excluded = excluded.loc[excluded["Analysis"].eq("Exclude Cook's D > 4/n")].rename(columns={"Analysis": "Model"})
    columns = ["Model", "n", "Predictor", "Standardized beta", "CI lower", "CI upper", "p"]
    combined = pd.concat([coefficients[columns], excluded[columns]], ignore_index=True)
    wide = combined.pivot(index=["Model", "n"], columns="Predictor",
                          values=["Standardized beta", "CI lower", "CI upper", "p"])
    wide = wide.reindex(combined[["Model", "n"]].drop_duplicates().itertuples(index=False, name=None))
    wide.columns = [f"{label} {stat}" for stat, label in wide.columns]
    return wide.reset_index()
