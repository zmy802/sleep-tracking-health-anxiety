"""Sample description, central tendency, dispersion, and scale reliability."""

if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run_all import run_group

    run_group("descriptive")
    raise SystemExit


from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

from analysis import core as ac


@lru_cache(maxsize=1)
def calculate():
    data = ac.load_data()
    variables = [*ac.COGNITIVE, ac.MEDIATOR, ac.GENERAL_ANXIETY, *ac.OUTCOMES]
    rows = []
    for variable in variables:
        values = pd.to_numeric(data[variable], errors="coerce").dropna()
        rows.append({
            "Variable": ac.LABELS[variable],
            "n": len(values),
            "Mean": values.mean(),
            "SD": values.std(ddof=1),
            "Median": values.median(),
            "Minimum": values.min(),
            "Maximum": values.max(),
            "Skewness": skew(values, bias=False),
            "Kurtosis": kurtosis(values, fisher=True, bias=False),
        })
    descriptive_table = pd.DataFrame(rows)
    reliability_rows = []
    for variable, items in ac.SCALE_ITEMS.items():
        frame = data[items]
        reliability_rows.append({
            "Variable": ac.LABELS[variable],
            "Items": len(items),
            "n": len(frame.dropna()),
            "Cronbach alpha": ac.cronbach_alpha(frame),
            "McDonald omega": ac.omega_total(frame),
        })
    reliability_table = pd.DataFrame(reliability_rows)
    demographic_rows = []
    category_maps = {
        "gender": {
            "女": "Female",
            "男": "Male",
        },
        "prior_sleep_problem": {
            1.0: "None or almost none",
            2.0: "Occasional",
            3.0: "Frequent",
            4.0: "Professionally diagnosed",
            5.0: "Uncertain",
        },
    }
    for variable, label in [
        ("gender", "Gender"),
        ("prior_sleep_problem", "Prior sleep problems"),
    ]:
        counts = (
            data[variable]
            .map(category_maps[variable])
            .value_counts(dropna=False)
        )

        for category, count in counts.items():
            demographic_rows.append({
                "Variable": label,
                "Category": category,
                "n": int(count),
                "Percent": 100 * count / len(data),
            })
    demographic_rows.extend([
        {
            "Variable": "Age",
            "Category": "Mean (SD)",
            "n": np.nan,
            "Percent": np.nan,
            "Value": (
                f"{data['age'].mean():.2f} "
                f"({data['age'].std(ddof=1):.2f})"
            ),
        },
        {
            "Variable": "Analytic sample",
            "Category": "Core users",
            "n": len(data),
            "Percent": 100.0,
            "Value": str(len(data)),
        },
    ])
    demographic_table = pd.DataFrame(demographic_rows)
    return descriptive_table, reliability_table, demographic_table
