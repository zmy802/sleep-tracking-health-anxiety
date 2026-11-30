"""Female–male comparisons using Welch independent-samples t tests."""

if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run_all import run_group

    run_group("sex_differences")
    raise SystemExit


from functools import lru_cache

import math
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

from analysis import core as ac


def hedges_g(female: pd.Series, male: pd.Series) -> float:
    n1, n2 = len(female), len(male)
    pooled = math.sqrt(
        (
            (n1 - 1) * female.var(ddof=1)
            + (n2 - 1) * male.var(ddof=1)
        )
        / (n1 + n2 - 2)
    )
    d = (female.mean() - male.mean()) / pooled
    correction = 1 - 3 / (4 * (n1 + n2) - 9)
    return float(d * correction)


@lru_cache(maxsize=1)
def calculate():
    data = ac.load_data()
    variables = [
        *ac.COGNITIVE,
        ac.MEDIATOR,
        ac.GENERAL_ANXIETY,
        *ac.OUTCOMES
    ]
    rows = []
    for variable in variables:
        female = data.loc[
            data["gender"] == "女",
            variable
        ].dropna()

        male = data.loc[
            data["gender"] == "男",
            variable
        ].dropna()

        test = ttest_ind(
            female,
            male,
            equal_var=False
        )

        rows.append({
            "Variable": ac.LABELS[variable],
            "Female n": len(female),
            "Female mean": female.mean(),
            "Female SD": female.std(ddof=1),
            "Male n": len(male),
            "Male mean": male.mean(),
            "Male SD": male.std(ddof=1),
            "Welch t": float(test.statistic),
            "df": float(test.df),
            "p": float(test.pvalue),
            "Hedges g (female minus male)": hedges_g(
                female,
                male
            ),
        })
    result = pd.DataFrame(rows)
    result["FDR-adjusted p"] = ac.benjamini_hochberg(result["p"])
    return result
