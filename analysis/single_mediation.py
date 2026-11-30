"""Six separate single-predictor bootstrap mediation models."""

if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run_all import run_group

    run_group("single_mediation")
    raise SystemExit


from functools import lru_cache

import pandas as pd

from analysis import core as ac


@lru_cache(maxsize=1)
def calculate(bootstrap=5000, seed=20260829):
    data = ac.load_data()
    rows = []
    path_index = 0
    for predictor in ac.COGNITIVE:
        for outcome in ac.OUTCOMES:
            row = ac.bootstrap_mediation(
                data,
                predictor,
                outcome,
                controls=ac.BASE_CONTROLS,
                iterations=bootstrap,
                seed=seed + path_index,
            )

            row["Covariates"] = (
                "General anxiety; Prior sleep problems"
            )

            rows.append(row)
            path_index += 1
    result = pd.DataFrame(rows)
    ordered = [
        "Covariates"
    ] + [
        column
        for column in result.columns
        if column != "Covariates"
    ]
    return result[ordered]
