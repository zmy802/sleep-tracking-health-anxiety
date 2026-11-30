"""Models predicting subjective sleep quality and daytime sleepiness."""

if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run_all import run_group

    run_group("sleep_models")
    raise SystemExit


from functools import lru_cache

import pandas as pd

from analysis import core as ac


@lru_cache(maxsize=1)
def calculate():
    data = ac.load_data()
    coefficient_tables = []
    fit_rows = []
    specifications = [
        ("Primary", [*ac.COGNITIVE, ac.MEDIATOR, *ac.BASE_CONTROLS]),
        ("Fully adjusted", [*ac.COGNITIVE, ac.MEDIATOR, *ac.FULL_CONTROLS]),
    ]
    for specification, predictors in specifications:
        for outcome in ac.OUTCOMES:
            model_name = f"{specification}: {ac.LABELS[outcome]}"

            model, model_data = ac.fit_hc3(
                data,
                outcome,
                predictors
            )

            coefficient_tables.append(
                ac.coefficient_frame(
                    model,
                    outcome,
                    predictors,
                    model_name,
                    len(model_data)
                )
            )

            fit_rows.append(
                ac.model_fit_row(
                    model,
                    model_name,
                    outcome,
                    len(model_data)
                )
            )
    coefficients = pd.concat(
        coefficient_tables,
        ignore_index=True
    )
    core = coefficients[
        coefficients["Predictor"].isin([
            ac.LABELS[x]
            for x in [
                *ac.COGNITIVE,
                ac.MEDIATOR,
                ac.GENERAL_ANXIETY
            ]
        ])
    ]
    return coefficients, pd.DataFrame(fit_rows), core
