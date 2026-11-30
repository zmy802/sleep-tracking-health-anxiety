"""Pearson zero-order correlations with FDR-adjusted p values."""

if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run_all import run_group

    run_group("pearson")
    raise SystemExit


from functools import lru_cache

import numpy as np
import pandas as pd

from analysis import core as ac


@lru_cache(maxsize=1)
def calculate():
    data = ac.load_data()
    variables = [*ac.COGNITIVE, ac.MEDIATOR, ac.GENERAL_ANXIETY, *ac.OUTCOMES]
    details = ac.pearson_details(data, variables)
    labels = [ac.LABELS[v] for v in variables]
    matrix = pd.DataFrame(
        np.eye(len(variables)),
        index=labels,
        columns=labels
    )
    for _, row in details.iterrows():
        left = row["Variable 1"]
        right = row["Variable 2"]
        matrix.loc[left, right] = row["r"]
        matrix.loc[right, left] = row["r"]
    p_matrix = pd.DataFrame(
        np.zeros((len(variables), len(variables))),
        index=labels,
        columns=labels
    )
    for _, row in details.iterrows():
        left = row["Variable 1"]
        right = row["Variable 2"]
        p_matrix.loc[left, right] = row["p"]
        p_matrix.loc[right, left] = row["p"]
    return details, matrix, p_matrix
