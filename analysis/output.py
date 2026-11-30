from numbers import Real
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def write_table(frame, filename, *, index=False, compact=False):
    path = ROOT / "result" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=index, encoding="utf-8-sig")
    summary = f"{path.relative_to(ROOT).as_posix()} ({len(frame)} rows)"
    if not frame.empty:
        row = frame.iloc[1 if index and len(frame) > 1 else 0].dropna()
        row = row.loc[~row.isin(["", "—"])]
        preferred = row.index.intersection(["Standardized beta", "Indirect effect ab", "r", "p", "VIF",
                                            "Cronbach alpha", "McDonald omega", "Mean", "n", "percent"])
        preview = row[preferred][:4] if len(preferred) else row.iloc[:3]
        values = [f"{key}={value:.4g}" if isinstance(value, Real) else f"{key}={value}"
                  for key, value in preview.items()]
        summary += " | " + ", ".join(values)
    print(summary, flush=True)
    if not compact and not frame.empty:
        print(frame.head(10).to_string(index=index, na_rep="—", float_format=lambda value: f"{value:.4g}"))
        if len(frame) > 10:
            print(f"显示前 10 行，完整结果见 {path.name}")


def figure_path(filename):
    path = ROOT / "result" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
