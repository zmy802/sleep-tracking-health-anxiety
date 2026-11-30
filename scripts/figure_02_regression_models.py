if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


from analysis.core_figures import regression_figure
from analysis.output import figure_path


def main():
    path = figure_path("figure_02_regression_models.png")
    regression_figure(path)
    print(f"result/{path.name}")


if __name__ == "__main__":
    main()
