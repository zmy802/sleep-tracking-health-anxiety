from importlib import import_module

from preprocess import main as preprocess


JOBS = (
    "table_01_descriptive_and_reliability",
    "table_02_sex_differences",
    "table_03_pearson_correlations",
    "table_04_health_anxiety_regression",
    "table_05_sleep_outcome_regression",
    "table_06_single_predictor_indirect_effects",
    "table_07_competitive_indirect_effects",
    "table_s2_fully_adjusted_vif",
    "table_s3_sleep_quality_sensitivity",
    "figure_01_sample_selection",
    "figure_02_regression_models",
)


GROUPS = {
    "competitive_mediation": ("table_07_",),
    "core_figures": ("figure_",),
    "descriptive": ("table_01_",),
    "ess": ("table_01_", "table_04_"),
    "paper": ("table_",),
    "pearson": ("table_03_",),
    "sensitivity": ("table_s3_",),
    "sex_differences": ("table_02_",),
    "single_mediation": ("table_06_",),
    "sleep_models": ("table_05_",),
    "vif": ("table_s2_",),
}


def run_jobs(prefixes=(), *, compact=False):
    for name in JOBS:
        if prefixes and not name.startswith(prefixes):
            continue
        run = import_module(f"scripts.{name}").main
        if name.startswith("table_"):
            run(compact=compact)
        else:
            run()


def run_group(group):
    if group == "core":
        preprocess()
        return
    run_jobs(GROUPS[group])


def main():
    preprocess()
    run_jobs(compact=True)


if __name__ == "__main__":
    main()
