if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run_all import run_group

    run_group("core_figures")
    raise SystemExit


import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np

from analysis import core, ess, paper


BLUE = "#3A6EA5"
GREEN = "#438678"
GRAY = "#6A737B"
ORANGE = "#BD6B35"


def sample_figure(path):
    core.english_plot_style()
    _, flow = core.prepare_analysis_data()
    counts = flow.set_index("Sample")["n"]
    fig, ax = plt.subplots(figsize=(9.5, 4.05))
    current, other, never = .17, .50, .83
    locations = {
        "All responses": (other, .89, "#2B3239"),
        "Current users": (current, .64, BLUE),
        "Former users": (other, .64, GRAY),
        "Never-users": (never, .64, GRAY),
        "Passed attention check": (current, .39, GREEN),
        "Failed attention check": (other, .39, GRAY),
        "Core analytic sample": (current, .14, GREEN),
        "Missing or invalid age": (other, .14, GRAY),
    }
    width, height = .264, .13
    edges = [
        ("All responses", "Current users"), ("All responses", "Former users"),
        ("All responses", "Never-users"), ("Current users", "Passed attention check"),
        ("Current users", "Failed attention check"), ("Passed attention check", "Core analytic sample"),
        ("Passed attention check", "Missing or invalid age"),
    ]
    for start, end in edges:
        x1, y1, _ = locations[start]
        x2, y2, color = locations[end]
        ax.add_patch(FancyArrowPatch((x1, y1 - height / 2), (x2, y2 + height / 2),
                                    arrowstyle="-|>", mutation_scale=11, linewidth=1.15, color=color,
                                    shrinkA=1, shrinkB=1))
    for label, (x, y, color) in locations.items():
        ax.add_patch(Rectangle((x - width / 2, y - height / 2), width, height,
                               linewidth=1.3, edgecolor=color, facecolor="white"))
        ax.text(x, y, f"{label}\nn = {counts[label]}", va="center", ha="center", color=color)
    ax.set(xlim=(0, 1), ylim=(.055, .965))
    ax.axis("off")
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def regression_figure(path):
    core.english_plot_style()
    health, _, _ = ess.regression()
    sleep = paper.sleep_table()
    sleep = sleep.loc[sleep["Predictor"].eq(core.LABELS[core.MEDIATOR])]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.65), layout="constrained")
    predictors = [core.LABELS[key] for key in core.COGNITIVE]
    y = np.arange(len(predictors))[::-1]
    for model, shift, color, marker in [
        ("Separate", .13, BLUE, "s"),
        ("Competitive", -.13, ORANGE, "o"),
    ]:
        rows = health.loc[health["Model group"].eq(model)].set_index("Predictor").loc[predictors]
        draw_estimates(axes[0], rows, y + shift, "95% CI lower", "95% CI upper", color, marker, model)
    axes[0].set(yticks=y, yticklabels=predictors, ylim=(-.5, 2.5))
    axes[0].legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1), ncols=2)
    sleep_y = np.array([2, 0])
    draw_estimates(axes[1], sleep, sleep_y, "CI lower", "CI upper", BLUE, "o")
    axes[1].set(yticks=sleep_y, yticklabels=sleep["Outcome"], ylim=(-.5, 2.5))
    for axis in axes:
        axis.axvline(0, color=GRAY, lw=1, zorder=1)
        axis.set(xlim=(-.36, .55), xlabel="Standardized beta (95% CI)")
        axis.grid(axis="x", alpha=.24)
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def draw_estimates(axis, rows, y, lower, upper, color, marker, label=None):
    beta = rows["Standardized beta"].to_numpy()
    axis.errorbar(beta, y, xerr=[beta - rows[lower], rows[upper] - beta], fmt=marker,
                  capsize=3, color=color, lw=1.4, markersize=4.5, label=label, zorder=2)
