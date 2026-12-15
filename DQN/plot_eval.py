"""Plot training progress from an EvalCallback log (evaluations.npz).

Usage:
    python plot_eval.py                                  # plots eval_dqn2
    python plot_eval.py eval_dqn/evaluations.npz         # plots another log
    python plot_eval.py --out figure.png --no-show
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import EngFormatter, StrMethodFormatter

DEFAULT_LOG = Path(__file__).parent / "eval_dqn2" / "evaluations.npz"

BLUE = "#257de0"
INK = "#191919"
MUTED = "#666666"
GRID = "#e7e7e7"
SURFACE = "#ffffff"


def draw_panel(ax, steps, games, title):
    """One dot per evaluation game, with a line through the mean."""
    ax.scatter(
        np.repeat(steps, games.shape[1]), games.ravel(),
        s=14, color=BLUE, alpha=0.25, linewidths=0, label="Single game",
    )
    ax.plot(
        steps, games.mean(axis=1),
        color=BLUE, linewidth=2, label=f"Mean of {games.shape[1]} games",
    )
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))


def plot(log_path):
    with np.load(log_path) as data:
        steps = data["timesteps"]
        rewards = data["results"]
        lengths = data["ep_lengths"]

    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(10, 7), sharex=True, height_ratios=[3, 2],
        layout="constrained", facecolor=SURFACE,
    )
    draw_panel(top, steps, rewards, "Reward per game")
    draw_panel(bottom, steps, lengths, "Moves per game")

    # Mark the evaluation with the highest mean reward: the one EvalCallback
    # saved as best_model.zip.
    means = rewards.mean(axis=1)
    best = means.argmax()
    top.scatter(
        steps[best], means[best], s=80, color=BLUE,
        edgecolors=SURFACE, linewidths=2, zorder=3,
    )
    top.set_title(
        f"Best mean: {means[best]:,.0f} at {steps[best]:,} steps",
        loc="right", fontsize=10, color=MUTED,
    )
    top.axvline(steps[best], color=MUTED, linewidth=0.8, linestyle=":", zorder=0)

    bottom.set_ylim(bottom=0)
    bottom.set_xlabel("Training timesteps", color=MUTED)
    bottom.xaxis.set_major_formatter(EngFormatter(sep=""))
    fig.legend(
        *top.get_legend_handles_labels(), loc="upper right", ncols=2,
        frameon=False, fontsize=9, labelcolor=MUTED,
    )
    fig.suptitle(
        f"Evaluation during training ({Path(log_path).parent.name})",
        x=0.01, ha="left", fontsize=14, color=INK,
    )

    print(f"{len(steps)} evaluations, up to {steps[-1]:,} steps")
    print(f"Best mean reward: {means[best]:,.1f} at {steps[best]:,} steps")
    print(f"Last mean reward: {means[-1]:,.1f} at {steps[-1]:,} steps")
    return fig


def main():
    parser = argparse.ArgumentParser(description="Plot an EvalCallback log.")
    parser.add_argument("log", nargs="?", type=Path, default=DEFAULT_LOG)
    parser.add_argument(
        "--out", type=Path, help="output image (default: progress.png next to the log)"
    )
    parser.add_argument("--no-show", action="store_true", help="only save the image")
    args = parser.parse_args()

    out = args.out or args.log.with_name("progress.png")
    fig = plot(args.log)
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
