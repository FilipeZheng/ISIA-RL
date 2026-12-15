"""Compare trained Tetris models: every model plays the same seeded games.

Usage:
    python compare_models.py                                  # pick models in a dialog
    python compare_models.py model_dqn2.zip best_dqn2/best_model.zip
    python compare_models.py a.zip b.zip --names "Final" "Best" --games 30
    python compare_models.py a.zip b.zip --random-pieces --max-pieces 1000

Metrics, per game:
    score        classic Tetris score: lines cleared at once, squared, times the
                 board width (10 / 40 / 90 / 160 for 1-4 lines). The same score
                 the game uses, but without the training reward shaping, so it is
                 comparable between models trained with different rewards.
    lines        lines cleared
    pieces       pieces placed before game over (or the --max-pieces limit)
    lines/piece  lines cleared per piece placed: how efficient the play is
    clears       how many single, double, triple and four-line clears
    holes        mean number of covered empty cells after each placement
    height       mean stack height after each placement
    reward       sum of the training reward (only comparable between models
                 trained with the same reward settings)

Output, in the --out folder (default: comparison/ next to this script):
    comparison.png   all the graphs on one page
    games.csv        one row per model and game
    summary.csv      mean and standard deviation per model
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter, StrMethodFormatter

from run_model import ALGOS, detect_algo, make_matching_env

# Reference categorical palette, in its fixed order (never cycled).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600",
          "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
# Ordinal blue ramp for 1 -> 4 lines cleared at once (light -> dark).
CLEAR_RAMP = ["#84b9f3", "#519ced", "#2370cd", "#0f4a96"]
CLEAR_NAMES = ["Single", "Double", "Triple", "Four lines"]
INK = "#191919"
MUTED = "#666666"
GRID = "#e7e7e7"
SURFACE = "#ffffff"

METRICS = ["score", "lines", "pieces", "lines_per_piece", "holes", "height", "reward"]


def pick_files():
    """Open a file dialog to choose several model .zip files."""
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    paths = filedialog.askopenfilenames(
        title="Select the models to compare",
        filetypes=[("Stable-Baselines3 model", "*.zip"), ("All files", "*.*")],
    )
    root.destroy()
    return list(paths)


def remove_time_limit(env):
    """Drop the environment's own TimeLimit, so every model gets the same cap."""
    while isinstance(env, gym.wrappers.TimeLimit):
        env = env.env
    return env


def play_game(model, env, seed, max_pieces):
    """Play one greedy game and return its metrics and alive-after-n-pieces."""
    game = env.unwrapped
    observation, info = env.reset(seed=seed)
    score = lines = pieces = 0
    reward = 0.0
    clears = [0, 0, 0, 0]
    holes, heights = [], []
    done = False
    while not done and pieces < max_pieces:
        action, _ = model.predict(observation, deterministic=True)
        observation, r, done, _, info = env.step(action)
        cleared = int(info.get("lines_cleared", 0))
        pieces += 1
        reward += float(r)
        lines += cleared
        score += game.score(cleared)
        if 1 <= cleared <= 4:
            clears[cleared - 1] += 1
        if not game.game_over:
            holes.append(game.count_covered_empty_tiles())
            heights.append(game.get_stack_height())
    return {
        "seed": seed,
        "score": score,
        "lines": lines,
        "pieces": pieces,
        "lines_per_piece": lines / pieces if pieces else 0.0,
        "holes": float(np.mean(holes)) if holes else 0.0,
        "height": float(np.mean(heights)) if heights else 0.0,
        "reward": reward,
        "reached_limit": not done,
        **{f"clears_{n}": clears[n - 1] for n in range(1, 5)},
    }


def evaluate(path, name, args):
    algo = args.algo or detect_algo(path)
    model = ALGOS[algo].load(path, device="cpu")
    env = remove_time_limit(
        make_matching_env(model, random_pieces=args.random_pieces)
    )
    games = []
    start = time.time()
    for i in range(args.games):
        result = play_game(model, env, args.seed + i, args.max_pieces)
        games.append(result)
        print(f"  {name} game {i + 1}/{args.games}: score={result['score']} "
              f"lines={result['lines']} pieces={result['pieces']}")
    env.close()
    print(f"  {name}: {args.games} games in {time.time() - start:.0f}s")
    return games


# ----------------------------------------------------------------------------
# Graphs
# ----------------------------------------------------------------------------
def style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_facecolor(SURFACE)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)


def strip_panel(ax, results, names, key, title, fmt="{x:,.0f}"):
    """One row per model: a dot per game, a bar for the mean, a line for +-1 SD."""
    rng = np.random.default_rng(0)
    for row, name in enumerate(names):
        values = np.array([g[key] for g in results[name]], dtype=float)
        color = SERIES[row]
        jitter = rng.uniform(-0.18, 0.18, len(values))
        ax.scatter(values, row + jitter, s=16, color=color, alpha=0.35,
                   linewidths=0, zorder=2)
        mean, sd = values.mean(), values.std()
        ax.plot([mean - sd, mean + sd], [row, row], color=INK, linewidth=2,
                solid_capstyle="round", zorder=3)
        ax.scatter([mean], [row], s=70, color=color, edgecolors=SURFACE,
                   linewidths=2, zorder=4)
        ax.annotate(fmt.format(x=mean), (mean, row), xytext=(0, 10),
                    textcoords="offset points", ha="center", fontsize=8,
                    color=INK, zorder=5)
    ax.set_yticks(range(len(names)), names, color=INK)
    ax.set_ylim(len(names) - 0.5, -0.5)  # first model on top
    ax.set_xlim(left=0)
    ax.xaxis.set_major_formatter(StrMethodFormatter(fmt))
    style(ax, title)


def clears_panel(ax, results, names):
    """Share of each clear type among all clears, one stacked bar per model."""
    for row, name in enumerate(names):
        counts = np.array([sum(g[f"clears_{n}"] for g in results[name])
                           for n in range(1, 5)], dtype=float)
        total = counts.sum()
        shares = counts / total if total else counts
        left = 0.0
        for n, share in enumerate(shares):
            if share > 0:
                # Surface edge = 2px gap between segments.
                ax.barh(row, share, left=left, height=0.55, color=CLEAR_RAMP[n],
                        edgecolor=SURFACE, linewidth=2,
                        label=CLEAR_NAMES[n] if row == 0 else None)
                if share >= 0.08:
                    ax.text(left + share / 2, row, f"{share:.0%}", ha="center",
                            va="center", fontsize=8,
                            color=INK if n < 2 else SURFACE)
            left += share
        if total == 0:
            ax.text(0.01, row, "no lines cleared", va="center", fontsize=8,
                    color=MUTED)
    ax.set_yticks(range(len(names)), names, color=INK)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    # Legend for every clear type, even ones no model achieved.
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in CLEAR_RAMP]
    ax.legend(handles, CLEAR_NAMES, loc="upper center", bbox_to_anchor=(0.5, -0.1),
              ncols=4, frameon=False, fontsize=8, labelcolor=MUTED)
    style(ax, "Clear types (share of all clears)")


def survival_panel(ax, results, names, max_pieces):
    """Share of games still running after n pieces."""
    steps = np.arange(0, max_pieces + 1)
    for row, name in enumerate(names):
        pieces = np.array([g["pieces"] for g in results[name]])
        alive = (pieces[None, :] >= steps[:, None]).mean(axis=1)
        ax.plot(steps, alive, color=SERIES[row], linewidth=2, label=name)
    ax.set_ylim(0, 1.03)
    ax.set_xlim(0, max_pieces)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_xlabel("Pieces placed", color=MUTED)
    style(ax, "Games still running")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    # Bottom left stays empty: every curve starts at 100%.
    ax.legend(loc="lower left", frameon=False, fontsize=8, labelcolor=INK)


def plot(results, names, args):
    fig, axes = plt.subplots(
        4, 2, figsize=(13, 3 + 2.6 * max(2, len(names))),
        layout="constrained", facecolor=SURFACE,
    )
    (score, lines), (pieces, lpp), (holes, height), (clears, survival) = axes
    strip_panel(score, results, names, "score", "Score per game")
    strip_panel(lines, results, names, "lines", "Lines cleared per game")
    strip_panel(pieces, results, names, "pieces", "Pieces placed per game")
    strip_panel(lpp, results, names, "lines_per_piece", "Lines per piece",
                fmt="{x:.2f}")
    strip_panel(holes, results, names, "holes",
                "Holes (mean per game, lower is better)", fmt="{x:.1f}")
    strip_panel(height, results, names, "height",
                "Stack height (mean per game, lower is better)", fmt="{x:.1f}")
    clears_panel(clears, results, names)
    survival_panel(survival, results, names, args.max_pieces)
    pieces_mode = "random pieces" if args.random_pieces else "7-piece bag"
    fig.suptitle(
        f"Model comparison: {args.games} games each, seeds {args.seed}-"
        f"{args.seed + args.games - 1}, {pieces_mode}, at most "
        f"{args.max_pieces:,} pieces per game",
        x=0.01, ha="left", fontsize=14, color=INK,
    )
    # supxlabel gets its own space in the layout, so it never hits the title.
    fig.supxlabel("Dot = one game, large dot = mean, line = mean +- 1 SD",
                  x=0.99, ha="right", fontsize=9, color=MUTED)
    return fig


# ----------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------
def write_csvs(results, names, out):
    columns = ["model", "seed", *METRICS, "reached_limit",
               *[f"clears_{n}" for n in range(1, 5)]]
    with open(out / "games.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for name in names:
            for g in results[name]:
                writer.writerow({"model": name, **g})

    rows = []
    for name in names:
        games = results[name]
        row = {"model": name, "games": len(games)}
        for key in METRICS:
            values = np.array([g[key] for g in games], dtype=float)
            row[f"{key}_mean"] = round(values.mean(), 3)
            row[f"{key}_sd"] = round(values.std(), 3)
        row["max_score"] = max(g["score"] for g in games)
        row["reached_limit_pct"] = round(
            100 * np.mean([g["reached_limit"] for g in games]), 1)
        rows.append(row)
    with open(out / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def print_table(rows):
    header = (f"{'model':<28} {'score':>17} {'max':>7} {'lines':>15} "
              f"{'pieces':>17} {'l/piece':>8} {'holes':>6} {'height':>6} "
              f"{'at limit':>8}")
    print("\n" + header)
    print("-" * len(header))
    for r in sorted(rows, key=lambda r: -r["score_mean"]):
        print(f"{r['model'][:28]:<28} "
              f"{r['score_mean']:>8,.0f} +-{r['score_sd']:<6,.0f} "
              f"{r['max_score']:>7,} "
              f"{r['lines_mean']:>6.1f} +-{r['lines_sd']:<6.1f} "
              f"{r['pieces_mean']:>7.0f} +-{r['pieces_sd']:<7.0f} "
              f"{r['lines_per_piece_mean']:>8.3f} "
              f"{r['holes_mean']:>6.1f} {r['height_mean']:>6.1f} "
              f"{r['reached_limit_pct']:>7.0f}%")


def default_names(paths):
    """Short labels: the file name, plus the folder when names repeat."""
    names = [Path(p).stem for p in paths]
    if len(set(names)) < len(names):
        names = [f"{Path(p).parent.name}/{Path(p).stem}" for p in paths]
    if len(set(names)) < len(names):
        names = [f"{n} ({i + 1})" for i, n in enumerate(names)]
    return names


def main():
    p = argparse.ArgumentParser(description="Compare trained Tetris models.")
    p.add_argument("models", nargs="*", help="model .zip files (2 to 8)")
    p.add_argument("--names", nargs="+", help="a label for each model")
    p.add_argument("--algo", choices=ALGOS, help="default: read from each file")
    p.add_argument("--games", type=int, default=20, help="games per model")
    p.add_argument("--seed", type=int, default=1,
                   help="seed of the first game (each next game adds 1); 1 or higher")
    p.add_argument("--max-pieces", type=int, default=2000,
                   help="stop a game after this many pieces (same for every model)")
    p.add_argument("--random-pieces", action="store_true",
                   help="draw pieces at random instead of from a 7-piece bag")
    p.add_argument("--out", type=Path,
                   default=Path(__file__).resolve().parent / "comparison",
                   help="folder for the graphs and CSV files")
    p.add_argument("--no-show", action="store_true", help="only save the files")
    args = p.parse_args()

    paths = args.models or pick_files()
    if not paths:
        p.error("no models selected")
    if len(paths) > len(SERIES):
        p.error(f"compare at most {len(SERIES)} models at a time")
    if args.seed < 1:
        p.error("--seed must be 1 or higher (the game ignores seed 0)")
    names = args.names or default_names(paths)
    if len(names) != len(paths):
        p.error("give one --names entry per model")

    results = {}
    for path, name in zip(paths, names):
        print(f"\nEvaluating {name} ({path})")
        try:
            results[name] = evaluate(path, name, args)
        except ValueError as error:
            sys.exit(f"Cannot evaluate {path}: {error}")

    args.out.mkdir(parents=True, exist_ok=True)
    rows = write_csvs(results, names, args.out)
    print_table(rows)

    fig = plot(results, names, args)
    image = args.out / "comparison.png"
    fig.savefig(image, dpi=150)
    print(f"\nSaved {image}, {args.out / 'games.csv'} and {args.out / 'summary.csv'}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
