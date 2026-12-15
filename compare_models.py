"""Compare any models of the project (DQN, A2C, MaskablePPO) on the same seeded games.

Usage (from any folder):
    python compare_models.py                              # pick models in a dialog
    python compare_models.py DQN/model-v4_hold.zip A2C/model_a2c_v10_1M.zip \
        MaskedPPO/maskable_ppo/tuned/best/best_model.zip
    python compare_models.py a.zip b.zip --names "DQN v4" "A2C v10" --games 30
    python compare_models.py a.zip b.zip --random-pieces --max-moves 1000

Models are loaded and played exactly as in play_model.py: the algorithm and
the environment are read from each model, and every model plays the same seeds,
so they all get the same pieces.

Metrics, per game:
    score        classic Tetris score: lines cleared at once, squared, times the
                 board width (10 / 40 / 90 / 160 for 1-4 lines). Independent of the
                 training rewards, so it is comparable between all models.
    lines        lines cleared
    pieces       pieces placed before game over (or the --max-moves limit)
    lines/piece  lines cleared per piece placed: how efficient the play is
    clears       how many single, double, triple and four-line clears
    holes        mean number of covered empty cells after each placement
    height       mean stack height after each placement
    illegal      illegal moves (only unmasked models, DQN and A2C, can make them)
    reward       sum of the training reward (only comparable between models
                 trained with the same reward settings)

Output, in --out (default: comparisons/<date_time>/ next to this script):
    games.csv        one row per model and game
    summary.csv      mean and standard deviation per model
    settings.json    the models, environments and options used
"""
import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from play_model import ALGO_NAMES, ROOT, Agent, pick_file, play_game

METRICS = ["score", "lines", "pieces", "moves", "illegal", "lines_per_piece",
           "holes", "height", "reward"]


def evaluate(agent, name, args):
    env = agent.make_env(random_pieces=args.random_pieces)
    games = []
    start = time.time()
    for i in range(args.games):
        g = play_game(agent, env, args.seed + i, args.max_moves)
        games.append(g)
        print(f"  {name} game {i + 1}/{args.games}: score={g['score']:,} "
              f"lines={g['lines']} pieces={g['pieces']}"
              + (f" illegal={g['illegal']}" if g["illegal"] else ""), flush=True)
    env.close()
    print(f"  {name}: {args.games} games in {time.time() - start:.0f}s")
    return games


# ----------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------
def write_results(results, names, agents, args, out):
    columns = ["model", "seed", *METRICS, "reached_limit", *[f"clears_{n}" for n in range(1, 5)]]
    with open(out / "games.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for name in names:
            for g in results[name]:
                writer.writerow({"model": name, **g})

    rows = []
    for name, agent in zip(names, agents):
        games = results[name]
        row = {"model": name, "algorithm": ALGO_NAMES[agent.algo],
               "environment": agent.env_name, "file": agent.path, "games": len(games)}
        for key in METRICS:
            values = np.array([g[key] for g in games], dtype=float)
            row[f"{key}_mean"] = round(values.mean(), 3)
            row[f"{key}_sd"] = round(values.std(), 3)
        row["max_score"] = max(g["score"] for g in games)
        row["reached_limit_pct"] = round(100 * np.mean([g["reached_limit"] for g in games]), 1)
        rows.append(row)
    with open(out / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    settings = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "games": args.games, "first_seed": args.seed, "max_moves": args.max_moves,
        "pieces": "random" if args.random_pieces else "7-piece bag",
        "models": [{"name": n, "file": a.path, "algorithm": ALGO_NAMES[a.algo],
                    "environment": a.env_name} for n, a in zip(names, agents)],
    }
    (out / "settings.json").write_text(json.dumps(settings, indent=2))
    return rows


def print_table(rows):
    header = (f"{'model':<28} {'algo':<11} {'score':>17} {'max':>7} {'lines':>15} "
              f"{'pieces':>17} {'l/piece':>8} {'holes':>6} {'height':>6} {'illegal':>8} "
              f"{'at limit':>8}")
    print("\n" + header)
    print("-" * len(header))
    for r in sorted(rows, key=lambda r: -r["score_mean"]):
        print(f"{r['model'][:28]:<28} {r['algorithm']:<11} "
              f"{r['score_mean']:>8,.0f} +-{r['score_sd']:<6,.0f} "
              f"{r['max_score']:>7,} "
              f"{r['lines_mean']:>6.1f} +-{r['lines_sd']:<6.1f} "
              f"{r['pieces_mean']:>7.0f} +-{r['pieces_sd']:<7.0f} "
              f"{r['lines_per_piece_mean']:>8.3f} "
              f"{r['holes_mean']:>6.1f} {r['height_mean']:>6.1f} "
              f"{r['illegal_mean']:>8.1f} {r['reached_limit_pct']:>7.0f}%")


def default_names(paths, agents):
    """Short labels: the file name (plus the folder when names repeat) and the algorithm."""
    stems = [Path(p).stem for p in paths]
    if len(set(stems)) < len(stems):
        stems = [f"{Path(p).parent.name}/{Path(p).stem}" for p in paths]
    names = [f"{s} ({ALGO_NAMES[a.algo]})" for s, a in zip(stems, agents)]
    if len(set(names)) < len(names):
        names = [f"{n} [{i + 1}]" for i, n in enumerate(names)]
    return names


def main():
    p = argparse.ArgumentParser(description="Compare any models of the project.")
    p.add_argument("models", nargs="*", help="model .zip files")
    p.add_argument("--names", nargs="+", help="a label for each model")
    p.add_argument("--games", type=int, default=20, help="games per model")
    p.add_argument("--seed", type=int, default=1,
                   help="seed of the first game (each next game adds 1); 1 or higher")
    p.add_argument("--max-moves", type=int, default=2000,
                   help="stop a game after this many moves (same for every model)")
    p.add_argument("--random-pieces", action="store_true",
                   help="draw pieces at random instead of from a 7-piece bag")
    p.add_argument("--out", type=Path, help="output folder (default: comparisons/<date_time>/)")
    args = p.parse_args()

    paths = args.models or pick_file(multiple=True)
    if not paths:
        p.error("no models selected")
    if args.seed < 1:
        p.error("--seed must be 1 or higher (the game ignores seed 0)")
    if args.names and len(args.names) != len(paths):
        p.error("give one --names entry per model")

    agents = []
    for path in paths:
        try:
            agents.append(Agent(path))
        except ValueError as error:
            sys.exit(f"Cannot use {path}: {error}")
        print(f"{path}: {agents[-1].describe()}")
    names = args.names or default_names(paths, agents)

    results = {}
    for name, agent in zip(names, agents):
        print(f"\nEvaluating {name}", flush=True)
        results[name] = evaluate(agent, name, args)

    out = args.out or ROOT / "comparisons" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    rows = write_results(results, names, agents, args, out)
    print_table(rows)
    print(f"\nSaved games.csv, summary.csv and settings.json in {out}")


if __name__ == "__main__":
    main()
