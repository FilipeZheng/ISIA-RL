"""Random search for masked-PPO hyperparameters.

The search varies only ``learning_rate``, the entropy schedule, ``n_steps`` and
``n_epochs``. Every candidate is trained for the requested number of timesteps
(100k by default), then evaluated deterministically on fixed seeds.

Results, candidate models and VecNormalize files are written under
``maskable_ppo/random_search`` by default. The winning configuration is written
to ``best_config.json`` for ``train_maskable_ppo.py --config``.
"""
import argparse
import csv
import gc
import json
import math
import os
import random
import time
from pathlib import Path
from types import SimpleNamespace

from eval_metrics import evaluate
from train_maskable_ppo import EntropyAnneal, build_model, make_vec_env

BASE_SCHEDULE = {
    "name": "linear_0.05_0.01_400k",
    "ent_start": 0.05,
    "ent_end": 0.01,
    "ent_horizon": 400_000,
}

SCHEDULES = [
    {"name": "const_0.01", "ent_start": 0.01, "ent_end": 0.01, "ent_horizon": 100_000},
    {"name": "const_0.03", "ent_start": 0.03, "ent_end": 0.03, "ent_horizon": 100_000},
    {"name": "linear_0.05_0.01_100k", "ent_start": 0.05, "ent_end": 0.01, "ent_horizon": 100_000},
    {"name": "linear_0.05_0.01_400k", "ent_start": 0.05, "ent_end": 0.01, "ent_horizon": 400_000},
    {"name": "linear_0.10_0.01_100k", "ent_start": 0.10, "ent_end": 0.01, "ent_horizon": 100_000},
    {"name": "linear_0.02_0.005_100k", "ent_start": 0.02, "ent_end": 0.005, "ent_horizon": 100_000},
]

BASE_CONFIG = {
    "learning_rate": 3e-4,
    "schedule": BASE_SCHEDULE["name"],
    "ent_start": BASE_SCHEDULE["ent_start"],
    "ent_end": BASE_SCHEDULE["ent_end"],
    "ent_horizon": BASE_SCHEDULE["ent_horizon"],
    "n_steps": 128,
    "n_epochs": 4,
    "batch_size": 256,
    "n_envs": 8,
}


def config_key(config):
    return (
        config["learning_rate"],
        config["schedule"],
        config["n_steps"],
        config["n_epochs"],
    )


def sample_configs(n_configs, search_seed):
    """Return the baseline followed by unique random candidates."""
    configs = [dict(BASE_CONFIG, config_id=0)]
    seen = {config_key(configs[0])}
    rng = random.Random(search_seed)

    while len(configs) < n_configs:
        schedule = rng.choice(SCHEDULES)
        config = {
            "learning_rate": round(10 ** rng.uniform(math.log10(1e-4), math.log10(1e-3)), 6),
            "schedule": schedule["name"],
            "ent_start": schedule["ent_start"],
            "ent_end": schedule["ent_end"],
            "ent_horizon": schedule["ent_horizon"],
            "n_steps": rng.choice([128, 256, 512]),
            "n_epochs": rng.choice([4, 6, 8]),
            "batch_size": BASE_CONFIG["batch_size"],
            "n_envs": BASE_CONFIG["n_envs"],
        }
        key = config_key(config)
        if key in seen:
            continue
        seen.add(key)
        config["config_id"] = len(configs)
        configs.append(config)

    return configs


def score_metrics(metrics):
    """Rank by line rate, then board quality and survival."""
    if not metrics:
        return float("-inf")
    survival_penalty = 0.005 * max(0.0, 500.0 - metrics["pieces_per_episode"])
    return (
        metrics["lines_per_piece"]
        - 0.01 * metrics["mean_holes"]
        - 0.002 * metrics["mean_bumpiness"]
        - 0.001 * metrics["mean_max_height"]
        - 0.05 * metrics["fatal_pick_rate"]
        - survival_penalty
    )


def result_row(result):
    metrics = result.get("metrics") or {}
    return {
        "config_id": result["config"]["config_id"],
        "learning_rate": result["config"]["learning_rate"],
        "schedule": result["config"]["schedule"],
        "ent_start": result["config"]["ent_start"],
        "ent_end": result["config"]["ent_end"],
        "ent_horizon": result["config"]["ent_horizon"],
        "n_steps": result["config"]["n_steps"],
        "n_epochs": result["config"]["n_epochs"],
        "timesteps": result.get("timesteps", 0),
        "train_seconds": round(result.get("train_seconds", 0.0), 1),
        "lines_per_piece": metrics.get("lines_per_piece", 0.0),
        "lines_per_episode": metrics.get("lines_per_episode", 0.0),
        "pieces_per_episode": metrics.get("pieces_per_episode", 0.0),
        "fatal_pick_rate": metrics.get("fatal_pick_rate", 0.0),
        "column_entropy": metrics.get("column_entropy", 0.0),
        "columns_used": metrics.get("columns_used", 0),
        "mean_max_height": metrics.get("mean_max_height", 0.0),
        "mean_holes": metrics.get("mean_holes", 0.0),
        "mean_bumpiness": metrics.get("mean_bumpiness", 0.0),
        "reward_per_piece": metrics.get("reward_per_piece", metrics.get("reward_mean", 0.0)),
        "singles_per_piece": metrics.get("singles_per_piece", 0.0),
        "doubles_per_piece": metrics.get("doubles_per_piece", 0.0),
        "triples_per_piece": metrics.get("triples_per_piece", 0.0),
        "tetrises_per_piece": metrics.get("tetrises_per_piece", 0.0),
        "tetris_line_share": metrics.get("tetris_line_share", 0.0),
        "line_clear_reward_per_piece": metrics.get("line_clear_reward_per_piece", 0.0),
        "score": result.get("score", float("-inf")),
        "error": result.get("error", ""),
    }


def write_outputs(out_dir, results):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ordered = sorted(results, key=lambda r: r["config"]["config_id"])
    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(ordered, f, indent=2)

    rows = [result_row(result) for result in ordered]
    if rows:
        with open(out_dir / "results.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    successful = [r for r in ordered if r.get("metrics") and not r.get("error")]
    if successful:
        best = max(successful, key=lambda r: r["score"])
        best_config = dict(best["config"])
        best_config["score"] = best["score"]
        best_config["metrics"] = best["metrics"]
        best_config["timesteps"] = best["timesteps"]
        with open(out_dir / "best_config.json", "w", encoding="utf-8") as f:
            json.dump(best_config, f, indent=2)
        return best

    return None


def train_one(config, args):
    run_dir = Path(args.out_dir) / f"config_{config['config_id']:02d}"
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    train_args = SimpleNamespace(
        n_steps=config["n_steps"],
        batch_size=config["batch_size"],
        n_epochs=config["n_epochs"],
        learning_rate=config["learning_rate"],
        ent_start=config["ent_start"],
        seed=args.seed,
    )

    print(
        f"  lr={config['learning_rate']:.6f} schedule={config['schedule']} "
        f"n_steps={config['n_steps']} n_epochs={config['n_epochs']}",
        flush=True,
    )

    venv = make_vec_env(config["n_envs"], dummy=False)
    try:
        model = build_model(venv, train_args)
        callback = EntropyAnneal(
            start=config["ent_start"],
            end=config["ent_end"],
            horizon=config["ent_horizon"],
            verbose=0,
        )

        started = time.time()
        model.learn(
            total_timesteps=args.timesteps,
            callback=callback,
            reset_num_timesteps=True,
        )
        train_seconds = time.time() - started
        timesteps = int(model.num_timesteps)

        model_path = run_dir / "model_maskable_ppo.zip"
        vecnorm_path = run_dir / "vecnormalize_maskable_ppo.pkl"
        model.save(str(model_path))
        venv.save(str(vecnorm_path))
    finally:
        venv.close()
        gc.collect()

    print(f"  trained {timesteps} steps in {train_seconds / 60:.1f} min; evaluating", flush=True)
    metrics = evaluate(
        str(model_path),
        str(vecnorm_path),
        n_episodes=args.episodes,
        seed0=args.eval_seed0,
        candidate=True,
    )
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return {
        "config": config,
        "timesteps": timesteps,
        "train_seconds": train_seconds,
        "metrics": metrics,
        "score": score_metrics(metrics),
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--configs", type=int, default=20)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--eval-seed0", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42, help="Training seed")
    parser.add_argument("--search-seed", type=int, default=20261214)
    parser.add_argument(
        "--out-dir",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "maskable_ppo", "random_search"),
    )
    parser.add_argument("--resume", action="store_true", help="Reuse completed runs")
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    configs = sample_configs(args.configs, args.search_seed)
    with open(out_dir / "configs.json", "w", encoding="utf-8") as f:
        json.dump(configs, f, indent=2)

    print(f"Random search: {len(configs)} configs, {args.timesteps} steps each", flush=True)
    results = []
    for index, config in enumerate(configs, 1):
        print(f"[{index}/{len(configs)}] config_{config['config_id']:02d}", flush=True)
        run_dir = out_dir / f"config_{config['config_id']:02d}"
        metrics_path = run_dir / "metrics.json"
        model_path = run_dir / "model_maskable_ppo.zip"

        if args.resume and metrics_path.is_file() and model_path.is_file():
            with open(metrics_path, encoding="utf-8") as f:
                metrics = json.load(f)
            result = {
                "config": config,
                "timesteps": args.timesteps,
                "train_seconds": 0.0,
                "metrics": metrics,
                "score": score_metrics(metrics),
            }
            print("  reusing existing metrics", flush=True)
        else:
            try:
                result = train_one(config, args)
            except Exception as exc:  # keep the search going and record the failure
                print(f"  FAILED: {exc}", flush=True)
                result = {
                    "config": config,
                    "timesteps": 0,
                    "train_seconds": 0.0,
                    "metrics": None,
                    "score": float("-inf"),
                    "error": repr(exc),
                }

        results.append(result)
        write_outputs(out_dir, results)

        if result.get("metrics"):
            m = result["metrics"]
            print(
                f"  lines/piece={m['lines_per_piece']:.4f} "
                f"height={m['mean_max_height']:.2f} holes={m['mean_holes']:.2f} "
                f"bump={m['mean_bumpiness']:.2f} score={result['score']:.4f}",
                flush=True,
            )

    best = write_outputs(out_dir, results)
    if best:
        print(
            f"Best config: {best['config']['config_id']} "
            f"score={best['score']:.4f} "
            f"lines/piece={best['metrics']['lines_per_piece']:.4f}",
            flush=True,
        )
        print(json.dumps(best["config"], indent=2), flush=True)
    else:
        print("No successful configuration", flush=True)


if __name__ == "__main__":
    main()
