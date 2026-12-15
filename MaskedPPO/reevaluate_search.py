"""Re-evaluate saved random-search candidates with the current metrics code."""
import json
from pathlib import Path

import maskable_ppo_search as search
from eval_metrics import evaluate

OUT = Path(__file__).resolve().parent / "maskable_ppo" / "random_search"
EPISODES = 20
SEED0 = 1000


def main():
    with open(OUT / "results.json", encoding="utf-8") as f:
        results = json.load(f)

    for result in results:
        config = result["config"]
        run_dir = OUT / f"config_{config['config_id']:02d}"
        model_path = run_dir / "model_maskable_ppo.zip"
        vecnorm_path = run_dir / "vecnormalize_maskable_ppo.pkl"
        if not model_path.is_file():
            continue

        print(f"Re-evaluating config_{config['config_id']:02d}", flush=True)
        metrics = evaluate(
            str(model_path),
            str(vecnorm_path),
            n_episodes=EPISODES,
            seed0=SEED0,
            candidate=True,
        )
        with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

        result["metrics"] = metrics
        result["score"] = search.score_metrics(metrics)
        result.pop("error", None)

    search.write_outputs(OUT, results)

    successful = [r for r in results if r.get("metrics")]
    best_reward = max(successful, key=lambda r: r["metrics"]["reward_per_piece"])
    with open(OUT / "best_by_reward_per_piece.json", "w", encoding="utf-8") as f:
        json.dump(best_reward, f, indent=2)

    print("\n=== reward_per_piece leaderboard ===", flush=True)
    for result in sorted(
        successful, key=lambda r: r["metrics"]["reward_per_piece"], reverse=True
    )[:10]:
        config = result["config"]
        metrics = result["metrics"]
        print(
            f"config_{config['config_id']:02d} "
            f"reward_per_piece={metrics['reward_per_piece']:.4f} "
            f"lines_per_piece={metrics['lines_per_piece']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
