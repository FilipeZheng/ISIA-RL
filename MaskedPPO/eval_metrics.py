"""Fixed-seed deterministic evaluation of a grouped-actions Tetris policy.

Reports placement diversity (column histogram / entropy), lines per piece,
board quality, and how often the greedy action is a fatal placement. The saved
``VecNormalize`` statistics are applied to observations exactly as in training,
while all metrics are read from the raw environment.
"""
import argparse
import copy
import json
import os
import sys

import numpy as np
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

# tetris_gymnasium and candidate_env.py are in the repository root, one folder up.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))  # MaskedPPO folder: default paths start here
from candidate_env import make_base_env, make_env as make_candidate_env
from maskable_candidate_policy import MaskableCandidatePolicy


def placement_is_fatal(env, action):
    """Mirror the wrapper's hard-drop and check whether the placement tops out."""
    u = env.unwrapped
    x_base, r = action // 4, action % 4
    piece = copy.deepcopy(u.active_tetromino)
    for _ in range(r):
        piece = u.rotate(piece)
    x = x_base + u.padding - piece.matrix.shape[1] // 2
    y = 0
    while not u.collision(piece, x, y + 1):
        y += 1
    return bool(u.collision(piece, x, y))


def entropy(counts):
    p = counts / max(1, counts.sum())
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def evaluate(model_path, vecnorm_path, n_episodes=20, seed0=1000, candidate=False):
    env_fn = make_candidate_env if candidate else make_base_env
    env = env_fn()

    vecnorm = None
    if vecnorm_path:
        vecnorm = VecNormalize.load(vecnorm_path, DummyVecEnv([lambda: env_fn()]))
        print(f"VecNormalize: norm_obs={vecnorm.norm_obs}, norm_reward={vecnorm.norm_reward}")

    model = MaskablePPO.load(
        model_path,
        custom_objects={"MaskableCandidatePolicy": MaskableCandidatePolicy},
    )
    print(f"Model: {model_path}")

    actions = np.zeros(40, dtype=np.int64)
    lines = episodes = pieces = fatal = 0
    clear_counts = {1: 0, 2: 0, 3: 0, 4: 0}
    ep_lengths = []
    holes, bumpiness, max_heights, rewards = [], [], [], []

    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed0 + ep)
        done = False
        steps = 0
        while not done:
            mask = np.asarray(info["action_mask"], dtype=bool)
            model_obs = vecnorm.normalize_obs(obs[None])[0] if vecnorm else obs
            prediction = model.predict(model_obs, deterministic=True, action_masks=mask)[0]
            action = int(np.asarray(prediction).ravel()[0])

            actions[action] += 1
            fatal += int(placement_is_fatal(env, action))
            pieces += 1
            steps += 1

            obs, reward, terminated, truncated, info = env.step(action)
            rewards.append(float(reward))
            cleared = int(info.get("lines_cleared", 0))
            lines += cleared
            if cleared in clear_counts:
                clear_counts[cleared] += 1

            board = info.get("board")
            if board is not None:
                b = np.asarray(board).ravel()
                max_heights.append(float(b[10]))
                holes.append(float(b[11]))
                bumpiness.append(float(b[12]))

            done = terminated or truncated
        ep_lengths.append(steps)
        episodes += 1

    env.close()

    columns = actions.reshape(10, 4).sum(axis=1)
    rewards = np.asarray(rewards)
    total_clears = sum(clear_counts.values())
    line_clear_reward = (
        clear_counts[1] * 20
        + clear_counts[2] * 60
        + clear_counts[3] * 120
        + clear_counts[4] * 200
    )
    return {
        "episodes": episodes,
        "lines": lines,
        "lines_per_episode": lines / max(1, episodes),
        "lines_per_piece": lines / max(1, pieces),
        "pieces_per_episode": pieces / max(1, episodes),
        "fatal_pick_rate": fatal / max(1, pieces),
        "clears": clear_counts[1] + clear_counts[2] + clear_counts[3] + clear_counts[4],
        "singles": clear_counts[1],
        "doubles": clear_counts[2],
        "triples": clear_counts[3],
        "tetrises": clear_counts[4],
        "clears_per_piece": total_clears / max(1, pieces),
        "singles_per_piece": clear_counts[1] / max(1, pieces),
        "doubles_per_piece": clear_counts[2] / max(1, pieces),
        "triples_per_piece": clear_counts[3] / max(1, pieces),
        "tetrises_per_piece": clear_counts[4] / max(1, pieces),
        "mean_lines_per_clear": lines / max(1, total_clears),
        "tetris_line_share": (4 * clear_counts[4]) / max(1, lines),
        "line_clear_reward_per_piece": line_clear_reward / max(1, pieces),
        "action_entropy": entropy(actions),
        "column_entropy": entropy(columns),
        "columns_used": int(np.count_nonzero(columns)),
        "column_histogram": columns.tolist(),
        "action_histogram": actions.tolist(),
        "mean_max_height": float(np.mean(max_heights)) if max_heights else 0.0,
        "mean_holes": float(np.mean(holes)) if holes else 0.0,
        "mean_bumpiness": float(np.mean(bumpiness)) if bumpiness else 0.0,
        "reward_mean": float(rewards.mean()),
        "reward_per_piece": float(rewards.mean()),
        "reward_std": float(rewards.std()),
        "reward_min": float(rewards.min()),
        "reward_max": float(rewards.max()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.path.join(HERE, "maskable_ppo", "baseline", "model_maskable_ppo.zip"))
    parser.add_argument("--vecnorm", default=os.path.join(HERE, "maskable_ppo", "baseline", "vecnormalize_maskable_ppo.pkl"))
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed0", type=int, default=1000)
    parser.add_argument(
        "--candidate",
        action="store_true",
        help="Use the A2C-style NormalizeFeatures environment for a maskable PPO candidate model",
    )
    parser.add_argument("--json", default=None, help="Optional path to save the metrics as JSON")
    args = parser.parse_args()

    metrics = evaluate(
        args.model, args.vecnorm, args.episodes, args.seed0, args.candidate
    )

    print("\n=== Evaluation metrics ===")
    for key in (
        "episodes", "lines", "lines_per_episode", "lines_per_piece",
        "pieces_per_episode", "fatal_pick_rate", "clears",
        "singles", "doubles", "triples", "tetrises",
        "singles_per_piece", "doubles_per_piece", "triples_per_piece",
        "tetrises_per_piece", "mean_lines_per_clear", "tetris_line_share",
        "line_clear_reward_per_piece", "action_entropy",
        "column_entropy", "columns_used", "mean_max_height", "mean_holes",
        "mean_bumpiness", "reward_mean", "reward_per_piece", "reward_std",
        "reward_min", "reward_max",
    ):
        value = metrics[key]
        print(f"{key:>20}: {value:.4f}" if isinstance(value, float) else f"{key:>20}: {value}")
    print(f"{'column_histogram':>20}: {metrics['column_histogram']}")

    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
