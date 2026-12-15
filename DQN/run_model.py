"""Watch a trained Tetris model play.

Usage:
    python run_model.py                          # pick the .zip in a dialog
    python run_model.py model_dqn2_seed1.zip     # give the path directly
    python run_model.py best_dqn2/best_model.zip --games 10 --delay 50
    python run_model.py best_dqn2/best_model.zip --random-pieces  # no 7-piece bag

Works with DQN and PPO models, from tetris0.py, tetris_dqn.py or tetris_dqn2.py:
the algorithm and the matching environment are read from the saved model.
"""
import argparse
import json
import zipfile

import cv2
from stable_baselines3 import DQN, PPO

import tetris_dqn
import tetris_dqn2

ALGOS = {"dqn": DQN, "ppo": PPO}


def pick_file():
    """Open a file dialog to choose a model .zip."""
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    path = filedialog.askopenfilename(
        title="Select a trained model",
        filetypes=[("Stable-Baselines3 model", "*.zip"), ("All files", "*.*")],
    )
    root.destroy()
    return path


def detect_algo(path):
    """Tell DQN from PPO by a setting that only that algorithm saves."""
    with zipfile.ZipFile(path) as z:
        data = json.loads(z.read("data"))
    if "exploration_fraction" in data:
        return "dqn"
    if "clip_range" in data:
        return "ppo"
    raise ValueError(f"Cannot tell the algorithm of {path!r}; use --algo.")


def make_matching_env(model, render_mode=None, random_pieces=False):
    """Use the environment whose observations match what the model expects."""
    candidates = [
        (tetris_dqn2, {"random_pieces": random_pieces}),
        (tetris_dqn2, {"use_hold": True, "random_pieces": random_pieces}),
        # Models trained before the next pieces were added to the observation.
        (tetris_dqn2, {"show_queue": False, "random_pieces": random_pieces}),
    ]
    if not random_pieces:  # tetris_dqn.py only has the 7-piece bag
        candidates.append((tetris_dqn, {}))
    for module, options in candidates:
        env = module.make_env(render_mode=render_mode, **options)
        if env.observation_space.shape == model.observation_space.shape:
            print(f"Using the environment from {module.__name__}.py")
            return env
        env.close()
    raise ValueError(
        f"No environment for shape {model.observation_space.shape}"
        + (" with random pieces" if random_pieces else "")
    )


def main():
    p = argparse.ArgumentParser(description="Watch a trained Tetris model play.")
    p.add_argument("model", nargs="?", help="path to the model .zip")
    p.add_argument("--algo", choices=ALGOS, help="default: read from the file")
    p.add_argument("--games", type=int, default=5)
    p.add_argument("--delay", type=int, default=100,
                   help="milliseconds between moves")
    p.add_argument("--seed", type=int, help="seed for the first game "
                   "(each next game adds 1), for repeatable pieces; 1 or higher")
    p.add_argument("--random-pieces", action="store_true",
                   help="draw pieces at random instead of from a 7-piece bag "
                   "(only for models from tetris_dqn2.py)")
    args = p.parse_args()
    if args.seed is not None and args.seed < 1:
        p.error("--seed must be 1 or higher (the game ignores seed 0)")

    path = args.model or pick_file()
    if not path:
        p.error("no model selected")
    algo = args.algo or detect_algo(path)
    model = ALGOS[algo].load(path, device="cpu")
    print(f"Loaded {algo.upper()} model from {path}")

    env = make_matching_env(
        model, render_mode="human", random_pieces=args.random_pieces
    )
    print("Pieces: " + ("random" if args.random_pieces else "7-piece bag"))
    totals = []
    for game in range(1, args.games + 1):
        seed = None if args.seed is None else args.seed + game - 1
        observation, info = env.reset(seed=seed)
        done, total_reward, lines, steps = False, 0.0, 0, 0
        while not done:
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, info = env.step(action)
            if game==1:
                print(observation)
            done = terminated or truncated
            total_reward += float(reward)
            lines += int(info.get("lines_cleared", 0))
            steps += 1
            env.render()
            cv2.waitKey(args.delay)
        end = "time limit" if truncated else "game over"
        print(f"Game {game}: reward={total_reward:.1f} lines={lines} "
              f"placements={steps} ({end})")
        totals.append((total_reward, lines, steps))
    env.close()
    cv2.destroyAllWindows()

    n = len(totals)
    print(f"\nAverage over {n} games: "
          f"reward={sum(t[0] for t in totals) / n:.1f} "
          f"lines={sum(t[1] for t in totals) / n:.1f} "
          f"placements={sum(t[2] for t in totals) / n:.1f}")


if __name__ == "__main__":
    main()
