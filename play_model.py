"""Play Tetris games with any model of the project: DQN, A2C or MaskablePPO.

Usage (from any folder):
    python play_model.py                                  # pick a model in a dialog
    python play_model.py DQN/model-v4_hold.zip
    python play_model.py A2C/model_a2c_v10_1M.zip --games 3 --delay 50
    python play_model.py MaskedPPO/maskable_ppo/tuned/best/best_model.zip --seed 1
    python play_model.py DQN/model-v3_queue.zip --random-pieces --no-render
    python play_model.py --list                           # every model in the project

The algorithm is read from the saved model. The environment is the one whose
observation space (shape and bounds) matches the model's:
    DQN         tetris_dqn.py, or tetris_dqn2.py (normal, hold, or without the queue)
    A2C         train_a2c_v10_long.py or train_a2c_v8_long.py (v8 if the file name says v8)
    MaskablePPO candidate_env.py; the action mask is passed on every move

Every environment uses the same Tetris game, so the same --seed gives the same
pieces for every model. Each environment's own time limit is removed and
--max-moves is used instead. MaskablePPO models need sb3_contrib installed.

A move is one action. Masked models only make legal moves, so for them moves and
pieces are the same; an unmasked model (DQN, A2C) can pick an illegal placement,
which costs a move but places nothing.
"""
import argparse
import json
import os
import sys
import zipfile
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ALGO_FOLDERS = ["DQN", "A2C", "MaskedPPO"]
# The repository root first, so the project's tetris_gymnasium wins over the installed one;
# then the algorithm folders, so their environments and custom policies can be imported.
for folder in [ROOT, *(ROOT / f for f in ALGO_FOLDERS)]:
    if str(folder) not in sys.path:
        sys.path.insert(1 if folder != ROOT else 0, str(folder))

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402

ALGO_NAMES = {"dqn": "DQN", "a2c": "A2C", "ppo": "PPO", "maskable_ppo": "MaskablePPO"}


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
def detect_algo(path):
    """Tell the algorithm apart by settings only that algorithm saves."""
    with zipfile.ZipFile(path) as z:
        data = json.loads(z.read("data"))
    policy_module = data.get("policy_class", {}).get("__module__", "")
    if "clip_range" in data:
        return "maskable_ppo" if "maskable" in policy_module else "ppo"
    if "exploration_fraction" in data:
        return "dqn"
    if "ent_coef" in data:
        return "a2c"
    raise ValueError(f"Cannot tell the algorithm of {path}; use --algo.")


def load_model(path, algo):
    if algo == "maskable_ppo":
        try:
            from sb3_contrib import MaskablePPO
        except ImportError:
            sys.exit("MaskablePPO models need sb3_contrib: pip install sb3-contrib")
        return MaskablePPO.load(path, device="cpu")
    from stable_baselines3 import A2C, DQN, PPO
    return {"dqn": DQN, "a2c": A2C, "ppo": PPO}[algo].load(path, device="cpu")


# ----------------------------------------------------------------------------
# Environments
# ----------------------------------------------------------------------------
def _builder(module, function="make_env", **options):
    def build(render_mode=None):
        return getattr(import_module(module), function)(render_mode=render_mode, **options)
    return build


ENVIRONMENTS = {
    "tetris_dqn2": _builder("tetris_dqn2", random_pieces=False),
    "tetris_dqn2 (hold)": _builder("tetris_dqn2", use_hold=True, random_pieces=False),
    "tetris_dqn2 (no queue)": _builder("tetris_dqn2", show_queue=False, random_pieces=False),
    "tetris_dqn": _builder("tetris_dqn"),
    "train_a2c_v10_long": _builder("train_a2c_v10_long"),
    "train_a2c_v8_long": _builder("train_a2c_v8_long"),
    "candidate_env": _builder("candidate_env"),
    "candidate_env (unscaled)": _builder("candidate_env", "make_base_env"),
}


def preferred_environments(algo, path):
    """Environments to try first: the ones this algorithm was trained with."""
    dqn = ["tetris_dqn2", "tetris_dqn2 (hold)", "tetris_dqn2 (no queue)", "tetris_dqn"]
    a2c = ["train_a2c_v10_long", "train_a2c_v8_long"]
    if "v8" in Path(path).name.lower():
        a2c.reverse()
    ppo = ["candidate_env", "candidate_env (unscaled)"]
    first = {"dqn": dqn, "a2c": a2c, "ppo": ppo, "maskable_ppo": ppo}[algo]
    return first + [name for name in ENVIRONMENTS if name not in first]


def spaces_match(a, b):
    return (a.shape == b.shape and np.allclose(a.low, b.low)
            and np.allclose(a.high, b.high))


def remove_time_limits(env):
    """Bypass every TimeLimit in the wrapper chain, so --max-moves is the only limit."""
    while isinstance(env, gym.wrappers.TimeLimit):
        env = env.env
    layer = env
    while isinstance(layer, gym.Wrapper):
        if isinstance(layer.env, gym.wrappers.TimeLimit):
            layer.env = layer.env.env
        else:
            layer = layer.env
    return env


def use_random_pieces(env):
    """Draw every piece independently instead of from the 7-piece bag."""
    from tetris_gymnasium.components.tetromino_queue import TetrominoQueue
    from tetris_gymnasium.components.tetromino_randomizer import TrueRandomizer
    game = env.unwrapped
    game.randomizer = TrueRandomizer(len(game.tetrominoes))
    game.queue = TetrominoQueue(game.randomizer)


class Agent:
    """A loaded model, plus the environment it plays in."""

    def __init__(self, path, algo=None):
        self.path = str(path)
        self.algo = algo or detect_algo(path)
        self.model = load_model(self.path, self.algo)
        self.masked = self.algo == "maskable_ppo"
        self.env_name = self._find_environment()

    def _find_environment(self):
        for name in preferred_environments(self.algo, self.path):
            env = ENVIRONMENTS[name]()
            matches = spaces_match(env.observation_space, self.model.observation_space)
            env.close()
            if matches:
                return name
        raise ValueError(f"No project environment matches the observations of {self.path} "
                         f"(shape {self.model.observation_space.shape}).")

    def make_env(self, render_mode=None, random_pieces=False):
        env = remove_time_limits(ENVIRONMENTS[self.env_name](render_mode))
        if random_pieces:
            use_random_pieces(env)
        return env

    def act(self, observation, legal):
        if self.masked:
            action, _ = self.model.predict(observation, action_masks=legal, deterministic=True)
        else:
            action, _ = self.model.predict(observation, deterministic=True)
        return int(np.asarray(action).ravel()[0])

    def describe(self):
        return f"{ALGO_NAMES[self.algo]} model, environment {self.env_name}"


# ----------------------------------------------------------------------------
# Games
# ----------------------------------------------------------------------------
def play_game(agent, env, seed=None, max_moves=2000, render=False, delay=100):
    """Play one greedy game and return its metrics."""
    game = env.unwrapped
    observation, info = env.reset(seed=seed)
    score = lines = pieces = moves = illegal = 0
    reward = 0.0
    clears = [0, 0, 0, 0]
    holes, heights = [], []
    done = False
    if render:
        import cv2
    while not done and moves < max_moves:
        legal = np.asarray(env.get_wrapper_attr("legal_actions_mask"), dtype=bool)
        action = agent.act(observation, legal)
        observation, r, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        moves += 1
        reward += float(r)
        if legal[action]:
            pieces += 1
        else:
            illegal += 1
        cleared = int(info.get("lines_cleared", 0))
        lines += cleared
        score += game.score(cleared)
        if 1 <= cleared <= 4:
            clears[cleared - 1] += 1
        if not game.game_over:
            holes.append(game.count_covered_empty_tiles())
            heights.append(game.get_stack_height())
        if render:
            env.render()
            cv2.setWindowProperty("Tetris Gymnasium", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            cv2.waitKey(delay)
    return {
        "seed": seed,
        "score": score,
        "lines": lines,
        "pieces": pieces,
        "moves": moves,
        "illegal": illegal,
        "lines_per_piece": lines / pieces if pieces else 0.0,
        "holes": float(np.mean(holes)) if holes else 0.0,
        "height": float(np.mean(heights)) if heights else 0.0,
        "reward": reward,
        "reached_limit": not done,
        **{f"clears_{n}": clears[n - 1] for n in range(1, 5)},
    }


def list_models():
    """Every model .zip in the algorithm folders, with its algorithm."""
    found = []
    for folder in ALGO_FOLDERS:
        for path in sorted((ROOT / folder).rglob("*.zip")):
            try:
                algo = ALGO_NAMES[detect_algo(path)]
            except (KeyError, ValueError, zipfile.BadZipFile):
                continue  # not a Stable-Baselines3 model
            found.append((path.relative_to(ROOT), algo))
    return found


def pick_file(multiple=False):
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    options = dict(initialdir=str(ROOT),
                   filetypes=[("Stable-Baselines3 model", "*.zip"), ("All files", "*.*")])
    if multiple:
        paths = list(filedialog.askopenfilenames(title="Select the models", **options))
    else:
        path = filedialog.askopenfilename(title="Select a model", **options)
        paths = [path] if path else []
    root.destroy()
    return paths


def main():
    p = argparse.ArgumentParser(description="Play Tetris with any model of the project.")
    p.add_argument("model", nargs="?", help="path to the model .zip")
    p.add_argument("--games", type=int, default=5)
    p.add_argument("--delay", type=int, default=100, help="milliseconds between moves")
    p.add_argument("--seed", type=int,
                   help="seed of the first game (each next game adds 1); 1 or higher")
    p.add_argument("--random-pieces", action="store_true",
                   help="draw pieces at random instead of from a 7-piece bag")
    p.add_argument("--max-moves", type=int, default=2000, help="stop a game after this many moves")
    p.add_argument("--no-render", action="store_true", help="play without a window, only print results")
    p.add_argument("--algo", choices=ALGO_NAMES, help="default: read from the file")
    p.add_argument("--list", action="store_true", help="list every model in the project and exit")
    args = p.parse_args()

    if args.list:
        for path, algo in list_models():
            print(f"{algo:12s} {path}")
        return
    if args.seed is not None and args.seed < 1:
        p.error("--seed must be 1 or higher (the game ignores seed 0)")
    paths = [args.model] if args.model else pick_file()
    if not paths:
        p.error("no model selected")

    agent = Agent(paths[0], args.algo)
    print(f"{paths[0]}: {agent.describe()}")
    print("Pieces: " + ("random" if args.random_pieces else "7-piece bag"))
    render = not args.no_render
    env = agent.make_env("human" if render else None, args.random_pieces)
    results = []
    for game in range(1, args.games + 1):
        seed = None if args.seed is None else args.seed + game - 1
        g = play_game(agent, env, seed, args.max_moves, render, args.delay)
        end = "move limit" if g["reached_limit"] else "game over"
        print(f"Game {game}: score={g['score']:,} lines={g['lines']} pieces={g['pieces']}"
              + (f" illegal={g['illegal']}" if g["illegal"] else "") + f" ({end})")
        results.append(g)
    env.close()
    if render:
        import cv2
        cv2.destroyAllWindows()

    n = len(results)
    mean = lambda key: sum(g[key] for g in results) / n  # noqa: E731
    print(f"\nAverage over {n} games: score={mean('score'):,.0f} lines={mean('lines'):.1f} "
          f"pieces={mean('pieces'):.0f} illegal={mean('illegal'):.1f}")


if __name__ == "__main__":
    main()
