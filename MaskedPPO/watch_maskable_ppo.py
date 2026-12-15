"""Watch a maskable PPO checkpoint play Tetris in an OpenCV window.

This is the masked-PPO counterpart of ``watch_a2c.py``: it loads the custom
candidate policy and, crucially, passes the action mask on every prediction.

Run from the ``MaskedPPO`` folder, for example::

    ..\\.venv\\Scripts\\python.exe watch_maskable_ppo.py --seed 1000 --delay 100
    ..\\.venv\\Scripts\\python.exe watch_maskable_ppo.py \
        --model maskable_ppo/baseline/checkpoints/maskable_ppo_100000_steps.zip \
        --vecnorm maskable_ppo/baseline/checkpoints/maskable_ppo_vecnormalize_100000_steps.pkl

Controls: q / Esc quits, space pauses, n steps once while paused,
+ / = speeds up, - slows down.
"""
import argparse
import os
import sys
from pathlib import Path

import cv2
import gymnasium as gym
import numpy as np
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

# tetris_gymnasium and candidate_env.py are in the repository root, one folder up.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))  # MaskedPPO folder: default paths start here
from candidate_env import make_env
from maskable_candidate_policy import MaskableCandidatePolicy


def predict_action(model, vecnorm, obs, info, deterministic):
    """Greedy/sampled legal action for one raw (NormalizeFeatures) observation."""
    mask = np.asarray(info["action_mask"], dtype=bool)
    model_obs = vecnorm.normalize_obs(obs[None])[0] if vecnorm is not None else obs
    prediction = model.predict(
        model_obs,
        deterministic=deterministic,
        action_masks=mask,
    )[0]
    action = int(np.asarray(prediction).ravel()[0])
    return action, mask


def play(env, model, vecnorm, seed, delay, deterministic):
    """Play one episode; return (steps, lines, quit_requested)."""
    obs, info = env.reset(seed=seed)
    env.render()
    steps = lines = 0
    paused = False
    quit_requested = False

    while True:
        key = cv2.waitKey(40 if paused else delay) & 255
        if key in (27, ord("q"), ord("Q")):
            quit_requested = True
            break
        if key == 32:  # space
            paused = not paused
            continue
        if key in (ord("+"), ord("="), ord("-")):
            delay = max(25, delay // 2) if key != ord("-") else min(2000, delay * 2)
            continue
        if paused and key != ord("n"):
            continue

        action, mask = predict_action(model, vecnorm, obs, info, deterministic)
        legal = bool(mask[action])
        obs, reward, terminated, truncated, info = env.step(action)
        steps += 1
        lines += int(info.get("lines_cleared", 0))
        env.render()

        print(
            f"\rSteps {steps:4d}  Lines {lines:4d}  "
            f"col={action // 4:2d} rot={action % 4}  "
            f"reward={reward:7.2f}  legal={legal}   ",
            end="",
            flush=True,
        )

        if terminated or truncated:
            print("\n" + ("Game over" if terminated else "Episode limit reached"))
            if cv2.waitKey(1500) & 255 in (27, ord("q"), ord("Q")):
                quit_requested = True
            break

    print(f"\nFinished this episode with {steps} steps and {lines} lines.")
    return steps, lines, quit_requested


def set_max_steps(env, max_steps):
    """Override the 500-step TimeLimit for longer observation sessions."""
    wrapper = env
    while wrapper is not None:
        if isinstance(wrapper, gym.wrappers.TimeLimit):
            wrapper._max_episode_steps = max_steps
            return True
        wrapper = getattr(wrapper, "env", None)
    return False


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.path.join(HERE, "maskable_ppo", "baseline", "model_maskable_ppo.zip"))
    parser.add_argument("--vecnorm", default=os.path.join(HERE, "maskable_ppo", "baseline", "vecnormalize_maskable_ppo.pkl"))
    parser.add_argument(
        "--no-vecnorm",
        action="store_true",
        help="Ignore saved VecNormalize stats (safe here: norm_obs=False)",
    )
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--delay", type=int, default=100, help="ms between placements")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="Override the 500-step limit; 0 keeps the training limit",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample from the masked policy instead of taking the greedy action",
    )
    args = parser.parse_args()
    if args.delay < 1:
        parser.error("--delay must be positive")
    if args.seed < 0 or args.episodes < 1 or args.max_steps < 0:
        parser.error("--seed and --episodes must be nonnegative, --max-steps >= 0")
    return args


def main():
    args = parse_args()

    model_path = Path(args.model)
    if not model_path.is_file():
        raise SystemExit(f"Missing model: {model_path}")
    model = MaskablePPO.load(
        str(model_path),
        custom_objects={"MaskableCandidatePolicy": MaskableCandidatePolicy},
        device="cpu",
    )

    vecnorm = None
    if not args.no_vecnorm and args.vecnorm:
        vecnorm_path = Path(args.vecnorm)
        if not vecnorm_path.is_file():
            raise SystemExit(f"Missing VecNormalize stats: {vecnorm_path}")
        vecnorm = VecNormalize.load(str(vecnorm_path), DummyVecEnv([make_env]))
        vecnorm.training = False

    env = make_env(render_mode="human")
    if args.max_steps:
        if not set_max_steps(env, args.max_steps):
            env.close()
            raise SystemExit("Could not find a TimeLimit wrapper to override")

    mode = "stochastic" if args.stochastic else "deterministic"
    print(
        f"{model_path} | {mode} | seeds {args.seed}..{args.seed + args.episodes - 1}"
    )
    print("Click the game window. Space pauses, n steps, +/- speed, q quits.")

    try:
        total_steps = total_lines = 0
        for episode in range(args.episodes):
            steps, lines, quit_requested = play(
                env,
                model,
                vecnorm,
                args.seed + episode,
                args.delay,
                deterministic=not args.stochastic,
            )
            total_steps += steps
            total_lines += lines
            if quit_requested:
                break
        print(
            f"\nTotal: {total_steps} steps, {total_lines} lines "
            f"({total_lines / max(1, total_steps):.4f} lines/piece)"
        )
    finally:
        env.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

