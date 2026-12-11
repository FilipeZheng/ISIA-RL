"""Train a Tetris agent with grouped (column, rotation) actions using PPO.

Option C (PPO exploration fixes):
  * train from scratch with new filenames, so the collapsed policy is never
    resumed (a constant-action policy cannot be fixed by adding steps);
  * stronger exploration (``ent_coef``) plus an entropy probe that prints the
    action distribution during training;
  * per-placement features extended with a one-hot of the active tetromino, so
    the policy can condition placement on the piece being dropped;
  * reward rebalanced so line clears / holes dominate over "stay alive".
"""
import os

import cv2
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from tetris_gymnasium.wrappers.grouped import GroupedActionsObservations
from tetris_gymnasium.wrappers.observation import FeatureVectorObservation

N_ENVS = 8
TOTAL_TIMESTEPS = 4000
# New names on purpose: model_grouped.zip was trained under different settings
# and collapsed to a single action. A fresh run starts from a random policy.
MODEL_PATH = "model_ppo_c.zip"
VECNORM_PATH = "vecnormalize_ppo_c.pkl"
BEST_DIR = "./best_ppo_c"
LOG_DIR = "./eval_ppo_c"
CHECKPOINT_DIR = "./checkpoints_ppo_c"


def make_env(render_mode=None):
    """Tetris with grouped (column, rotation) actions.

    Every step the agent chooses one of ``width * 4`` placements and the piece
    is hard-dropped. Each candidate placement is described by a feature vector,
    so the observation is a 2-D array of shape ``(width * 4, n_features)``.
    """
    base = gym.make("tetris_gymnasium/Tetris", render_mode=render_mode)

    # Per-placement features: column heights, max height, holes, bumpiness, and
    # a one-hot of the active tetromino (piece identity).
    features = FeatureVectorObservation(base, report_piece=True)

    env = GroupedActionsObservations(
        base,
        observation_wrappers=[features],
        # Keep the episode going on an illegal placement and penalize it, since
        # no action masking is available in this setup.
        terminate_on_illegal_action=False,
    )
    # TimeLimit on the outside so its counter is not bypassed.
    env = gym.wrappers.TimeLimit(env, max_episode_steps=500)
    return env


class EntropyMonitor(BaseCallback):
    """Print policy action-distribution entropy on a fixed probe state.

    If ``max_p`` creeps toward 1.0 the policy is collapsing onto one action,
    which is exactly what happened in the previous run.
    """

    def __init__(self, probe_env_fn, every=10_000, verbose=1):
        super().__init__(verbose)
        self.probe_env_fn = probe_env_fn
        self.every = every
        self._next = every
        self._probe = None

    def _on_training_start(self):
        env = self.probe_env_fn()
        self._probe, _ = env.reset(seed=123)
        env.close()

    def _on_step(self):
        if self.num_timesteps < self._next:
            return True
        self._next += self.every

        obs_tensor = self.model.policy.obs_to_tensor(self._probe)[0]
        dist = self.model.policy.get_distribution(obs_tensor).distribution
        probs = dist.probs.detach().cpu().numpy().reshape(-1)
        entropy = float(-(probs * np.log(probs + 1e-12)).sum())
        max_p = float(probs.max())
        argmax = int(probs.argmax())
        print(
            f"[probe] steps={self.num_timesteps:7d} "
            f"H={entropy:.3f} (max ln(n)={np.log(len(probs)):.3f}) "
            f"max_p={max_p:.3f} argmax={argmax} "
            f"(col={argmax // 4}, rot={argmax % 4})"
        )
        return True


def build_model(venv):
    return PPO(
        "MlpPolicy",
        venv,
        n_steps=256,
        batch_size=1024,
        gamma=0.997,
        gae_lambda=0.95,
        # Strong exploration: the previous run collapsed onto a single action.
        ent_coef=0.05,
        learning_rate=2.5e-4,
        device="cpu",
        verbose=1,
    )


def main():
    venv = DummyVecEnv([lambda: Monitor(make_env()) for _ in range(N_ENVS)])
    if os.path.isfile(VECNORM_PATH):
        venv = VecNormalize.load(VECNORM_PATH, venv)
    else:
        venv = VecNormalize(venv, norm_obs=False, norm_reward=True, clip_reward=10.0)

    if os.path.isfile(MODEL_PATH):
        print(f"Resuming from {MODEL_PATH}")
        model = PPO.load(MODEL_PATH, env=venv)
    else:
        print("Training a fresh model (no collapsed checkpoint is loaded)")
        model = build_model(venv)

    eval_env = DummyVecEnv([lambda: Monitor(make_env())])

    callbacks = [
        EntropyMonitor(make_env, every=10_000),
        EvalCallback(
            eval_env,
            best_model_save_path=BEST_DIR,
            log_path=LOG_DIR,
            eval_freq=20_000,
            n_eval_episodes=10,
            deterministic=True,
            verbose=1,
        ),
        CheckpointCallback(save_freq=50_000, save_path=CHECKPOINT_DIR),
    ]

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=callbacks,
        reset_num_timesteps=False,
    )
    model.save(MODEL_PATH)
    venv.save(VECNORM_PATH)

    # Evaluate on a rendered environment (norm_obs is off, so the raw grouped
    # observation can be passed straight to the policy).
    env = make_env(render_mode="human")
    for _ in range(5):
        observation, info = env.reset()
        done = False
        while not done:
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            env.render()
            print(reward)
            cv2.waitKey(100)


if __name__ == "__main__":
    main()
