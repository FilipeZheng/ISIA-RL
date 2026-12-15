"""Train a Tetris agent with grouped (column, rotation) actions using DQN.

DQN counterpart of ``tetris0.py`` (PPO). Same environment and features:
  * grouped actions: each step the agent picks one of ``width * 4``
    (column, rotation) placements and the piece is hard-dropped;
  * per-placement features extended with a one-hot of the active tetromino;
  * separate filenames, so it never loads a PPO checkpoint.

What changes for DQN:
  * exploration comes from an epsilon-greedy schedule (``exploration_*``)
    instead of an entropy bonus;
  * transitions go into a replay buffer and a target network stabilises the
    Q-learning targets;
  * the probe callback prints Q-values on a fixed state instead of policy
    entropy (a Q-function that gives every action the same value, or always
    the same argmax, is the DQN version of a collapsed policy).
"""
import os
import sys

import cv2
import gymnasium as gym
import numpy as np
import torch as th
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

# tetris_gymnasium and candidate_env.py are in the repository root, one folder up.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tetris_gymnasium.wrappers.grouped import GroupedActionsObservations
from tetris_gymnasium.wrappers.observation import FeatureVectorObservation
from tetris_gymnasium.mappings.rewards import RewardsMapping

N_ENVS = 8
TOTAL_TIMESTEPS = 1000000
# Default files and folders live next to this script, wherever it is run from.
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model_dqn.zip")
VECNORM_PATH = os.path.join(HERE, "vecnormalize_dqn.pkl")
BEST_DIR = os.path.join(HERE, "best_dqn")
LOG_DIR = os.path.join(HERE, "eval_dqn")
CHECKPOINT_DIR = os.path.join(HERE, "checkpoints_dqn")


class SameFeatures(FeatureVectorObservation):
    """Ignore the top row of the board, as the installed package does."""

    def observation(self, observation):
        observation["board"][0] = 0
        return super().observation(observation)


class SameObservations(GroupedActionsObservations):
    """Show game-ending placements as an empty board, as the installed package does.

    The MaskedPPO package shows them as a full board. No real placement can look
    like that (full lines are cleared), so a legal full board means game over.
    """

    def observation(self, observation):
        rows = super().observation(observation)
        heights, holes = rows[:, :10], rows[:, 11]
        full = (heights >= 19).all(axis=1) & (holes == 0)
        rows[full & (self.legal_actions_mask == 1), :13] = 0
        return rows


def make_env(render_mode=None):
    """Tetris with grouped (column, rotation) actions.

    Every step the agent chooses one of ``width * 4`` placements and the piece
    is hard-dropped. Each candidate placement is described by a feature vector,
    so the observation is a 2-D array of shape ``(width * 4, n_features)``.
    """
    base = gym.make("tetris_gymnasium/Tetris", render_mode=render_mode,
                rewards_mapping=RewardsMapping(alife=1, clear_line=0, game_over=-20,
                    invalid_action=-10, height=-1, covered=-3))

    # Per-placement features: column heights, max height, holes, bumpiness, and
    # a one-hot of the active tetromino (piece identity).
    features = SameFeatures(base, report_piece=True)

    env = SameObservations(
        base,
        observation_wrappers=[features],
        # Keep the episode going on an illegal placement and penalize it, since
        # no action masking is available in this setup.
        terminate_on_illegal_action=False,
    )
    # TimeLimit on the outside so its counter is not bypassed.
    env = gym.wrappers.TimeLimit(env, max_episode_steps=500)
    return env


class QValueMonitor(BaseCallback):
    """Print Q-values on a fixed probe state, plus the current epsilon.

    ``spread`` (max Q - min Q) near zero means the network cannot tell the
    placements apart; an argmax that never changes across probes means it has
    locked onto a single action.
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
        with th.no_grad():
            q = self.model.q_net(obs_tensor).cpu().numpy().reshape(-1)
        argmax = int(q.argmax())
        print(
            f"[probe] steps={self.num_timesteps:7d} "
            f"eps={self.model.exploration_rate:.3f} "
            f"Q max={q.max():.3f} mean={q.mean():.3f} "
            f"spread={q.max() - q.min():.3f} argmax={argmax} "
            f"(col={argmax // 4}, rot={argmax % 4})"
        )
        return True


# Default DQN hyperparameters. experiments_dqn.py overrides these per run.
DQN_PARAMS = dict(
    learning_rate=1e-4,
    buffer_size=100_000,
    learning_starts=1_000,
    batch_size=128,
    gamma=0.99,
    # Collect 4 vec-steps (4 * N_ENVS transitions), then do N_ENVS
    # gradient steps: one update per 4 transitions, the classic DQN ratio.
    train_freq=4,
    gradient_steps=N_ENVS,
    target_update_interval=2_000,
    # Epsilon-greedy: decay from 1.0 to 0.05 over the first 30% of training.
    exploration_fraction=0.3,
    exploration_initial_eps=1.0,
    exploration_final_eps=0.05,
    policy_kwargs=dict(net_arch=[256, 256]),
    device="cpu",
    verbose=1,
)


def build_model(venv, **overrides):
    """Build a DQN with DQN_PARAMS, replacing any keys given in overrides."""
    return DQN("MlpPolicy", venv, **{**DQN_PARAMS, **overrides})


def main():
    venv = DummyVecEnv([lambda: Monitor(make_env()) for _ in range(N_ENVS)])
    if os.path.isfile(VECNORM_PATH):
        venv = VecNormalize.load(VECNORM_PATH, venv)
    else:
        venv = VecNormalize(venv, norm_obs=False, norm_reward=True, clip_reward=10.0)

    if os.path.isfile(MODEL_PATH):
        # The replay buffer is not saved, so a resumed run refills it from
        # scratch (it waits learning_starts steps before updating again).
        print(f"Resuming from {MODEL_PATH}")
        model = DQN.load(MODEL_PATH, env=venv)
    else:
        print("Training a fresh DQN model")
        model = build_model(venv)

    # EvalCallback syncs normalization stats from the training env, so the
    # eval env must be a VecNormalize too. training=False freezes its stats and
    # norm_reward=False makes evaluation report the raw game reward.
    eval_env = VecNormalize(
        DummyVecEnv([lambda: Monitor(make_env())]),
        norm_obs=False,
        norm_reward=False,
        training=False,
    )

    callbacks = [
        QValueMonitor(make_env, every=10_000),
        # Callback frequencies count vec-env calls, each of which is N_ENVS
        # timesteps, so divide to get the frequency in timesteps.
        EvalCallback(
            eval_env,
            best_model_save_path=BEST_DIR,
            log_path=LOG_DIR,
            eval_freq=max(20_000 // N_ENVS, 1),
            n_eval_episodes=10,
            deterministic=True,
            verbose=1,
        ),
        CheckpointCallback(
            save_freq=max(50_000 // N_ENVS, 1), save_path=CHECKPOINT_DIR
        ),
    ]

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=callbacks,
        reset_num_timesteps=False,
    )
    model.save(MODEL_PATH)
    venv.save(VECNORM_PATH)

    # Evaluate on a rendered environment (norm_obs is off, so the raw grouped
    # observation can be passed straight to the network). deterministic=True
    # makes DQN act greedily, with no epsilon exploration.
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
