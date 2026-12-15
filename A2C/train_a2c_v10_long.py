import os
import sys

import gymnasium as gym
import numpy as np
from candidate_policy import CandidatePolicy
from stable_baselines3 import A2C
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    VecNormalize
)
from stable_baselines3.common.callbacks import CheckpointCallback

from dataclasses import replace

# tetris_gymnasium and candidate_env.py are in the repository root, one folder up.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Default files and folders live next to this script, wherever it is run from.
HERE = os.path.dirname(os.path.abspath(__file__))
from candidate_env import make_base_env as original_make_env


class IllegalActionPenalty(gym.Wrapper):

    def step(self, action):

        legal = self.env.get_wrapper_attr(
            "legal_actions_mask"
        )

        is_illegal = not bool(legal[int(action)])

        obs, reward, terminated, truncated, info = (
            self.env.step(action)
        )

        if is_illegal:
            reward = self.env.unwrapped.rewards.invalid_action

            if terminated:
                reward += self.env.unwrapped.rewards.game_over

        return obs, reward, terminated, truncated, info

class NormalizeFeatures(gym.ObservationWrapper):

    def __init__(self, env):
        super().__init__(env)

        self.scale = np.ones(20, dtype=np.float32)
        self.scale[:13] = 20.0

        self.observation_space = gym.spaces.Box(
            low=env.observation_space.low / self.scale,
            high=env.observation_space.high / self.scale,
            dtype=np.float32
        )

    def observation(self, observation):
        return observation.astype(np.float32) / self.scale
def make_env(render_mode=None):

    env = original_make_env(render_mode=render_mode)

    env.unwrapped.rewards = replace(
    env.unwrapped.rewards,
    game_over=-50,
    invalid_action=-10,
    covered=-1,
    alife = 1.5
    )
    env = IllegalActionPenalty(env)
    env = NormalizeFeatures(env)

    return env

N_ENVS = 8
TOTAL_TIMESTEPS = 1_000_000
SEED = 42

def main():

    venv = DummyVecEnv([
        lambda: Monitor(make_env())
        for _ in range(N_ENVS)
    ])

    venv = VecNormalize(
        venv,
        norm_obs=False,
        norm_reward=True,
        clip_reward=10.0,
        gamma=0.997
    )

    model = A2C(
        policy=CandidatePolicy,
        policy_kwargs={
            "net_arch": dict(pi=[], vf=[64, 64])
        },
        env=venv,
        learning_rate=0.0007,
        n_steps=64,
        gamma=0.997,
        gae_lambda=0.95,
        ent_coef=0.05,
        vf_coef=0.5,
        normalize_advantage=True,
        device="cpu",
        seed=SEED,
        verbose=1,
        tensorboard_log=os.path.join(HERE, "logs", "a2c_v10")
    )
    checkpoint_callback = CheckpointCallback(
    save_freq=100_000 // N_ENVS,
    save_path=os.path.join(HERE, "checkpoints", "v10"),
    name_prefix="a2c_v10",
    save_vecnormalize=True
)

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=checkpoint_callback,
        log_interval=10
    )

    model.save(os.path.join(HERE, "model_a2c_v10_1M"))
    venv.save(os.path.join(HERE, "vecnormalize_a2c_v10_1M.pkl"))       

    venv.close()

if __name__ == "__main__":
    main()    