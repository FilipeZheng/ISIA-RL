"""Environment stack shared by the candidate-scorer runs (A2C and masked PPO).

``make_base_env`` builds the grouped-action Tetris environment and
``make_env`` adds the fixed feature scaling. This deliberately mirrors the A2C
v8/v10 branch:

* grouped (column, rotation) hard-drop actions;
* ``FeatureVectorObservation(report_piece=True)`` for every candidate;
* ``NormalizeFeatures`` divides the 13 board features by 20 and leaves the
  7-dim piece one-hot alone;
* ``VecNormalize`` is used with ``norm_obs=False`` in the training script, so
  observations stay on this fixed scale while rewards are normalized.

The reward mapping is not modified here.
"""
import gymnasium as gym
import numpy as np

from tetris_gymnasium.wrappers.grouped import GroupedActionsObservations
from tetris_gymnasium.wrappers.observation import FeatureVectorObservation


def make_base_env(render_mode=None):
    """Tetris with grouped (column, rotation) hard-drop actions.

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
        # Illegal placements are masked out by MaskablePPO, so this branch is
        # only a safety net if a mask ever goes stale; it should not trigger.
        terminate_on_illegal_action=False,
    )
    # TimeLimit on the outside so its counter is not bypassed.
    env = gym.wrappers.TimeLimit(env, max_episode_steps=500)
    return env


class NormalizeFeatures(gym.ObservationWrapper):
    """Fixed feature scaling used by the A2C candidate-scorer experiments."""

    def __init__(self, env):
        super().__init__(env)

        # 10 column heights + max height + holes + bumpiness are all on a
        # roughly 0..20 scale; the 7 piece one-hot entries are already 0/1.
        self.scale = np.ones(20, dtype=np.float32)
        self.scale[:13] = 20.0

        self.observation_space = gym.spaces.Box(
            low=env.observation_space.low / self.scale,
            high=env.observation_space.high / self.scale,
            dtype=np.float32,
        )

    def observation(self, observation):
        return observation.astype(np.float32) / self.scale


def make_env(render_mode=None):
    """Build the exact A2C-style Tetris environment (without reward overrides)."""
    return NormalizeFeatures(make_base_env(render_mode=render_mode))
