"""Train a Tetris agent with DQN, scoring every placement with one shared network.

Second version of ``tetris_dqn.py``. Three things change:
  1. Shared network: the 40 candidate placements are no longer flattened into
     one long vector. The same small network reads one placement at a time and
     returns its Q-value, so "holes are bad" is learned once, not 40 times.
  2. Game-ending placements are marked. The original wrapper shows them as an
     empty board, which looks perfect. Here they look like a full board and
     have their own flag.
  3. Each placement also reports how many lines it clears, and the next pieces.

The observation is therefore (40, 50) instead of (40, 20):
    0-9    column heights            13-19  piece being placed (one-hot)
    10     maximum height            20     lines cleared by the placement
    11     holes                     21     1 if the placement ends the game
    12     bumpiness                 22-49  next 4 pieces (one-hot each)

Hold mode (``python tetris_dqn2.py --hold``) lets the agent hold a piece.
Actions 40-79 repeat placements 0-39, but first swap the current piece with the
held one (or with the next piece, while the hold slot is empty). The observation
becomes (80, 57): every row describes the hold slot and the queue as they will
be after that action, and 50-56 is the held piece (all zeros if empty).

``--random-pieces`` draws every piece independently instead of using the 7-piece
bag, so repeats and long waits for a piece can happen. Observations and actions
stay the same. It can be combined with ``--hold``.

All runs use the same filenames and folders, whatever the options, so they
replace each other's files. A run stops if the saved model was trained with
the other setting of ``--hold``. With ``--random-pieces`` it resumes the saved
model, because the observations are the same.

Models from ``tetris_dqn.py`` are not compatible, so all filenames are new.
"""
import argparse
import os
import sys

import cv2
import gymnasium as gym
import numpy as np
import torch as th
from gymnasium.spaces import Box
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.torch_layers import create_mlp
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.dqn.policies import DQNPolicy, QNetwork

# tetris_gymnasium and candidate_env.py are in the repository root, one folder up.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tetris_gymnasium.components.tetromino_queue import TetrominoQueue
from tetris_gymnasium.components.tetromino_randomizer import TrueRandomizer
from tetris_gymnasium.mappings.rewards import RewardsMapping
from tetris_gymnasium.wrappers.grouped import GroupedActionsObservations
from tetris_gymnasium.wrappers.observation import FeatureVectorObservation

N_ENVS = 8
TOTAL_TIMESTEPS = 250_000
# Default files and folders live next to this script, wherever it is run from.
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model_dqn2.zip")
VECNORM_PATH = os.path.join(HERE, "vecnormalize_dqn2.pkl")
BEST_DIR = os.path.join(HERE, "best_dqn2")
LOG_DIR = os.path.join(HERE, "eval_dqn2")
CHECKPOINT_DIR = os.path.join(HERE, "checkpoints_dqn2")


# ----------------------------------------------------------------------------
# Environment
# ----------------------------------------------------------------------------
class PlacementObservations(GroupedActionsObservations):
    """Grouped placements plus lines cleared, game-over flag and next pieces.

    With ``use_hold=True`` there are twice as many placements, and each one also
    reports the held piece. With ``show_queue=False`` the next pieces are left
    out, as in the models trained before they were added (shape (40, 22)).
    """

    def __init__(self, env, features, show_queue=True, **kwargs):
        super().__init__(env, observation_wrappers=[features], **kwargs)
        self.n_pieces = len(env.unwrapped.tetrominoes)
        self.show_queue = show_queue
        self.n_extra = 2
        if show_queue:
            self.n_extra += env.unwrapped.queue.size * self.n_pieces
        if self.use_hold:
            self.n_extra += env.unwrapped.holder.size * self.n_pieces
        n_rows, n_features = self.observation_space.shape
        self.observation_space = Box(
            low=0,
            high=self.observation_space.high.max(),
            shape=(n_rows, n_features + self.n_extra),
            dtype=np.float32,
        )

    def observation(self, observation):
        game = self.env.unwrapped
        features = self.observation_wrappers[0]
        self.legal_actions_mask = np.ones(self.action_space.n)
        rows = np.zeros(self.observation_space.shape, dtype=np.float32)
        if game.game_over:
            return rows  # episode finished, this observation is never acted on

        full_board = np.ones_like(observation["board"])
        no_mask = np.zeros_like(full_board)

        current = game.active_tetromino
        for hold, (piece, holder, queue) in enumerate(self.placement_options()):
            pieces = self.encode_pieces(queue, holder)
            game.active_tetromino = piece  # the features report this piece
            for column in range(game.width):
                for rotation in range(4):
                    if rotation > 0:
                        piece = game.rotate(piece)
                    x = column + game.padding - piece.matrix.shape[1] // 2
                    y = 0
                    while not game.collision(piece, x, y + 1):
                        y += 1

                    action = self.encode_action(column, rotation, hold)
                    board, lines, ends_game = full_board.copy(), 0, 0
                    if self.collision_with_frame(piece, x, y):
                        self.legal_actions_mask[action] = 0
                    elif game.collision(piece, x, y):
                        ends_game = 1
                    else:
                        board, lines = game.clear_filled_rows(
                            game.project_tetromino(piece, x, y)
                        )

                    rows[action, : -self.n_extra] = features.observation(
                        {"board": board, "active_tetromino_mask": no_mask}
                    )
                    rows[action, -self.n_extra :] = [lines, ends_game, *pieces]
                piece = game.rotate(piece)  # fourth rotation: back to the start
        game.active_tetromino = current
        return rows

    def encode_pieces(self, queue, holder):
        """One-hot the queue and, in hold mode, the held piece (empty = zeros)."""
        game = self.env.unwrapped
        n_queue = game.queue.size if self.show_queue else 0
        slots = n_queue + (game.holder.size if self.use_hold else 0)
        onehot = np.zeros((slots, self.n_pieces), dtype=np.float32)
        for slot, index in enumerate(queue[:n_queue]):
            onehot[slot, index] = 1
        if self.use_hold:
            offset = self.observation_wrappers[0].piece_id_offset
            for slot, piece in enumerate(holder, start=n_queue):
                onehot[slot, piece.id - offset] = 1
        return onehot.ravel()


def make_env(render_mode=None, use_hold=False, random_pieces=False, show_queue=True):
    """Tetris where each action is a (column, rotation) placement.

    ``use_hold=True`` adds the same placements again for the held piece.
    ``random_pieces=True`` draws each piece independently instead of from a bag.
    ``show_queue=False`` leaves the next pieces out of the observation, to run
    models trained before they were added.
    """
    base = gym.make(
        "tetris_gymnasium/Tetris",
        render_mode=render_mode,
        rewards_mapping=RewardsMapping(
            alife=1,
            clear_line=0,
            game_over=-20,
            invalid_action=-10,
            height=-1,
            covered=-8,
        ),
    )
    if random_pieces:
        # Set here because Tetris does not store a randomizer passed to it.
        game = base.unwrapped
        game.randomizer = TrueRandomizer(len(game.tetrominoes))
        game.queue = TetrominoQueue(game.randomizer)
    env = PlacementObservations(
        base,
        FeatureVectorObservation(base, report_piece=True),
        # Illegal placements are penalized, not blocked.
        terminate_on_illegal_action=False,
        use_hold=use_hold,
        show_queue=show_queue,
    )
    # TimeLimit on the outside so its counter is not bypassed.
    return gym.wrappers.TimeLimit(env, max_episode_steps=2000)


# ----------------------------------------------------------------------------
# Network
# ----------------------------------------------------------------------------
class SharedQNetwork(QNetwork):
    """Apply one small network to every placement: (40, 50) -> 40 Q-values."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        n_features = self.observation_space.shape[1]
        self.q_net = th.nn.Sequential(
            *create_mlp(n_features, 1, self.net_arch, self.activation_fn)
        )

    def forward(self, obs):
        return self.q_net(obs.float()).squeeze(-1)


class SharedDQNPolicy(DQNPolicy):
    """Standard DQN policy, with SharedQNetwork as online and target network."""

    def make_q_net(self):
        net_args = self._update_features_extractor(
            self.net_args, features_extractor=None
        )
        return SharedQNetwork(**net_args).to(self.device)


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
class QValueMonitor(BaseCallback):
    """Print Q-values on a fixed probe state, plus the current epsilon.

    ``spread`` (max Q - min Q) near zero means the network cannot tell the
    placements apart.
    """

    def __init__(self, probe_env_fn, every=10_000, verbose=1):
        super().__init__(verbose)
        self.probe_env_fn = probe_env_fn
        self.every = every
        self._next = every
        self._probe = None
        self._n_placements = None

    def _on_training_start(self):
        env = self.probe_env_fn()
        self._probe, _ = env.reset(seed=42)
        self._n_placements = env.unwrapped.width * 4
        env.close()

    def _on_step(self):
        if self.num_timesteps < self._next:
            return True
        self._next += self.every

        obs_tensor = self.model.policy.obs_to_tensor(self._probe)[0]
        with th.no_grad():
            q = self.model.q_net(obs_tensor).cpu().numpy().reshape(-1)
        argmax = int(q.argmax())
        hold, placement = divmod(argmax, self._n_placements)
        print(
            f"[probe] steps={self.num_timesteps:7d} "
            f"eps={self.model.exploration_rate:.3f} "
            f"Q max={q.max():.3f} mean={q.mean():.3f} "
            f"spread={q.max() - q.min():.3f} argmax={argmax} "
            f"(col={placement // 4}, rot={placement % 4}"
            f"{', hold' if hold else ''})"
        )
        return True


DQN_PARAMS = dict(
    learning_rate=3e-4,
    buffer_size=100_000,
    learning_starts=1_000,
    batch_size=128,
    gamma=0.99,
    # Collect 4 * N_ENVS transitions, then do N_ENVS gradient steps:
    # one update per 4 transitions, the classic DQN ratio.
    train_freq=4,
    gradient_steps=N_ENVS,
    target_update_interval=2_000,
    # Epsilon-greedy: decay from 1.0 to 0.05 over the first 30% of training.
    exploration_fraction=0.1,
    exploration_initial_eps=1.0,
    exploration_final_eps=0.05,
    # Size of the shared network that scores a single placement.
    policy_kwargs=dict(net_arch=[128, 128]),
    device="cpu",
    verbose=1,
)


def build_model(venv, **overrides):
    """Build a DQN with DQN_PARAMS, replacing any keys given in overrides."""
    return DQN(SharedDQNPolicy, venv, **{**DQN_PARAMS, **overrides})


def main():
    parser = argparse.ArgumentParser(description="Train a Tetris DQN agent.")
    parser.add_argument("--hold", action="store_true",
                        help="let the agent hold a piece (80 actions)")
    parser.add_argument("--random-pieces", action="store_true",
                        help="draw pieces at random instead of from a 7-piece bag")
    args = parser.parse_args()

    # Every combination of options uses the same files and folders.
    model_path = MODEL_PATH
    vecnorm_path = VECNORM_PATH

    def new_env(render_mode=None):
        return make_env(
            render_mode, use_hold=args.hold, random_pieces=args.random_pieces
        )

    venv = DummyVecEnv([lambda: Monitor(new_env()) for _ in range(N_ENVS)])
    # Resume only when both files exist, so a fresh model never starts with
    # reward statistics left over from an older run.
    if os.path.isfile(model_path) and os.path.isfile(vecnorm_path):
        print(f"Resuming from {model_path}")
        try:
            venv = VecNormalize.load(vecnorm_path, venv)
            model = DQN.load(model_path, env=venv)
        except ValueError as error:
            # Hold and normal runs share filenames, but their observations
            # differ, so one cannot resume from the other's files.
            sys.exit(
                f"Cannot resume from {model_path}: it was trained "
                f"{'without' if args.hold else 'with'} --hold ({error}).\n"
                f"Rename or move {model_path} and {vecnorm_path} to start a "
                "fresh model."
            )
    else:
        print("Training a fresh DQN model")
        venv = VecNormalize(venv, norm_obs=False, norm_reward=True, clip_reward=10.0)
        model = build_model(venv)

    # EvalCallback needs a VecNormalize too; norm_reward=False makes it report
    # the raw game reward.
    eval_env = VecNormalize(
        DummyVecEnv([lambda: Monitor(new_env())]),
        norm_obs=False,
        norm_reward=False,
        training=False,
    )

    callbacks = [
        QValueMonitor(new_env, every=10_000),
        # Callback frequencies count vec-env calls (N_ENVS timesteps each).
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
    model.save(model_path)
    venv.save(vecnorm_path)

    # Watch the final model play 5 games (greedy, no exploration).
    env = new_env(render_mode="human")
    for game in range(1, 6):
        observation, info = env.reset()
        done, total_reward, lines, steps = False, 0.0, 0, 0
        while not done:
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            total_reward += float(reward)
            lines += int(info["lines_cleared"])
            steps += 1
            env.render()
            cv2.waitKey(100)
        print(f"Game {game}: reward={total_reward:.1f} lines={lines} moves={steps}")


if __name__ == "__main__":
    main()
