"""Train MaskablePPO with the A2C branch's per-candidate scorer.

The reward calculation is untouched. Observations and preprocessing match the
A2C v8/v10 branch (``candidate_env.make_env``), while illegal placements are
removed by MaskablePPO's action mask instead of being penalized.

Examples (run from ``MaskedPPO``):
    python train_maskable_ppo.py --steps 400000
    python train_maskable_ppo.py --steps 1000000 --resume
    python train_maskable_ppo.py --config maskable_ppo/random_search/best_config.json \\
        --steps 1000000 --out-dir maskable_ppo/tuned

``--steps`` is the total target, not an increment, so a resumed run continues
from the saved checkpoint until ``model.num_timesteps`` reaches that value.
"""
import argparse
import json
import os
import sys

import numpy as np
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

# tetris_gymnasium and candidate_env.py are in the repository root, one folder up.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))  # MaskedPPO folder: default paths start here
from candidate_env import make_env
from maskable_candidate_policy import MaskableCandidatePolicy

N_ENVS = 8
GAMMA = 0.997
TOTAL_TIMESTEPS = 1_000_000


def make_monitored_env():
    return Monitor(make_env())


def make_vec_env(n_envs=N_ENVS, dummy=False, normalize=True):
    env_fns = [make_monitored_env for _ in range(n_envs)]
    if dummy or n_envs <= 1:
        venv = DummyVecEnv(env_fns)
    else:
        venv = SubprocVecEnv(env_fns)
    if normalize:
        venv = VecNormalize(
            venv,
            norm_obs=False,
            norm_reward=True,
            clip_reward=10.0,
            gamma=GAMMA,
        )
    return venv


class EntropyAnneal(BaseCallback):
    """Linearly decay ``ent_coef`` from a high exploration value to a low one."""

    def __init__(self, start=0.05, end=0.01, horizon=400_000, verbose=0):
        super().__init__(verbose)
        self.start, self.end, self.horizon = start, end, horizon

    def _on_step(self):
        frac = min(1.0, self.num_timesteps / max(1, self.horizon))
        self.model.ent_coef = self.start + (self.end - self.start) * frac
        return True


class EntropyMonitor(BaseCallback):
    """Print the masked policy entropy on a fixed probe observation."""

    def __init__(self, probe_env_fn, every=20_000, verbose=1):
        super().__init__(verbose)
        self.probe_env_fn = probe_env_fn
        self.every = every
        self._next = every
        self._probe = None
        self._probe_mask = None

    def _on_training_start(self):
        env = self.probe_env_fn()
        self._probe, info = env.reset(seed=123)
        self._probe_mask = np.asarray(info["action_mask"], dtype=bool)
        env.close()

        # Align to the next interval boundary. Without this a resumed run
        # starts behind ``self._next`` and probes on every single step.
        self._next = ((self.num_timesteps // self.every) + 1) * self.every

    def _on_step(self):
        if self.num_timesteps < self._next:
            return True
        self._next = ((self.num_timesteps // self.every) + 1) * self.every

        vecnorm = self.model.get_vec_normalize_env()
        probe = self._probe[None]
        if vecnorm is not None and vecnorm.norm_obs:
            probe = vecnorm.normalize_obs(probe)
        obs_tensor = self.model.policy.obs_to_tensor(probe)[0]
        distribution = self.model.policy.get_distribution(
            obs_tensor, action_masks=self._probe_mask
        ).distribution
        probs = distribution.probs.detach().cpu().numpy().reshape(-1)
        entropy = float(-(probs * np.log(probs + 1e-12)).sum())
        print(
            f"[probe] steps={self.num_timesteps:7d} "
            f"H={entropy:.3f} (max ln(n)={np.log(len(probs)):.3f}) "
            f"legal={int(self._probe_mask.sum())}/{len(probs)} "
            f"max_p={float(probs.max()):.3f} argmax={int(probs.argmax())}"
        )
        return True


def build_model(venv, args):
    return MaskablePPO(
        MaskableCandidatePolicy,
        venv,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        learning_rate=args.learning_rate,
        gamma=GAMMA,
        gae_lambda=0.95,
        clip_range=0.2,
        target_kl=0.03,
        ent_coef=args.ent_start,
        vf_coef=0.5,
        max_grad_norm=0.5,
        normalize_advantage=True,
        policy_kwargs=dict(net_arch=dict(pi=[], vf=[64, 64])),
        device="cpu",
        seed=args.seed,
        verbose=1,
    )


def output_paths(tag, out_dir=None):
    if out_dir:
        root = out_dir
    else:
        suffix = f"_{tag}" if tag else ""
        root = os.path.join(HERE, f"maskable_ppo{suffix}")
    return {
        "root": root,
        "model": f"{root}/model_maskable_ppo.zip",
        "vecnorm": f"{root}/vecnormalize_maskable_ppo.pkl",
        "best": f"{root}/best",
        "log": f"{root}/eval",
        "checkpoints": f"{root}/checkpoints",
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=TOTAL_TIMESTEPS)
    parser.add_argument("--n-envs", type=int, default=N_ENVS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", default="", help="Suffix for output paths (smoke tests)")
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Explicit output directory (overrides --tag), e.g. maskable_ppo/tuned",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="JSON file with learning_rate, ent_start, ent_end, ent_horizon, n_steps, n_epochs",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dummy", action="store_true", help="Use DummyVecEnv (debugging)")
    parser.add_argument("--eval-every", type=int, default=50_000)
    parser.add_argument("--save-every", type=int, default=100_000)
    parser.add_argument("--probe-every", type=int, default=20_000)
    parser.add_argument("--ent-start", type=float, default=0.05)
    parser.add_argument("--ent-end", type=float, default=0.01)
    parser.add_argument("--ent-horizon", type=int, default=400_000)
    parser.add_argument("--n-steps", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-epochs", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    args = parser.parse_args()

    if args.config:
        with open(args.config, encoding="utf-8") as f:
            config = json.load(f)
        for key in (
            "learning_rate",
            "ent_start",
            "ent_end",
            "ent_horizon",
            "n_steps",
            "n_epochs",
        ):
            if key in config:
                setattr(args, key, config[key])
        print(f"Loaded hyperparameters from {args.config}")

    return args


def main():
    args = parse_args()
    paths = output_paths(args.tag, args.out_dir)
    os.makedirs(paths["root"], exist_ok=True)

    if args.resume and os.path.isfile(paths["model"]) and os.path.isfile(paths["vecnorm"]):
        print(f"Resuming from {paths['model']} / {paths['vecnorm']}")
        venv = VecNormalize.load(
            paths["vecnorm"], make_vec_env(args.n_envs, args.dummy, normalize=False)
        )
        model = MaskablePPO.load(
            paths["model"],
            env=venv,
            custom_objects={"MaskableCandidatePolicy": MaskableCandidatePolicy},
        )
        reset_num_timesteps = False
        # SB3 interprets ``total_timesteps`` as *additional* steps when
        # ``reset_num_timesteps=False``. Subtract the checkpoint's counter so
        # ``--steps`` always means the absolute target from the docstring.
        timesteps_to_train = max(0, args.steps - model.num_timesteps)
        print(
            f"Checkpoint is at {model.num_timesteps} steps; "
            f"training {timesteps_to_train} more to reach {args.steps}"
        )
    else:
        print("Starting a fresh masked candidate-scorer run")
        venv = make_vec_env(args.n_envs, args.dummy)
        model = build_model(venv, args)
        reset_num_timesteps = True
        timesteps_to_train = args.steps

    print(f"observation_space={venv.observation_space}")
    print(f"masking_supported={venv.has_attr('action_masks')}")

    eval_env = DummyVecEnv([make_monitored_env])
    eval_env = VecNormalize(
        eval_env, training=False, norm_obs=False, norm_reward=False, gamma=GAMMA
    )

    callbacks = [
        EntropyAnneal(
            start=args.ent_start,
            end=args.ent_end,
            horizon=args.ent_horizon,
        ),
        EntropyMonitor(make_env, every=args.probe_every),
        MaskableEvalCallback(
            eval_env,
            best_model_save_path=paths["best"],
            log_path=paths["log"],
            eval_freq=max(1, args.eval_every // args.n_envs),
            n_eval_episodes=10,
            deterministic=True,
            verbose=1,
        ),
        CheckpointCallback(
            save_freq=max(1, args.save_every // args.n_envs),
            save_path=paths["checkpoints"],
            name_prefix="maskable_ppo",
            save_vecnormalize=True,
        ),
    ]

    if timesteps_to_train > 0:
        model.learn(
            total_timesteps=timesteps_to_train,
            callback=callbacks,
            reset_num_timesteps=reset_num_timesteps,
        )
    else:
        print(f"Already at or past {args.steps} steps; skipping training")

    model.save(paths["model"])
    venv.save(paths["vecnorm"])
    print(f"Saved {paths['model']} and {paths['vecnorm']}")

    venv.close()
    eval_env.close()


if __name__ == "__main__":
    main()
