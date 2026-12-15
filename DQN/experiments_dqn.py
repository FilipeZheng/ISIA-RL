"""Run DQN hyperparameter experiments on Tetris and save tables and graphs.

How to use
----------
1. Edit EXPERIMENTS below. ``sweep("gamma", [0.95, 0.99])`` creates one
   experiment per value, changing only that parameter from the defaults in
   ``tetris_dqn2.DQN_PARAMS``. For combinations, add a dict by hand.
2. Run:
       python experiments_dqn.py                       # everything
       python experiments_dqn.py --only gamma lr       # some groups only
       python experiments_dqn.py --plots-only          # rebuild tables/graphs
       python experiments_dqn.py --timesteps 20000 --seeds 0   # quick test
3. Results go to RESULTS_DIR:
       runs/<id>.json, runs/<id>.zip   one per (config, seed): metrics + model
       results_runs.csv                every run, one row each
       results_summary.csv / .md       mean and std across seeds per experiment
       summary_<group>.png             final performance per parameter value
       curves_<group>.png              learning curves per parameter value

Finished runs are cached by config + seed + budget, so an interrupted sweep
resumes where it stopped, and identical configs in two groups train once.

Metrics (final model, greedy policy, same fixed piece sequences for every run)
-------
* lines   : mean lines cleared per episode. The real Tetris objective, so it
            is the primary metric (tables are sorted by it).
* reward  : mean episode return of the environment reward (raw, not
            normalized). Depends on the reward shaping, so compare with care.
* steps   : mean placements per episode, i.e. how long the agent survives
            (capped by the 500-step TimeLimit).
Each is averaged over N_FINAL_EPISODES episodes, then mean and std are taken
across seeds. The std across seeds is what tells you if a difference is real.
"""
import argparse
import csv
import hashlib
import json
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from tetris_dqn2 import DQN_PARAMS, N_ENVS, build_model, make_env

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
# Next to this script, wherever it is run from.
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiments_dqn")
SEEDS = [0, 1, 2]
TIMESTEPS = 200_000          # training budget per run
N_FINAL_EPISODES = 20        # episodes for the final-model evaluation
CURVE_EVERY = 10_000         # timesteps between learning-curve points
CURVE_EPISODES = 5           # episodes per learning-curve point
SAVE_MODELS = True

# Parameters that configure the environment wrapper, not the DQN constructor.
ENV_KEYS = {"n_envs", "norm_reward"}
METRICS = [
    ("lines", "Lines cleared per episode"),
    ("reward", "Episode reward (raw)"),
    ("steps", "Placements per episode"),
]
# Categorical colors in fixed order (never cycled).
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600",
          "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK_2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def fmt(v):
    if isinstance(v, dict) and "net_arch" in v:
        return "x".join(str(n) for n in v["net_arch"])
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def sweep(param, values, group=None):
    """One experiment per value of ``param``, all else at the defaults."""
    group = group or param
    return [
        {"group": group, "name": f"{param}={fmt(v)}", "label": fmt(v),
         "params": {param: v}}
        for v in values
    ]


# ----------------------------------------------------------------------------
# Experiments: edit this list
# ----------------------------------------------------------------------------
EXPERIMENTS = [
    *sweep("learning_rate", [3e-5, 1e-4, 3e-4, 1e-3]),
    *sweep("exploration_fraction", [0.1, 0.3, 0.5]),
    *sweep("exploration_final_eps", [0.01, 0.05, 0.1]),
    *sweep("gamma", [0.95, 0.99, 0.995]),
    *sweep("target_update_interval", [500, 2_000, 10_000]),
    # Example of a combination, and of an environment-level parameter:
    # {"group": "combo", "name": "fast", "label": "lr3e-4+tui500",
    #  "params": {"learning_rate": 3e-4, "target_update_interval": 500}},
    # *sweep("norm_reward", [True, False]),
    # *sweep("policy_kwargs", [dict(net_arch=[64, 64]),
    #                          dict(net_arch=[256, 256])], group="net_arch"),
]


# ----------------------------------------------------------------------------
# Training and evaluation
# ----------------------------------------------------------------------------
def evaluate(model, n_episodes, base_seed):
    """Greedy rollouts on fixed seeds, so every model sees the same pieces."""
    env = make_env()
    rewards, lines, steps = [], [], []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=base_seed + i)
        done, ep_r, ep_l, ep_s = False, 0.0, 0, 0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, terminated, truncated, info = env.step(action)
            ep_r += float(r)
            ep_l += int(info.get("lines_cleared", 0))
            ep_s += 1
            done = terminated or truncated
        rewards.append(ep_r)
        lines.append(ep_l)
        steps.append(ep_s)
    env.close()
    return {
        "reward": float(np.mean(rewards)), "reward_std": float(np.std(rewards)),
        "lines": float(np.mean(lines)), "lines_std": float(np.std(lines)),
        "steps": float(np.mean(steps)), "steps_std": float(np.std(steps)),
    }


class CurveCallback(BaseCallback):
    """Evaluate the greedy policy every ``every`` timesteps."""

    def __init__(self, every, n_episodes):
        super().__init__(verbose=0)
        self.every, self.n_episodes = every, n_episodes
        self._next = every
        self.curve = []

    def _on_step(self):
        if self.num_timesteps >= self._next:
            self._next += self.every
            m = evaluate(self.model, self.n_episodes, base_seed=50_000)
            self.curve.append({"t": self.num_timesteps, **m})
        return True


def run_id(params, seed):
    key = json.dumps(
        # Full settings, so gamma=0.99 and learning_rate=1e-4 (both defaults)
        # are recognised as the same run.
        {"params": {**DQN_PARAMS, **params}, "seed": seed,
         "timesteps": TIMESTEPS, "n_final": N_FINAL_EPISODES},
        sort_keys=True, default=str,
    )
    return hashlib.md5(key.encode()).hexdigest()[:12]


def train_one(params, seed):
    env_params = {k: v for k, v in params.items() if k in ENV_KEYS}
    dqn_params = {k: v for k, v in params.items() if k not in ENV_KEYS}
    n_envs = env_params.get("n_envs", N_ENVS)
    if "n_envs" in env_params:
        dqn_params.setdefault("gradient_steps", n_envs)

    venv = DummyVecEnv([lambda: Monitor(make_env()) for _ in range(n_envs)])
    venv = VecNormalize(venv, norm_obs=False,
                        norm_reward=env_params.get("norm_reward", True),
                        clip_reward=10.0)
    model = build_model(venv, seed=seed, verbose=0, **dqn_params)

    curve = CurveCallback(CURVE_EVERY, CURVE_EPISODES)
    t0 = time.time()
    model.learn(total_timesteps=TIMESTEPS, callback=curve)
    train_time = time.time() - t0
    final = evaluate(model, N_FINAL_EPISODES, base_seed=10_000)
    venv.close()
    return model, final, curve.curve, train_time


def run_experiments(experiments):
    runs_dir = os.path.join(RESULTS_DIR, "runs")
    os.makedirs(runs_dir, exist_ok=True)
    jobs = [(e, s) for e in experiments for s in SEEDS]
    done_times = []
    for i, (exp, seed) in enumerate(jobs, 1):
        rid = run_id(exp["params"], seed)
        path = os.path.join(runs_dir, f"{rid}.json")
        tag = f"[{i}/{len(jobs)}] {exp['name']} seed={seed}"
        if os.path.isfile(path):
            print(f"{tag}: cached")
            continue

        eta = ""
        if done_times:
            left = np.mean(done_times) * (len(jobs) - i + 1)
            eta = f" (ETA for the rest ~{left / 60:.0f} min)"
        print(f"{tag}: training {TIMESTEPS} steps{eta}")
        t0 = time.time()
        model, final, curve, train_time = train_one(exp["params"], seed)
        done_times.append(time.time() - t0)
        print(f"    lines={final['lines']:.2f} reward={final['reward']:.1f} "
              f"steps={final['steps']:.1f} ({train_time / 60:.1f} min)")

        if SAVE_MODELS:
            model.save(os.path.join(runs_dir, f"{rid}.zip"))
        with open(path, "w") as f:
            json.dump({"id": rid, "params": exp["params"], "seed": seed,
                       "timesteps": TIMESTEPS, "train_time_s": train_time,
                       "final": final, "curve": curve}, f, indent=1,
                      default=str)


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------
def load_results(experiments):
    """Attach the saved runs to each experiment (missing seeds are skipped)."""
    out = []
    for exp in experiments:
        runs = []
        for seed in SEEDS:
            path = os.path.join(RESULTS_DIR, "runs",
                                f"{run_id(exp['params'], seed)}.json")
            if os.path.isfile(path):
                with open(path) as f:
                    runs.append(json.load(f))
        if runs:
            out.append({**exp, "runs": runs})
    return out


def summarize(res):
    row = {"group": res["group"], "experiment": res["name"],
           "n_seeds": len(res["runs"])}
    for m, _ in METRICS:
        vals = [r["final"][m] for r in res["runs"]]
        row[f"{m}_mean"] = float(np.mean(vals))
        row[f"{m}_std"] = float(np.std(vals))
    row["train_min"] = float(np.mean([r["train_time_s"] for r in res["runs"]])) / 60
    return row


def write_tables(results):
    runs_rows = []
    for res in results:
        for r in res["runs"]:
            runs_rows.append({
                "group": res["group"], "experiment": res["name"],
                "seed": r["seed"], "run_id": r["id"],
                **{m: r["final"][m] for m, _ in METRICS},
                "train_min": r["train_time_s"] / 60,
            })
    summary = [summarize(res) for res in results]

    for name, rows in [("results_runs.csv", runs_rows),
                       ("results_summary.csv", summary)]:
        with open(os.path.join(RESULTS_DIR, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    # Markdown: one table per group, best first by lines cleared.
    lines = [f"# DQN experiments\n",
             f"Budget {TIMESTEPS:,} timesteps per run; final model evaluated "
             f"greedily on {N_FINAL_EPISODES} fixed episodes. Values are "
             f"mean ± std across seeds {SEEDS}.\n"]
    for group in dict.fromkeys(r["group"] for r in summary):
        rows = sorted((r for r in summary if r["group"] == group),
                      key=lambda r: r["lines_mean"], reverse=True)
        lines += [f"\n## {group}\n",
                  "| experiment | lines | reward | steps | seeds | train min |",
                  "|---|---|---|---|---|---|"]
        for r in rows:
            lines.append(
                f"| {r['experiment']} "
                f"| {r['lines_mean']:.2f} ± {r['lines_std']:.2f} "
                f"| {r['reward_mean']:.1f} ± {r['reward_std']:.1f} "
                f"| {r['steps_mean']:.1f} ± {r['steps_std']:.1f} "
                f"| {r['n_seeds']} | {r['train_min']:.1f} |")
    with open(os.path.join(RESULTS_DIR, "results_summary.md"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------
# Graphs
# ----------------------------------------------------------------------------
def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_summary(group, results):
    """Small multiples: one panel per metric, one bar per parameter value."""
    labels = [r.get("label", r["name"]) for r in results]
    x = np.arange(len(results))
    fig, axes = plt.subplots(1, len(METRICS), figsize=(4 * len(METRICS), 3.6))
    for ax, (m, title) in zip(axes, METRICS):
        per_seed = [[run["final"][m] for run in r["runs"]] for r in results]
        means = [np.mean(v) for v in per_seed]
        stds = [np.std(v) for v in per_seed]
        ax.bar(x, means, width=0.55, color=COLORS[0], yerr=stds,
               error_kw=dict(ecolor=INK_2, elinewidth=1.2, capsize=3))
        for xi, vals in zip(x, per_seed):   # individual seeds as dots
            ax.scatter(np.full(len(vals), xi), vals, s=14, color=INK,
                       zorder=3, linewidths=0)
        ax.set_xticks(x, labels, rotation=30 if len(results) > 4 else 0)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        style(ax)
    fig.suptitle(f"Final model by {group}", color=INK, fontsize=12,
                 x=0.01, ha="left")
    fig.text(0.01, 0.01,
             f"Bars: mean over seeds; whiskers: std; dots: single seeds. "
             f"{TIMESTEPS:,} steps, {N_FINAL_EPISODES} eval episodes per run.",
             color=INK_2, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(os.path.join(RESULTS_DIR, f"summary_{group}.png"), dpi=150)
    plt.close(fig)


def plot_curves(group, results):
    """Learning curves: mean over seeds as a line, std as a band."""
    if len(results) > len(COLORS):
        print(f"  curves_{group}: only the first {len(COLORS)} values plotted")
        results = results[:len(COLORS)]
    panels = METRICS[:2]   # lines and reward
    fig, axes = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 3.8))
    for ax, (m, title) in zip(axes, panels):
        for color, r in zip(COLORS, results):
            curves = [run["curve"] for run in r["runs"] if run["curve"]]
            if not curves:
                continue
            n = min(len(c) for c in curves)
            t = [p["t"] for p in curves[0][:n]]
            vals = np.array([[p[m] for p in c[:n]] for c in curves])
            mean, std = vals.mean(0), vals.std(0)
            ax.plot(t, mean, color=color, linewidth=2,
                    label=r.get("label", r["name"]))
            ax.fill_between(t, mean - std, mean + std, color=color,
                            alpha=0.15, linewidth=0)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        ax.set_xlabel("Timesteps", color=INK_2, fontsize=9)
        style(ax)
    axes[0].legend(title=group, fontsize=8, title_fontsize=8, frameon=False)
    fig.suptitle(f"Learning curves by {group}", color=INK, fontsize=12,
                 x=0.01, ha="left")
    fig.text(0.01, 0.01,
             f"Greedy policy, {CURVE_EPISODES} episodes every {CURVE_EVERY:,} "
             f"steps. Line: mean over seeds; band: std.",
             color=INK_2, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(os.path.join(RESULTS_DIR, f"curves_{group}.png"), dpi=150)
    plt.close(fig)


def make_report(experiments):
    results = load_results(experiments)
    if not results:
        print("No finished runs to report yet.")
        return
    write_tables(results)
    for group in dict.fromkeys(r["group"] for r in results):
        group_res = [r for r in results if r["group"] == group]
        plot_summary(group, group_res)
        plot_curves(group, group_res)
    print(f"Tables and graphs written to {os.path.abspath(RESULTS_DIR)}")


def main():
    global TIMESTEPS, SEEDS
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--only", nargs="+", metavar="GROUP",
                   help="run only these experiment groups")
    p.add_argument("--plots-only", action="store_true",
                   help="skip training, rebuild tables/graphs from saved runs")
    p.add_argument("--timesteps", type=int, help=f"default {TIMESTEPS}")
    p.add_argument("--seeds", type=int, nargs="+", help=f"default {SEEDS}")
    args = p.parse_args()

    if args.timesteps:
        TIMESTEPS = args.timesteps
    if args.seeds:
        SEEDS = args.seeds
    experiments = EXPERIMENTS
    if args.only:
        experiments = [e for e in EXPERIMENTS if e["group"] in args.only]
        if not experiments:
            groups = sorted({e["group"] for e in EXPERIMENTS})
            p.error(f"no experiments in {args.only}; groups are {groups}")

    if not args.plots_only:
        run_experiments(experiments)
    make_report(experiments)


if __name__ == "__main__":
    main()
