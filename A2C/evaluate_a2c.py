"""Evaluate trusted local SB3 models without training. Paths are relative to this file's folder (A2C)."""
import argparse
import csv
from datetime import datetime
from importlib import import_module
from pathlib import Path
import numpy as np


def models(root, version):
    folder = root / "checkpoints" / version
    for step in range(100_000, 1_000_001, 100_000):
        yield folder / f"a2c_{version}_{step}_steps.zip"
    yield root / f"model_a2c_{version}_1M.zip"


def play(env, model, seed, stochastic):
    obs, _ = env.reset(seed=seed)
    steps = lines = illegal = empty = 0
    rng = np.random.default_rng(seed)
    while True:
        legal = np.asarray(env.get_wrapper_attr("legal_actions_mask"), dtype=bool)
        if not legal.any():
            raise RuntimeError(f"No legal moves at seed {seed}, step {steps}")
        if model is None:
            action = int(rng.choice(np.flatnonzero(legal)))
        else:
            pred, _ = model.predict(obs, deterministic=not stochastic)
            action = int(np.asarray(pred).item())
        illegal += int(not legal[action])
        empty += int(legal[action] and np.all(obs[action, :13] == 0))
        obs, _, terminated, truncated, info = env.step(action)
        lines += int(info.get("lines_cleared", 0))
        steps += 1
        if terminated or truncated:
            return steps, lines, illegal, empty


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--both", action="store_true", help="Also test stochastic actions")
    parser.add_argument("--final-only", action="store_true")
    args = parser.parse_args()
    if args.games < 1 or args.seed < 0:
        parser.error("Use positive games and a nonnegative starting seed.")
    from stable_baselines3 import A2C
    import torch
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parent
    jobs = []
    missing = []
    for version in ("v8", "v10"):
        paths = list(models(root, version))
        for path in (paths[-1:] if args.final_only else paths):
            if path.is_file():
                jobs.append((version, path))
            else:
                missing.append(path)
                print("Missing", path)
    if not jobs:
        raise SystemExit("No models found. Put this script alongside the training files and check filenames.")
    out = root / datetime.now().strftime("a2c_results_%Y%m%d_%H%M%S_%f")
    out.mkdir()
    print("Writing results to", out, flush=True)
    results = []
    failures = []
    with (out / "summary.csv").open("w", newline="") as summary, (out / "games.csv").open("w", newline="") as games:
        sw, gw = csv.writer(summary), csv.writer(games)
        sw.writerow(["version","model","mode","timesteps","games","mean_steps","mean_lines",
                     "mean_illegal","mean_empty","games_with_lines","total_lines","sd_steps","sd_lines"])
        gw.writerow(["version","model","mode","seed","steps","lines","illegal","empty"])
        for version, path in [(jobs[0][0], None)] + jobs:
            name = path.stem if path else "random"
            try:
                module = f"train_a2c_{version}"
                if (root / (module + "_long.py")).exists():
                    module += "_long"
                make_env = import_module(module).make_env
                model = A2C.load(str(path), device="cpu") if path else None
                for stochastic in ([False, True] if args.both and path else [False]):
                    mode = ("stochastic" if stochastic else "deterministic") if path else "random"
                    env = make_env()
                    rows = []
                    try:
                        for seed in range(args.seed, args.seed + args.games):
                            if stochastic:
                                torch.manual_seed(seed)
                            row = play(env, model, seed, stochastic)
                            rows.append(row)
                            gw.writerow([version if path else "baseline", name, mode, seed, *row])
                    finally:
                        env.close()
                    a = np.array(rows)
                    steps, lines, illegal, empty = a.mean(axis=0)
                    clears = int((a[:,1] > 0).sum())
                    sw.writerow([version if path else "baseline", name, mode, getattr(model,"num_timesteps",""),
                                 len(rows), steps, lines, illegal, empty, clears, a[:,1].sum(),
                                 *a[:,:2].std(axis=0)])
                    summary.flush()
                    games.flush()
                    print(f"{name} {mode} | steps {steps:.2f} | lines {lines:.2f} | games with clears {clears}/{len(rows)} | illegal {illegal:.2f} | empty {empty:.2f}", flush=True)
                    if path:
                        results.append((version, mode, lines, steps, name))
            except Exception as exc:
                failures.append(name)
                print(f"FAILED {name} {type(exc).__name__} {exc}", flush=True)
    for version, mode in sorted({r[:2] for r in results}):
        group = [r for r in results if r[:2] == (version, mode)]
        for label, key in [("lines",lambda r:r[2:4]), ("survival",lambda r:(r[3], r[2]))]:
            _, _, lines, steps, name = max(group, key=key)
            print(f"Best by {label} ({mode}) {name} | {lines:.2f} lines | {steps:.2f} steps")
    print("Results", out / "summary.csv")
    if missing or failures:
        raise SystemExit(f"Partial results. Missing {len(missing)}, failed {len(failures)}.")


if __name__ == "__main__":
    main()
