"""Original Tetris-Gymnasium 0.3.1 A2C baseline. Run in the project's active venv."""
import argparse, csv, hashlib, json, subprocess, sys
from pathlib import Path
from datetime import datetime
import numpy as np

ROOT = Path(__file__).resolve().parent / "original_runs"
WHEEL = ROOT / "tetris_gymnasium-0.3.1-py3-none-any.whl"
SHA = "652ca1c7cf17415cde3cbe5631af9370d532ee235da63f6324f50f1045908692"

def load_original():
    ROOT.mkdir(exist_ok=True)
    if not WHEEL.exists():
        subprocess.run([sys.executable, "-m", "pip", "download", "--no-deps",
                        "--only-binary=:all:", "-d", str(ROOT), "tetris-gymnasium==0.3.1"], check=True)
    if hashlib.sha256(WHEEL.read_bytes()).hexdigest() != SHA:
        raise RuntimeError("Published wheel checksum mismatch. Stopping.")
    sys.path.insert(0, str(WHEEL))
    import tetris_gymnasium.envs as original
    if not Path(sys.modules[original.Tetris.__module__].__file__).is_relative_to(WHEEL):
        raise RuntimeError("Wrong Tetris package loaded. Run this script in a fresh Python process.")
    print("Original environment loaded from", WHEEL)
    return original.Tetris

def evaluate(model, env, folder, count, start):
    rows = []
    with (folder/'games.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['seed','actions','pieces','lines','reached_500','terminated','raw_return'])
        for seed in range(start, start+count):
            obs, _ = env.reset(seed=seed)
            base = env.unwrapped
            p = base.padding
            pieces = lines = actions = 0
            reward = 0.0
            while pieces < 500:
                action, _ = model.predict(obs, deterministic=True)
                obs, r, term, trunc, info = env.step(int(np.asarray(action).item()))
                actions += 1
                reward += float(r)
                lines += int(info['lines_cleared'])
                # Each locked piece contributes four cells. Cleared rows remove width cells each.
                occupied = np.count_nonzero(base.board[:-p,p:-p])
                total = occupied + base.width * lines
                if total % 4 or total//4 not in (pieces, pieces+1):
                    raise RuntimeError("Unexpected board counts, check environment version.")
                pieces = total // 4
                if term or trunc:
                    break
                if actions > 50000:
                    raise RuntimeError("Exceeded 50,000 actions. Check original gravity settings.")
            row = [seed,actions,pieces,lines,int(pieces==500),int(term),reward]
            writer.writerow(row)
            rows.append(row)
    a = np.asarray(rows)
    return dict(games=count,first_seed=start,mean_actions=a[:,1].mean(),mean_pieces=a[:,2].mean(),
                mean_lines=a[:,3].mean(),sd_lines=a[:,3].std(),reached_500=int(a[:,4].sum()),
                mean_raw_return=a[:,6].mean())

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--steps', type=int, default=1_000_000)
    parser.add_argument('--games', type=int, default=100)
    parser.add_argument('--first-seed', type=int, default=20000)
    args = parser.parse_args()
    if min(args.steps,args.games)<1 or min(args.seed,args.first_seed)<0:
        parser.error('Use positive counts and nonnegative seeds.')
    Tetris = load_original()
    import gymnasium as gym
    import stable_baselines3 as sb3
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from stable_baselines3.common.monitor import Monitor
    import torch
    torch.set_num_threads(1)
    def make():
        env = gym.make('tetris_gymnasium/Tetris')
        if type(env.unwrapped) is not Tetris or not isinstance(env.observation_space,gym.spaces.Dict):
            raise RuntimeError('Unexpected environment registration')
        return env
    folder = ROOT / f"seed{args.seed}_{args.steps}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    folder.mkdir()
    print('Output',folder,flush=True)
    test = make()
    print(test.action_space, test.observation_space, test.unwrapped.rewards)
    # Match the custom agent's training-side scaling. No environment reward edits.
    train = VecNormalize(DummyVecEnv([lambda: Monitor(make()) for _ in range(8)]),
                         norm_obs=False,norm_reward=True,clip_reward=10.,gamma=.997)
    try:
        model = sb3.A2C('MultiInputPolicy',train,learning_rate=.0007,n_steps=64,gamma=.997,
                        gae_lambda=.95,ent_coef=.05,vf_coef=.5,normalize_advantage=True,
                        device='cpu',seed=args.seed,verbose=1)
        with (folder/'summary.csv').open('w',newline='') as f:
            writer = None
            # Save after complete 512-transition updates, including the final model.
            for target in list(range(100000,args.steps,100000))+[args.steps]:
                if model.num_timesteps < target:
                    model.learn(total_timesteps=target-model.num_timesteps, reset_num_timesteps=False,log_interval=50)
                model.save(str(folder/f'model_{target}'))
                train.save(str(folder/f'normalization_{target}.pkl'))
                split = 'validation' if target == args.steps or target == 800000 else 'development'
                sub = folder / f'{split}_{target}'
                sub.mkdir()
                result = evaluate(model,test,sub,args.games if split=='validation' else min(20,args.games),
                                  args.first_seed if split=='validation' else 1000)
                data = dict(training_seed=args.seed,requested_steps=target,actual_steps=model.num_timesteps,
                            split=split,**result)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=data.keys())
                    writer.writeheader()
                writer.writerow(data)
                f.flush()
                print(data,flush=True)
        (folder/'run.json').write_text(json.dumps(dict(**vars(args),sb3=sb3.__version__,
            gymnasium=gym.__version__,torch=torch.__version__,tetris='0.3.1',wheel_sha256=SHA),indent=2))
        print('Finished',folder/'summary.csv')
    finally:
        test.close()
        train.close()

if __name__ == '__main__':
    main()
