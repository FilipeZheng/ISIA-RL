"""Run beside evaluate_a2c.py with the original project and trusted checkpoints."""
from datetime import datetime
import csv
from pathlib import Path
import numpy as np
from evaluate_a2c import play


def make_test_env(limit):
    from gymnasium.wrappers import TimeLimit
    try:
        from train_a2c_v8_long import make_env
    except ModuleNotFoundError as e:
        if e.name != 'train_a2c_v8_long':
            raise
        from train_a2c_v8 import make_env
    env = make_env()
    # Replace the existing cap, preserving the feature scaling and action wrapper.
    parent, layer = None, env
    while not isinstance(layer, TimeLimit):
        if not hasattr(layer, 'env'):
            env.close()
            raise RuntimeError('No TimeLimit found. Check the wrapper order.')
        parent, layer = layer, layer.env
    replacement = TimeLimit(layer.env, max_episode_steps=limit)
    if parent is None:
        return replacement
    parent.env = replacement
    return env


class Heuristic:
    def __init__(self, env):
        self.env = env

    def predict(self, obs, deterministic=True):
        legal = np.asarray(self.env.get_wrapper_attr('legal_actions_mask'), dtype=bool)
        scores = (-0.5 * obs[:, :10].sum(axis=1) - 5 * obs[:, 10]
                  - 10 * obs[:, 11] - obs[:, 12])
        scores[~legal] = -np.inf
        empty = np.all(obs[:, :13] == 0, axis=1)
        if np.any(legal & ~empty):
            scores[empty] = -np.inf
        return int(np.argmax(scores)), None


def main():
    from stable_baselines3 import A2C
    import torch
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parent
    agents = {name: A2C.load(str(root / 'checkpoints' / v / f'a2c_{v}_{n}_steps.zip'), device='cpu')
              for name,v,n in [('V8_700k','v8',700000),('V10_800k','v10',800000)]}
    folder = root / datetime.now().strftime('finalists_%Y%m%d_%H%M%S_%f')
    folder.mkdir()
    print(folder, flush=True)
    with (folder/'games.csv').open('w',newline='') as gf, (folder/'summary.csv').open('w',newline='') as sf:
        games, summary = csv.writer(gf), csv.writer(sf)
        games.writerow(['agent','limit','seed','steps','lines','illegal','empty'])
        summary.writerow(['agent','limit','games','reached_limit','mean_steps','mean_lines','mean_illegal','mean_empty'])
        for limit, start, count in [(500,20000,100),(2000,30000,50)]:
            for name in [*agents,'heuristic','random']:
                env = make_test_env(limit)
                model = Heuristic(env) if name=='heuristic' else agents.get(name)
                rows = []
                try:
                    for seed in range(start,start+count):
                        row = play(env,model,seed,False)
                        rows.append(row)
                        games.writerow([name,limit,seed,*row])
                        if len(rows)%10==0:
                            gf.flush()
                            print(f'{name} limit {limit} | {len(rows)}/{count}',flush=True)
                finally:
                    env.close()
                a = np.asarray(rows)
                means = a.mean(axis=0)
                reached = int((a[:,0]==limit).sum())
                summary.writerow([name,limit,count,reached,*means])
                sf.flush()
                print(f'{name} | reached {limit}: {reached}/{count} | steps {means[0]:.2f} | lines {means[1]:.2f} | illegal {means[2]:.2f}',flush=True)
                if limit>500 and max(a[:,0])==500:
                    print('Check for a second 500-step cap before interpreting these results.')
    print(folder/'summary.csv')


if __name__ == '__main__':
    main()
