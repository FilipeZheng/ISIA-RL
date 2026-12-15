"""Run next to original_a2c.py and train_a2c_v10_long.py in the A2C folder.
Default: reuse completed seed 42 baseline or wait for an active run.
--train-if-missing: start the baseline only if no matching run exists.
Only load trusted local project checkpoints.
"""
import argparse
import csv
import json
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / 'original_runs'
TARGETS = (800000, 1000000)
FIELDS = ['seed','actions','pieces','lines','reached_500','terminated','raw_return']

def read(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))

def write(path, rows):
    with path.open('w', newline='') as handle:
        out = csv.DictWriter(handle, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)

def baseline(args):
    def candidates():
        return sorted(p for p in RUNS.glob('seed42_1000000_*') if p.is_dir())
    if args.run:
        folder = args.run.resolve()
        if not folder.is_dir():
            raise SystemExit(f'Folder not found: {folder}')
    else:
        matches = candidates()
        if not matches and args.train_if_missing:
            print('Starting original A2C training and evaluation. V10 will run afterwards.',flush=True)
            subprocess.run([sys.executable,str(ROOT/'original_a2c.py')],check=True,cwd=ROOT)
            matches = candidates()
        if not matches:
            raise SystemExit('No seed 42 baseline found. If training has not started, use --train-if-missing.')
        folder = matches[-1]
    print('Original run:',folder,flush=True)
    deadline = time.monotonic()+args.wait_hours*3600
    marker = folder/'run.json'
    if not marker.exists():
        print('Waiting for the original run to finish. No second training run will be started.',flush=True)
    while not marker.exists():
        if time.monotonic() >= deadline:
            raise SystemExit('Run incomplete. Check the original training terminal and rerun after completion.')
        time.sleep(10)
    if not marker.stat().st_size:
        time.sleep(1)
    meta = json.loads(marker.read_text())
    if meta['seed']!=42 or meta['steps']!=1000000:
        raise SystemExit('Expected seed 42 and a 1M baseline.')
    return folder,meta

def load_baseline(folder,meta,target):
    records = read(folder/f'validation_{target}'/'games.csv')
    seeds = [int(g['seed']) for g in records]
    if seeds != list(range(meta['first_seed'],meta['first_seed']+meta['games'])):
        raise ValueError(f'Incomplete original evaluation at {target}')
    summary = next(x for x in read(folder/'summary.csv') if int(x['requested_steps'])==target)
    return records,int(summary['actual_steps'])

def make_env():
    from gymnasium.wrappers import TimeLimit
    if (ROOT/'train_a2c_v10_long.py').exists():
        from train_a2c_v10_long import make_env as create
    else:
        from train_a2c_v10 import make_env as create
    env = create()
    # Use the same 500 locked pieces cutoff as the original evaluation.
    # A rejected placement can consume a step without adding a piece.
    parent, layer = None, env
    while not isinstance(layer,TimeLimit):
        if not hasattr(layer,'env'):
            raise RuntimeError('Expected the project TimeLimit wrapper.')
        parent,layer = layer,layer.env
    if parent is None:
        env = layer.env
    else:
        parent.env = layer.env
    if tuple(env.observation_space.shape)!=(40,20):
        raise ValueError('Expected V10 candidate observations (40,20).')
    return env

def play(env,model,seed):
    obs,_ = env.reset(seed=seed)
    base = env.unwrapped
    p = base.padding
    pieces = lines = actions = 0
    raw = 0.0
    while pieces < 500:
        action,_ = model.predict(obs,deterministic=True)
        obs,reward,term,trunc,info = env.step(int(np.asarray(action).item()))
        actions += 1
        raw += float(reward)
        lines += int(info.get('lines_cleared',0))
        cells = int(np.count_nonzero(base.board[:-p,p:-p])) + base.width*lines
        if cells%4 or cells//4 not in (pieces,pieces+1):
            raise RuntimeError(f'Unexpected board count at seed {seed}, action {actions}.')
        pieces = cells//4
        if term or pieces==500:
            break
        if trunc or actions>=50000:
            raise RuntimeError(f'Unexpected cutoff or stalled game at seed {seed}.')
    return dict(zip(FIELDS,[seed,actions,pieces,lines,int(pieces==500),int(term),raw]))

def stats(agent,target,actual,games):
    def values(k):
        return [int(r[k]) for r in games]
    return dict(agent=agent,target_steps=target,actual_steps=actual,games=len(games),
                mean_lines=statistics.mean(values('lines')),sd_lines=statistics.pstdev(values('lines')),
                mean_pieces=statistics.mean(values('pieces')),reached_500=sum(values('reached_500')),
                mean_actions=statistics.mean(values('actions')))

def plot(out,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,2,figsize=(10,5))
    fig.subplots_adjust(left=.08,right=.98,top=.74,bottom=.18,wspace=.25)
    fig.suptitle('A2C on original and customised Tetris',fontsize=17,weight='bold',y=.97)
    for ax,(key,title) in zip(axes,[('mean_lines','Lines cleared per game'),('mean_pieces','Pieces placed per game')]):
        for i,(agent,color) in enumerate([('Original','#355c95'),('V10','#008574')]):
            vals = [r[key] for r in rows if r['agent']==agent]
            bars = ax.bar(np.arange(2)+(.18 if i else -.18),vals,width=.34,label=agent,color=color)
            ax.bar_label(bars,fmt='%.2f',padding=3)
        ax.set_xticks([0,1],['800k','1M'])
        ax.set_title(title,pad=10)
        ax.set_ylim(0,max(1,max(r[key] for r in rows)*1.2))
        ax.spines[['top','right']].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.91),ncol=2,frameon=False)
    fig.text(.5,.05,f"Training targets   |   {rows[0]['games']} matched seeds per comparison   |   500-piece evaluation cap",ha='center')
    fig.savefig(out/'comparison.png',dpi=200)
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-if-missing',action='store_true')
    parser.add_argument('--run',type=Path,help='Select a specific original run folder')
    parser.add_argument('--wait-hours',type=float,default=10)
    args = parser.parse_args()
    paths = {800000:ROOT/'checkpoints/v10/a2c_v10_800000_steps.zip',
             1000000:ROOT/'model_a2c_v10_1M.zip'}
    if not paths[1000000].exists():
        paths[1000000]=ROOT/'checkpoints/v10/a2c_v10_1000000_steps.zip'
    for path in paths.values():
        if not path.exists():
            raise SystemExit(f'Missing V10 model: {path}')
    folder,meta = baseline(args)
    from stable_baselines3 import A2C
    import torch
    torch.set_num_threads(1)
    out = ROOT / datetime.now().strftime('a2c_comparison_%Y%m%d_%H%M%S_%f')
    out.mkdir()
    print('Results:',out,flush=True)
    (out/'sources.txt').write_text('\n'.join(map(str,[folder,*paths.values()])))
    rows,paired = [],[]
    for target in TARGETS:
        original,actual = load_baseline(folder,meta,target)
        model = A2C.load(str(paths[target]),device='cpu')
        env = make_env()
        custom = []
        try:
            for g in original:
                c = play(env,model,int(g['seed']))
                custom.append(c)
                row = dict(target_steps=target,seed=c['seed'])
                for field in ('pieces','lines','reached_500','actions'):
                    row['original_'+field] = int(g[field])
                    row['v10_'+field] = c[field]
                row['extra_lines_v10'] = c['lines']-int(g['lines'])
                paired.append(row)
                if len(custom)%10==0:
                    print(f'V10 {target:,} | {len(custom)}/{len(original)} games',flush=True)
        finally:
            env.close()
        rows.extend([stats('Original',target,actual,original),stats('V10',target,model.num_timesteps,custom)])
        write(out/'comparison.csv',rows)
        write(out/'paired_games.csv',paired)
        for r in rows[-2:]:
            print(f"{r['agent']} {target:,} | lines {r['mean_lines']:.2f} | pieces {r['mean_pieces']:.2f} | reached 500 in {r['reached_500']}/{r['games']}",flush=True)
    try:
        plot(out,rows)
    except ImportError:
        print('Matplotlib unavailable. Both CSV files are complete.')
    print('Finished:',out)

if __name__=='__main__':
    main()
