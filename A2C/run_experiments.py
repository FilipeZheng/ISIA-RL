"""Paths are relative to this file's folder (A2C). Default: endurance only. Use all or seeds for fresh training."""
import argparse
import csv
from datetime import datetime
import importlib
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
LIMIT = 10_000
SEEDS = range(40_000, 40_020)
TARGETS = (800_000, 1_000_000)
AGENTS = {'V8_700k': 'checkpoints/v8/a2c_v8_700000_steps.zip',
          'V10_800k': 'checkpoints/v10/a2c_v10_800000_steps.zip'}

def save(path, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)

def factory(version):
    name = 'train_a2c_' + version
    if (ROOT / (name + '_long.py')).is_file():
        name += '_long'
    return importlib.import_module(name).make_env

def test_env(create, limit):
    from gymnasium.wrappers import TimeLimit
    env = create()
    parent, layer = None, env
    while not isinstance(layer, TimeLimit):
        if not hasattr(layer, 'env'):
            env.close()
            raise RuntimeError('Expected the outer project TimeLimit wrapper.')
        parent, layer = layer, layer.env
    replacement = TimeLimit(layer.env, max_episode_steps=limit)
    if parent is None:
        return replacement
    parent.env = replacement
    return env

def heuristic(obs, legal):
    score = -0.5*obs[:, :10].sum(axis=1)-5*obs[:, 10]-10*obs[:, 11]-obs[:, 12]
    score[~legal] = -np.inf
    empty = np.all(obs[:, :13] == 0, axis=1)
    if np.any(legal & ~empty):
        score[empty] = -np.inf
    return int(np.argmax(score))

def game(env, agent, model, seed):
    obs, _ = env.reset(seed=seed)
    clears = [0]*5
    score = illegal = empty = 0
    for step in range(1, LIMIT+1):
        legal = np.asarray(env.get_wrapper_attr('legal_actions_mask'),dtype=bool)
        if not legal.any():
            raise RuntimeError(f'No legal moves at {agent} seed {seed}, step {step}')
        if model is None:
            action = heuristic(obs, legal)
        else:
            pred, _ = model.predict(obs, deterministic=True)
            action = int(np.asarray(pred).item())
        illegal += int(not legal[action])
        empty += int(legal[action] and np.all(obs[action,:13]==0))
        obs, _, term, trunc, info = env.step(action)
        n = int(info.get('lines_cleared',0))
        if not 0 <= n <= 4:
            raise ValueError(f'Unexpected line count {n}')
        clears[n] += 1
        score += int(env.unwrapped.score(n))
        if trunc and not term and step < LIMIT:
            raise RuntimeError(f'Unexpected truncation at step {step}. Check inner episode limits.')
        if term or trunc:
            break
        if step%2500==0:
            print(f'  {agent} seed {seed} | {step:,} steps',flush=True)
    lines = sum(i*n for i,n in enumerate(clears))
    return dict(agent=agent,seed=seed,steps=step,reached_limit=int(step==LIMIT),
                terminated=int(term),truncated=int(trunc),lines=lines,score=score,
                singles=clears[1],doubles=clears[2],triples=clears[3],quads=clears[4],
                illegal=illegal,empty=empty)

def summarize(rows):
    results=[]
    for name in dict.fromkeys(r['agent'] for r in rows):
        group=[r for r in rows if r['agent']==name]
        means={'mean_'+k:round(float(np.mean([r[k] for r in group])),3)
               for k in ('steps','lines','score','singles','doubles','triples','quads','illegal','empty')}
        results.append(dict(agent=name,games=len(group),reached_limit=sum(r['reached_limit'] for r in group),
                            game_overs=sum(r['terminated'] for r in group),**means))
    return results

def endurance(out):
    from stable_baselines3 import A2C
    agents={name:A2C.load(str(ROOT/file),device='cpu') for name,file in AGENTS.items()}
    agents['Heuristic']=None
    # Same grouped environment for all three agents, as in validate_finalists.py.
    create=factory('v8')
    rows=[]
    start=time.monotonic()
    for seed in SEEDS:
        for name,model in agents.items():
            env=test_env(create,LIMIT)
            try:
                row=game(env,name,model,seed)
            finally:
                env.close()
            rows.append(row)
            save(out/'endurance_games.csv',rows)
            save(out/'endurance_summary.csv',summarize(rows))
            print(f"[{len(rows)}/{len(SEEDS)*len(agents)}] {name} | seed {seed} | {row['steps']} steps | "
                  f"{row['lines']} lines | score {row['score']} | {row['quads']} quads | "
                  f"{(time.monotonic()-start)/60:.1f} min elapsed",flush=True)
    print('Endurance complete:',out/'endurance_summary.csv',flush=True)

def original(seed):
    runs=ROOT/'original_runs'
    before=set(runs.glob(f'seed{seed}_1000000_*'))
    subprocess.run([sys.executable,'-u',str(ROOT/'original_a2c.py'),'--seed',str(seed),
                    '--games','100','--first-seed','20000'],cwd=ROOT,check=True)
    created=set(runs.glob(f'seed{seed}_1000000_*'))-before
    if len(created)!=1:
        raise RuntimeError('Could not identify unique original run. Check original_runs.')
    directory=created.pop()
    with (directory/'summary.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if int(r['requested_steps']) in TARGETS]
    if len(rows)!=2:
        raise RuntimeError('Expected 800k and 1M results from original_a2c.py.')
    return directory, rows

def custom(seed,folder):
    from stable_baselines3 import A2C
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from candidate_policy import CandidatePolicy
    from original_a2c import evaluate  # Only the piece counter. Never call load_original here.
    create=factory('v10')
    folder.mkdir()
    train=VecNormalize(DummyVecEnv([lambda:Monitor(create()) for _ in range(8)]),
                       norm_obs=False,norm_reward=True,clip_reward=10.,gamma=.997)
    test=test_env(create,50001)
    rows=[]
    try:
        rewards=test.unwrapped.rewards
        for key,value in dict(alife=1.5,covered=-1,height=-.5,game_over=-50,invalid_action=-10,clear_line=10).items():
            if getattr(rewards,key,None)!=value:
                raise ValueError(f'Expected V10 {key}={value}, found {rewards}. Check the V10 environment.')
        model=A2C(CandidatePolicy,train,policy_kwargs={'net_arch':dict(pi=[],vf=[64,64])},
                  learning_rate=.0007,n_steps=64,gamma=.997,gae_lambda=.95,ent_coef=.05,
                  vf_coef=.5,normalize_advantage=True,device='cpu',seed=seed,verbose=1)
        for target in TARGETS:
            model.learn(total_timesteps=target-model.num_timesteps,reset_num_timesteps=False,log_interval=100)
            model.save(str(folder/f'model_{target}'))
            train.save(str(folder/f'normalization_{target}.pkl'))
            sub=folder/f'validation_{target}'
            sub.mkdir()
            result=evaluate(model,test,sub,100,20000)
            rows.append(dict(training_seed=seed,requested_steps=target,actual_steps=model.num_timesteps,
                             split='validation',**result))
            save(folder/'summary.csv',rows)
            print('V10',rows[-1],flush=True)
    finally:
        test.close()
        train.close()
    return rows

def training(out):
    results=[]
    for seed in (43,44):
        print('Fresh original training',seed,flush=True)
        path,rows=original(seed)
        results.extend(dict(agent='Original',source=str(path),**r) for r in rows)
        save(out/'seed_comparison.csv',results)
        print('Fresh V10 training',seed,flush=True)
        path=out/f'v10_seed{seed}'
        rows=custom(seed,path)
        results.extend(dict(agent='V10',source=str(path),**r) for r in rows)
        save(out/'seed_comparison.csv',results)
    print('Seed comparison complete:',out/'seed_comparison.csv')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',nargs='?',choices=['endurance','seeds','all'],default='endurance')
    mode=parser.parse_args().mode
    required=list(AGENTS.values()) if mode!='seeds' else []
    if mode!='endurance':
        required+=['original_a2c.py','candidate_policy.py']
    for version in (['v8','v10'] if mode=='all' else ['v8' if mode=='endurance' else 'v10']):
        if not (ROOT/f'train_a2c_{version}_long.py').exists():
            required.append(f'train_a2c_{version}.py')
    missing=[f for f in required if not (ROOT/f).is_file()]
    if missing:
        parser.error('Missing files in ISIA-RL: '+', '.join(missing))
    import torch
    torch.set_num_threads(1)
    out=ROOT/datetime.now().strftime('experiments_%Y%m%d_%H%M%S_%f')
    out.mkdir()
    print('Results:',out,flush=True)
    if mode!='seeds':
        endurance(out)
    if mode!='endurance':
        training(out)
    print('Finished:',out,flush=True)

if __name__=='__main__':
    main()
