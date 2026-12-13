# Masked PPO

A compact guide to the masked candidate-scorer PPO setup. The reward mapping is
not changed by any of these files.

## Files

| File | Purpose |
|---|---|
| `candidate_env.py` | Builds the grouped-action Tetris environment and applies the fixed observation scaling. |
| `maskable_candidate_policy.py` | `MaskableCandidatePolicy`: scores each hard-drop candidate with a shared MLP. |
| `train_maskable_ppo.py` | Trains `MaskablePPO`, saves checkpoints, evaluates, and logs entropy. |
| `eval_metrics.py` | Fixed-seed evaluation: lines/piece, column usage, board quality, fatal picks. |
| `watch_maskable_ppo.py` | Renders a checkpoint in an OpenCV window. |
| `tetris_gymnasium/wrappers/grouped.py` | Exposes `action_masks()` and encodes game-over candidates as full boards. |
| `tetris_gymnasium/wrappers/observation.py` | Builds the per-candidate feature vectors and fixes the `uint8` mask indexing. |

## How it works

- **Actions:** one action = `(column, rotation)`, giving `10 * 4 = 40` hard-drop
  placements. The piece is dropped immediately.
- **Observation:** shape `(40, 20)`. Each row describes one candidate afterstate:
  10 column heights, max height, holes, bumpiness, and a 7-dim piece one-hot.
- **Masking:** `GroupedActionsObservations` exposes a boolean legal-action mask.
  `MaskablePPO` removes masked actions from the distribution, so illegal
  placements are never sampled and are not penalized.
- **Policy:** the 40 candidate rows share one scorer
  (`20 -> 64 -> 32 -> 1`). The resulting 40 scores are the action logits, which
  lets the model generalise across columns/rotations. A separate `[64, 64]`
  value head estimates the state value.
- **Preprocessing:** `NormalizeFeatures` divides the first 13 features by 20 and
  leaves the 7 one-hot entries unchanged. `VecNormalize` is used with
  `norm_obs=False` and `norm_reward=True` during training only.
- **Rewards:** unchanged. Game-over candidates are encoded as full boards so
  they no longer look like perfect empty boards.

Default training setup: 8 `SubprocVecEnv` workers, `n_steps=128`,
`batch_size=256`, 4 epochs, `lr=3e-4`, `gamma=0.997`, GAE `0.95`, clip `0.2`,
entropy coefficient annealed `0.05 -> 0.01` over 400k steps, 500-step episodes.

## Artifacts layout

All generated masked-PPO artifacts live under `maskable_ppo/`:

```text
maskable_ppo/
  model_maskable_ppo.zip
  vecnormalize_maskable_ppo.pkl
  best/best_model.zip
  checkpoints/
  eval/evaluations.npz
  metrics/*.json
  logs/*.log
```

Use `--tag smoke` to write to `maskable_ppo_smoke/` instead, so test runs do not
mix with the real model.

## Running

### Train from scratch

``` 
python train_maskable_ppo.py --steps 400000
```

### Resume to an absolute target

`--steps` is the **total** target, not an additional amount. For example, to
continue the saved model until it reaches 1M steps:

``` 
python train_maskable_ppo.py --steps 1000000 --resume
```

`--resume` reads `maskable_ppo/model_maskable_ppo.zip` and
`maskable_ppo/vecnormalize_maskable_ppo.pkl`. To resume from a specific
checkpoint, copy that checkpoint's `.zip`/`.pkl` pair to those two filenames
first.

Useful flags:

| Flag | Meaning |
|---|---|
| `--n-envs 8` | Number of parallel environments. |
| `--dummy` | Use `DummyVecEnv` instead of processes (debugging). |
| `--tag smoke` | Suffix all outputs with `_smoke`. |
| `--eval-every 50000` | Evaluation interval in timesteps. |
| `--save-every 100000` | Checkpoint interval in timesteps. |
| `--probe-every 20000` | Entropy-probe interval in timesteps. |
| `--seed 42` | Training seed. |

### Evaluate

The `--candidate` flag is required for maskable PPO models because it selects the
`NormalizeFeatures` environment.

``` 
python eval_metrics.py --candidate `
  --model maskable_ppo/model_maskable_ppo.zip `
  --vecnorm maskable_ppo/vecnormalize_maskable_ppo.pkl `
  --episodes 20 --seed0 1000 `
  --json maskable_ppo/metrics/maskable_ppo_metrics_1M.json
```

Evaluate a checkpoint:

``` 
python eval_metrics.py --candidate `
  --model maskable_ppo/checkpoints/maskable_ppo_500384_steps.zip `
  --vecnorm maskable_ppo/checkpoints/maskable_ppo_vecnormalize_500384_steps.pkl `
  --episodes 20
```

Key columns: `lines_per_piece`, `lines_per_episode`, `pieces_per_episode`,
`column_entropy` (maximum is `ln(10) = 2.303`), `columns_used`,
`fatal_pick_rate`, and mean height/holes/bumpiness. Selection should use these
metrics rather than the shaped training reward.

### Watch

``` 
python watch_maskable_ppo.py --seed 1000 --delay 100
```

Watch a checkpoint with a longer episode limit:

``` 
python watch_maskable_ppo.py `
  --model maskable_ppo/checkpoints/maskable_ppo_500384_steps.zip `
  --vecnorm maskable_ppo/checkpoints/maskable_ppo_vecnormalize_500384_steps.pkl `
  --max-steps 5000 --delay 80
```

Controls: `q`/`Esc` quit, `space` pause, `n` single-step while paused,
`+`/`-` change speed. `--stochastic` samples instead of taking the greedy
action; `--no-vecnorm` skips loading the statistics (safe because
`norm_obs=False`).

## Outputs

| Path | Contents |
|---|---|
| `maskable_ppo/model_maskable_ppo.zip` | Final trained model. |
| `maskable_ppo/vecnormalize_maskable_ppo.pkl` | Matching VecNormalize statistics. |
| `maskable_ppo/checkpoints/` | Periodic models and matching VecNormalize files. |
| `maskable_ppo/best/best_model.zip` | Best model according to the eval callback. |
| `maskable_ppo/eval/evaluations.npz` | Eval timesteps, rewards, and episode lengths. |
| `maskable_ppo/metrics/` | JSON files written by `eval_metrics.py --json`. |
| `maskable_ppo/logs/` | Optional redirected training logs. |

Training logs are the console output; redirect them into the artifacts folder
if you want a file:

``` 
python train_maskable_ppo.py --steps 400000 *> maskable_ppo/logs/train_maskable_ppo.log
```

## Troubleshooting

- `ModuleNotFoundError: tetris_gymnasium` — run from `ISIA-RL` or add it to
  `PYTHONPATH`. The local package is used; it is not installed in the venv.
- `Environment does not support action masking` — the environment is missing
  `action_masks()`, usually because an old `grouped.py` is being imported.
- A checkpoint without its matching VecNormalize file can still run because
  observations are not normalized by `VecNormalize`, but keep the pair together
  for reproducibility.
