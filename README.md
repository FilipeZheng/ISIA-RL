# ISIA-RL: reinforcement learning for Tetris

Agents that learn to play Tetris with three reinforcement-learning algorithms,
**DQN**, **A2C** and **MaskablePPO**, all built with
[Stable-Baselines3](https://stable-baselines3.readthedocs.io/) on a modified copy
of [Tetris Gymnasium](https://github.com/Max-We/Tetris-Gymnasium).

Every algorithm plays the same game, with the same kind of action: pick one of
the 40 possible placements of the current piece (10 columns × 4 rotations), and
the piece is dropped straight down. Two shared tools can play and compare any
trained model from any of the three algorithms.

**Best model so far:** `DQN/model-v4_hold.zip`. On the same 20 games it beat the
best A2C and MaskablePPO models on every game (see [Results](#results)).

## Repository layout

```text
ISIA-RL/
├── README.md                 this file
├── play_model.py             play games with any model of the project
├── compare_models.py         compare any models on the same games and save the results
├── candidate_env.py          environment shared by A2C and MaskablePPO
├── tetris_gymnasium/         the project's modified Tetris Gymnasium (used by everything)
├── comparisons/              results of compare_models.py, one folder per run (<date>_<time>/)
│
├── DQN/
│   ├── tetris_dqn.py         first DQN: standard network over the whole observation
│   ├── tetris_dqn2.py        second DQN: one shared network scores each placement
│   ├── experiments_dqn.py    hyperparameter experiments for tetris_dqn2.py
│   ├── run_model.py          watch a DQN model play
│   ├── compare_models.py     compare DQN models (older, DQN-only version of the root compare_models.py)
│   ├── plot_eval.py          plot a training run's evaluation log
│   ├── model-v0.zip … model-v4_hold.zip, model-random.zip   trained models
│   ├── vecnormalize_dqn2.pkl reward-normalization statistics of the last tetris_dqn2.py run
│   ├── best_dqn/, best_dqn2/                  best model of each training run
│   ├── checkpoints_dqn/, checkpoints_dqn2/    periodic checkpoints
│   ├── eval_dqn/, eval_dqn2/                  evaluation logs and progress plots
│   ├── experiments_dqn/                       results of experiments_dqn.py
│   └── comparison_v1-v4/, comparison_v4-random_random-pieces/   saved DQN comparisons
│
├── A2C/
│   ├── train_a2c_v8_long.py, train_a2c_v10_long.py   train the two A2C versions
│   ├── candidate_policy.py   A2C policy that scores each placement with a shared network
│   ├── evaluate_a2c.py       evaluate the checkpoints without training
│   ├── validate_finalists.py longer validation of the best checkpoints
│   ├── run_experiments.py    endurance tests and seed comparisons
│   ├── original_a2c.py       baseline: A2C on the original, unmodified Tetris Gymnasium 0.3.1
│   ├── compare_a2c.py        compare v10 with that baseline
│   ├── watch_a2c.py          watch an A2C checkpoint play
│   ├── model_a2c_v8_1M.zip, model_a2c_v10_1M.zip   final models after 1M steps
│   ├── checkpoints/v8/, checkpoints/v10/          selected checkpoints
│   └── results/a2c/          CSV results of the A2C experiments
│
└── MaskedPPO/
    ├── README_maskable_ppo.md      detailed guide to the MaskablePPO setup
    ├── train_maskable_ppo.py       train MaskablePPO
    ├── maskable_candidate_policy.py  policy that scores each placement and uses the action mask
    ├── maskable_ppo_search.py      random search over hyperparameters
    ├── reevaluate_search.py        re-evaluate the search candidates with the current metrics
    ├── eval_metrics.py             fixed-seed evaluation with detailed metrics
    ├── watch_maskable_ppo.py       watch a MaskablePPO model play
    └── maskable_ppo/
        ├── baseline/          first full training run
        ├── random_search/     the 20 search configurations, their models and rankings
        ├── tuned/             training run with the best configuration from the search
        └── reward_per_piece/  training run selected by reward per piece
```

## Setup

The code was run with Python 3.13. Install the dependencies in a virtual environment:

```powershell
python -m venv .rl_venv
.rl_venv\Scripts\activate
pip install gymnasium stable-baselines3 sb3-contrib torch numpy opencv-python matplotlib
```

`sb3-contrib` is only needed for MaskablePPO.

**Do not install `tetris-gymnasium` from pip for this project.** The scripts use
the modified copy in `tetris_gymnasium/`. Every script puts the repository root
at the front of Python's import path, so the project's copy is used even if the
original package is installed. The one exception is `A2C/original_a2c.py`, which
deliberately runs the original package (see [A2C](#a2c)).

Every script can be run from any folder: default files and folders are found
relative to the script itself. Paths you type on the command line (`--model`,
`--out-dir`, …) are relative to the folder you are in.

## The game and the environment

All three algorithms use **grouped actions**: instead of moving the piece step by
step, the agent chooses one of 40 final placements (column, rotation) and the
piece is hard-dropped. For each placement, the environment computes the board
*as it would look after that placement* and describes it with features:

- the height of each of the 10 columns, the maximum height, the number of holes
  and the bumpiness (13 features);
- which piece is being placed (7-value one-hot).

So the observation is a table of 40 rows (one per placement) × 20 features, and
the agent only has to judge which resulting board is best. A placement that
does not fit on the board is illegal.

### Changes to Tetris Gymnasium

`tetris_gymnasium/` is version 0.3.1 with these changes:

| File | Change |
|---|---|
| `envs/tetris.py` | Reward shaping: a reward per piece placed, penalties for stack height and for newly covered empty cells, on top of the line-clear score. |
| `mappings/rewards.py` | Defaults for those rewards. Each algorithm sets its own values. |
| `wrappers/grouped.py` | Game-ending placements are shown as a full board instead of an empty one, which made them look like the best possible move. Adds `action_masks()` for MaskablePPO and an optional **hold** mode (80 actions). |
| `wrappers/observation.py` | Per-placement feature vectors with the piece one-hot, and a fix to the mask indexing. |

The **score** used to compare models is the game's own line-clear score: lines
cleared at once, squared, times the board width (10 / 40 / 90 / 160 for 1–4
lines). It does not depend on the training rewards, so it is comparable between
all models.

## DQN

Folder: [`DQN/`](DQN/)

| | `tetris_dqn.py` | `tetris_dqn2.py` |
|---|---|---|
| Network | Standard SB3 network over the flattened 40 × 20 observation (256 × 256) | One small network (128 × 128) that scores each placement separately, shared by all placements |
| Features per placement | 20 | 50: adds lines cleared, a game-over flag and the next 4 pieces |
| Options | none | `--hold` (hold a piece, 80 actions), `--random-pieces` (no 7-piece bag) |
| Training | 1M steps, games capped at 500 pieces | 300k steps, games capped at 2,000 pieces |

The shared network is the main improvement: what it learns about one placement
applies to all of them, and the same network works for 40 or 80 placements.

```powershell
cd DQN
python tetris_dqn2.py                       # train (resumes from model_dqn2.zip if it exists)
python tetris_dqn2.py --hold --random-pieces
python plot_eval.py eval_dqn2/evaluations_model4.npz
python run_model.py model-v4_hold.zip --games 5
python experiments_dqn.py                   # hyperparameter experiments
```

All `tetris_dqn2.py` runs write to the same files (`model_dqn2.zip`,
`best_dqn2/`, `eval_dqn2/`, `checkpoints_dqn2/`), so move or rename them before
starting a new run. A run stops with an error if the saved model was trained
with the other `--hold` setting.

**Trained models**, all from `tetris_dqn2.py` except v0:

| File | Version |
|---|---|
| `model-v0.zip` | `tetris_dqn.py`, saved after 40k steps (40 × 20). The same model as `best_dqn/best_model.zip` |
| `model-v1.zip`, `model-v2.zip` | before the next pieces were added to the observation (40 × 22) |
| `model-v3_queue.zip` | with the next 4 pieces (40 × 50) |
| `model-v4_hold.zip` | with hold (80 × 57) |
| `model-random.zip` | with hold, a later run trained with random pieces instead of bag |

## A2C

Folder: [`A2C/`](A2C/)

A2C with `CandidatePolicy`, which scores each placement with a shared network,
like `tetris_dqn2.py`. A2C has no action mask, so an illegal placement is
penalized instead of blocked. The features are scaled (the 13 board features are
divided by 20). The two versions differ only in their rewards:

| | v8 | v10 |
|---|---|---|
| Reward per piece placed | 1.0 | 1.5 |
| Game over / illegal placement / newly covered cell | −50 / −10 / −1 | −50 / −10 / −1 |

Both trained for 1M steps with 8 parallel games and seed 42.

```powershell
cd A2C
python train_a2c_v10_long.py                # train
python evaluate_a2c.py                      # evaluate all checkpoints
python watch_a2c.py v10 --seed 1000         # watch the 800k-step checkpoint play
python run_experiments.py                   # endurance tests
python compare_a2c.py                       # compare v10 with the original-package baseline
```

`original_a2c.py` trains the baseline on the **original** Tetris Gymnasium
0.3.1: it downloads the official wheel into `A2C/original_runs/` and checks
that it really runs that package, so the comparison is against the unmodified
environment. `compare_a2c.py` and `run_experiments.py` run it in a separate
process.

Results of the A2C experiments are in [`A2C/results/a2c/`](A2C/results/a2c/).

## MaskablePPO

Folder: [`MaskedPPO/`](MaskedPPO/). The full guide is in
[`MaskedPPO/README_maskable_ppo.md`](MaskedPPO/README_maskable_ppo.md).

MaskablePPO (from `sb3-contrib`) with the same environment and features as A2C,
but illegal placements are removed with the action mask instead of being
penalized, so they are never chosen. `MaskableCandidatePolicy` scores each
placement with a shared network (20 → 64 → 32 → 1).

```powershell
cd MaskedPPO
python train_maskable_ppo.py --steps 1000000
python maskable_ppo_search.py --configs 20 --timesteps 100000
python train_maskable_ppo.py --config maskable_ppo/random_search/best_config.json --steps 1000000 --out-dir maskable_ppo/tuned
python eval_metrics.py --candidate --model maskable_ppo/tuned/model_maskable_ppo.zip --vecnorm maskable_ppo/tuned/vecnormalize_maskable_ppo.pkl
python watch_maskable_ppo.py --seed 1000
```

**Best MaskablePPO model:** `maskable_ppo/baseline/best/best_model.zip`, the model
the evaluation callback kept during the baseline run (see [Results](#results)).
The `tuned` run is not the best despite its name: the search picked its
settings after only 100k steps, and its final model got worse after 150k steps.

## Playing and comparing any model

The two scripts at the root work with every model of the project. They read the
algorithm from the saved model and choose the environment whose observations
match it, so you only give the model file:

| Model | Environment used |
|---|---|
| `tetris_dqn.py` models | `tetris_dqn.py` |
| `tetris_dqn2.py` models | `tetris_dqn2.py`, with hold or without the next pieces when the model needs it |
| A2C | `train_a2c_v10_long.py`, or `train_a2c_v8_long.py` if the file name says v8 |
| MaskablePPO | `candidate_env.py`, with the action mask passed on every move |

Every model plays the same seeded games with the same pieces, and the same move
limit (`--max-moves`, default 2,000) replaces each environment's own time limit.

### `play_model.py`

```powershell
python play_model.py --list                          # every model in the project
python play_model.py DQN/model-v4_hold.zip --games 3
python play_model.py A2C/model_a2c_v10_1M.zip --seed 1 --random-pieces
python play_model.py MaskedPPO/maskable_ppo/baseline/best/best_model.zip --no-render
```

Without a model path it opens a file dialog. `--delay` sets the milliseconds
between moves, `--no-render` plays without a window and only prints the results.

### `compare_models.py`

The root `compare_models.py` works with every algorithm. Don't confuse it with
`DQN/compare_models.py`, the older DQN-only version.

```powershell
python compare_models.py DQN/model-v4_hold.zip A2C/checkpoints/v10/a2c_v10_800000_steps.zip MaskedPPO/maskable_ppo/baseline/best/best_model.zip
python compare_models.py a.zip b.zip --names "DQN v4" "A2C v10" --games 30 --random-pieces
```

Any number of models, 20 games each by default. Give `--names` when two models
have the same file name (for example two `best/best_model.zip`), so the labels
in the results are easy to tell apart. Each run is saved in
`comparisons/<date_time>/` (or in `--out`):

| File | Contents |
|---|---|
| `games.csv` | One row per model and game |
| `summary.csv` | Mean and standard deviation per model, with its algorithm and environment |
| `settings.json` | The models, seeds and options used |

Metrics per game: **score**, lines cleared, pieces placed, lines per piece,
single/double/triple/four-line clears, mean holes, mean stack height, illegal
moves and the training reward. Masked models (MaskablePPO) never make illegal
moves; DQN and A2C can, and an illegal move costs a move without placing a piece.
The training reward is only comparable between models trained with the same
reward settings.

## Results

All the comparisons below use the 7-piece bag, 20 games per model with seeds
1–20 (so every model gets the same pieces) and at most 2,000 moves per game. "p"
is a paired Wilcoxon test on the scores of the same seeds: below 0.05, the
difference is very unlikely to be luck.

### Best model of each algorithm

From [`comparisons/20261215_194934/`](comparisons/20261215_194934/):

| Model | Mean score | Median score | Reached 2,000 pieces | Lines per clear | Four-line share | Holes | Stack height |
|---|---|---|---|---|---|---|---|
| **DQN** `DQN/model-v4_hold.zip` | **26,954** ± 707 | **26,855** | 100% | **2.81** | **46.7%** | 0.55 | 8.9 |
| MaskablePPO `MaskedPPO/maskable_ppo/baseline/best/best_model.zip` | 17,846 ± 4,707 | 19,460 | 85% | 1.86 | 13.1% | 1.61 | 8.1 |
| A2C `A2C/checkpoints/v10/a2c_v10_800000_steps.zip` | 10,900 ± 295 | 10,860 | 100% | 1.19 | 0.3% | **0.30** | **3.8** |

- **DQN v4 is the best model:** the highest score on all 20 games, and every
  difference is clear (p < 0.001 against both others). It clears about as many
  lines as A2C (795 vs 798), but almost half of its clears are four lines at
  once, which score 16 times more than a single.
- **A2C plays the safest game:** it never lost a game, and it keeps the lowest
  stack and the fewest holes, but nearly all its clears are singles, so it
  scores the least.
- **MaskablePPO is in between:** more big clears than A2C, but it lost 3 games
  before 2,000 pieces.

DQN v4 also has two advantages built into its design: it can hold a piece and it
sees the next 4 pieces, while the A2C and MaskablePPO models only see the
current piece. This comparison measures each agent with its own abilities, not
the algorithms under identical conditions.

### MaskablePPO runs

From [`comparisons/20261215_191659/`](comparisons/20261215_191659/):

| Model | Mean score | Median score | Top score on | Reached 2,000 pieces | Four-line share | Holes |
|---|---|---|---|---|---|---|
| **`baseline/best/best_model.zip`** | **17,846** ± 4,707 | **19,460** | **17 of 20 games** | 85% | **13.1%** | 1.61 |
| `reward_per_piece/best/best_model.zip` | 15,150 ± 4,536 | 16,915 | 3 of 20 | 85% | 6.3% | 0.54 |
| `reward_per_piece/model_maskable_ppo.zip` | 14,688 ± 3,863 | 16,110 | 0 of 20 | 80% | 4.4% | 0.61 |
| `baseline/model_maskable_ppo.zip` | 13,128 ± 5,859 | 16,375 | 0 of 20 | 65% | 6.3% | 0.71 |

The baseline's best model beats each of the others (p = 0.030, 0.002 and
0.001). It plays riskier, with more holes and a taller stack, to set up bigger
clears. In both runs, the model kept by the evaluation callback beats the last
model of training. In that run's CSV files, the two `best/best_model` entries are
told apart by `[1]` and `[3]`; the `file` column in `summary.csv` says which is which.

### DQN versions

From [`DQN/comparison_v1-v4/`](DQN/comparison_v1-v4/):

| Model | Mean score | Reached 2,000 pieces | Holes | Four-line share |
|---|---|---|---|---|
| v4 (hold) | 26,954 ± 707 | 100% | 0.5 | 47% |
| v3 (next pieces) | 21,070 ± 4,232 | 85% | 2.5 | 19% |
| v2 | 19,732 ± 1,314 | 95% | 1.2 | 11% |
| v1 | 15,064 ± 7,866 | 45% | 4.4 | 20% |

Each addition paid off: the next pieces (v3) and then hold (v4). This
comparison was made with the older `DQN/compare_models.py`, which counts every
move as a piece placed. For v4 that makes no difference: the root
`compare_models.py` gave exactly the same numbers, with no illegal moves. v1–v3
were not re-run.

v0 (`tetris_dqn.py`) was not part of this comparison. In short tests it cleared
no lines and lost within about 15 pieces, choosing many illegal placements: it
had not learned to play. v1 differs from it in several ways at once (the shared
network, two extra features, and 400k training steps instead of 40k), so the
gap can't be put down to any one of them.

### Other results

- A2C experiments, with their own settings (for example 10,000-step endurance
  games): [`A2C/results/a2c/`](A2C/results/a2c/).
- MaskablePPO metrics from `eval_metrics.py`: each run's `metrics/` folder, and
  the random search in `MaskedPPO/maskable_ppo/random_search/results.csv`. Those
  games stop at 500 pieces, where most models never lose, so they separate the
  models less well than the comparisons above.
