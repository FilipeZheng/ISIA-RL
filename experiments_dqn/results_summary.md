# DQN experiments

Budget 200,000 timesteps per run; final model evaluated greedily on 20 fixed episodes. Values are mean ± std across seeds [1, 2, 3].


## learning_rate

| experiment | lines | reward | steps | seeds | train min |
|---|---|---|---|---|---|
| learning_rate=0.0001 | 184.18 ± 4.30 | 4611.4 ± 532.8 | 474.1 ± 9.8 | 3 | 23.9 |
| learning_rate=0.001 | 183.37 ± 7.33 | 4958.2 ± 338.4 | 475.6 ± 17.4 | 3 | 23.5 |
| learning_rate=0.0003 | 180.88 ± 8.97 | 4755.0 ± 446.2 | 469.8 ± 20.3 | 3 | 23.5 |
| learning_rate=3e-05 | 129.70 ± 91.68 | 2494.2 ± 1843.0 | 338.4 ± 225.5 | 3 | 23.0 |

## exploration_fraction

| experiment | lines | reward | steps | seeds | train min |
|---|---|---|---|---|---|
| exploration_fraction=0.5 | 187.82 ± 10.85 | 4084.3 ± 459.0 | 481.3 ± 25.7 | 3 | 23.3 |
| exploration_fraction=0.3 | 184.18 ± 4.30 | 4611.4 ± 532.8 | 474.1 ± 9.8 | 3 | 23.9 |
| exploration_fraction=0.1 | 180.90 ± 15.73 | 5033.1 ± 502.0 | 469.6 ± 35.3 | 3 | 24.8 |

## exploration_final_eps

| experiment | lines | reward | steps | seeds | train min |
|---|---|---|---|---|---|
| exploration_final_eps=0.1 | 190.55 ± 3.43 | 4424.6 ± 251.4 | 490.8 ± 7.3 | 3 | 23.3 |
| exploration_final_eps=0.05 | 184.18 ± 4.30 | 4611.4 ± 532.8 | 474.1 ± 9.8 | 3 | 23.9 |
| exploration_final_eps=0.01 | 182.07 ± 10.33 | 4412.0 ± 161.2 | 471.6 ± 20.1 | 3 | 24.0 |

## gamma

| experiment | lines | reward | steps | seeds | train min |
|---|---|---|---|---|---|
| gamma=0.995 | 192.70 ± 3.15 | 4247.7 ± 475.6 | 494.1 ± 5.2 | 3 | 23.7 |
| gamma=0.99 | 184.18 ± 4.30 | 4611.4 ± 532.8 | 474.1 ± 9.8 | 3 | 23.9 |
| gamma=0.95 | 177.18 ± 19.70 | 4692.1 ± 39.3 | 460.4 ± 41.8 | 3 | 24.0 |

## target_update_interval

| experiment | lines | reward | steps | seeds | train min |
|---|---|---|---|---|---|
| target_update_interval=2000 | 184.18 ± 4.30 | 4611.4 ± 532.8 | 474.1 ± 9.8 | 3 | 23.9 |
| target_update_interval=10000 | 70.63 ± 39.14 | 1792.5 ± 1159.7 | 208.8 ± 98.5 | 3 | 22.1 |
| target_update_interval=500 | 0.00 ± 0.00 | -377.3 ± 6.7 | 19.7 ± 0.4 | 3 | 23.7 |
