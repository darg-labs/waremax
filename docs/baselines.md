# Baselines

Reference results for the Waremax environments. The `-v1` scenarios are the
current benchmark; the `-v0` results are kept below for comparison and for
work that already reports them.
Every number on this page comes from a file in
[`crates/waremax-gym/python/results/`](../crates/waremax-gym/python/results).
The metric definitions are in [`environment.md`](environment.md#evaluation-kpis).
Why v1 exists, how its scenarios were chosen and what the rollout reference
is are in [`headroom.md`](headroom.md).

## v1 baselines

### Summary

Service level (%), mean ± 95% CI over 30 seeds (1000–1029). Gaps are paired
per-seed differences in points (mean ± 95% CI). MixedFleetTight30s-v1, the
hard band, was added later by a separate sweep stage
([`headroom.md`](headroom.md#a-hard-band-stage-3)) and benchmarked separately
([`baselines_v1_hard.csv`](../crates/waremax-gym/python/results/baselines_v1_hard.csv)):

| scenario | masked-random | best heuristic (auction) | rollout, causal | rollout, oracle | best heuristic − random | causal − best heuristic | oracle − best heuristic |
|---|---|---|---|---|---|---|---|
| MixedFleetUrgent-v1 | 81.5 ± 2.7 | 91.3 ± 2.5 | 95.5 ± 1.4 | 98.9 ± 0.4 | +9.8 ± 2.3 | +4.3 ± 1.9 | +7.6 ± 2.2 |
| MixedFleetTight-v1 | 42.2 ± 3.7 | 75.5 ± 3.7 | 84.8 ± 2.4 | 93.5 ± 1.5 | +33.3 ± 4.5 | +9.3 ± 2.7 | +18.0 ± 3.0 |
| MixedFleetTightPeak-v1 | 18.6 ± 5.0 | 49.7 ± 8.3 | 53.7 ± 7.8 | 85.6 ± 2.5 | +31.1 ± 7.7 | +4.0 ± 6.1 | +35.9 ± 6.7 |
| MixedFleetTight30s-v1 (hard) | 10.5 ± 1.6 | 28.8 ± 2.2 | 36.7 ± 2.1 | 45.9 ± 1.7 | +18.3 ± 2.4 | +7.9 ± 2.3 | +17.1 ± 1.8 |

- **Good and bad dispatching are separated.** The busy-aware `auction` beats
  masked-random by 9.8–33.3 points (p < 0.001 in every scenario).
  `least_busy` is 16–38 points *below* masked-random, and `round_robin` is level
  with it.
- **There is room above the best heuristic.** The oracle rollout, which knows
  the future, beats `auction` by 7.6–35.9 points. The causal rollout, which does
  not, beats it by 4.3 and 9.3 points on MixedFleetUrgent and MixedFleetTight;
  on MixedFleetTightPeak its +4.0 ± 6.1 is not significant. Neither rollout is
  the optimum ([`headroom.md`](headroom.md#limitations)).
- **The hard band.** On MixedFleetTight30s-v1 `auction` beats masked-random
  by 18.3 points and the causal rollout beats `auction` by 7.9 ± 2.3
  (p < 0.001). Its dynamics are those of MixedFleetTight-v1 with every order
  due in 30 s instead of 1 min: the heuristics and masked-random produce the
  same trajectories in both and only their scores differ
  ([details](headroom.md#a-hard-band-stage-3)). Masked-random, at 10.5%, is
  close to the 10% collapse floor of the selection rule.
- **A short PPO run lands between random and the heuristics.** MaskablePPO,
  50,000 steps, 3 training seeds: 59.5 ± 3.9 on MixedFleetTight and
  34.7 ± 7.0 on MixedFleetTightPeak, above masked-random and below `auction`
  in both ([PPO on v1](#ppo-on-v1)).

### Method

- **Environments.** `Waremax/MixedFleetUrgent-v1`, `MixedFleetTight-v1`,
  `MixedFleetTightPeak-v1` and `MixedFleetTight30s-v1` with their registered parameters
  ([`scenarios.py`](../crates/waremax-gym/python/waremax_gym/scenarios.py)):
  40 robots alternating between 0.5 and 2.0 m/s on the `peak_hours` grid, a
  12-minute shift, no warm-up, and `auction`/`workload_balanced` that also
  consider busy robots.
- **Policies.**
  - The five built-in heuristics, through `step_heuristic`.
  - `random_masked`: uniform over the valid actions, `numpy.random.default_rng(seed)`.
  - Two `RolloutPolicy` references over `auction`
    ([`environment.md`](environment.md#snapshots-and-rollout)):
    oracle `rollout:auction:0:300:8` (the true future; clairvoyant) and causal
    `rollout:auction:4:300:8` (4 resampled futures).
- **Seeds and statistics.** Seeds 1000–1029 for every policy, disjoint from the
  selection seeds (2000–2009). Mean ± 95% CI, Student t with n − 1 degrees of
  freedom. Comparisons are paired by seed, with a two-sided paired t-test.
- **Code version.** Commit `923a17e` (recorded in the generated file);
  MixedFleetTight30s-v1: commit `c92cbe7`.
- **Raw data.** One row per (scenario, policy, seed), including decisions and
  wall time: [`baselines_v1.csv`](../crates/waremax-gym/python/results/baselines_v1.csv).
  Generated summary: [`baselines_v1.md`](../crates/waremax-gym/python/results/baselines_v1.md).
  MixedFleetTight30s-v1:
  [`baselines_v1_hard.csv`](../crates/waremax-gym/python/results/baselines_v1_hard.csv),
  [`baselines_v1_hard.md`](../crates/waremax-gym/python/results/baselines_v1_hard.md).

```bash
pip install ./crates/waremax-gym
python crates/waremax-gym/python/benchmark.py --version 1 --seeds 30 --jobs 16 \
    --scenarios MixedFleetUrgent MixedFleetTight MixedFleetTightPeak
python crates/waremax-gym/python/benchmark.py --version 1 --seeds 30 --jobs 8 \
    --scenarios MixedFleetTight30s --out-name baselines_v1_hard
```

Results do not depend on `--jobs`. The rollout rows dominate the run time
(see [Cost](#cost-of-the-rollout-policies)).

### Results

W/T/L = seeds where the policy is above / equal to / below masked-random.

#### Waremax/MixedFleetUrgent-v1

| policy | service level % | on-time % (completed) | p95 lateness (s) | throughput (orders/h) | Δ service level vs random | p | W/T/L |
|---|---|---|---|---|---|---|---|
| random_masked | 81.5 ± 2.7 | 84.3 ± 2.0 | 73.2 ± 11.1 | 471.7 ± 18.1 | – | – | – |
| nearest_robot | 88.6 ± 1.7 | 92.7 ± 1.1 | 56.2 ± 15.7 | 485.2 ± 20.2 | +7.1 ± 2.2 | < 0.001 | 27/0/3 |
| least_busy | 65.7 ± 5.5 | 76.8 ± 5.4 | 90.6 ± 16.3 | 396.8 ± 16.8 | -15.8 ± 3.9 | < 0.001 | 1/0/29 |
| round_robin | 81.8 ± 3.2 | 84.7 ± 2.2 | 77.0 ± 14.1 | 471.0 ± 17.7 | +0.3 ± 1.7 | 0.748 | 17/1/12 |
| auction | 91.3 ± 2.5 | 95.2 ± 1.4 | 36.9 ± 10.6 | 482.2 ± 22.5 | +9.8 ± 2.3 | < 0.001 | 28/0/2 |
| workload_balanced | 81.1 ± 6.9 | 91.0 ± 2.7 | 52.6 ± 17.0 | 402.7 ± 38.7 | -0.4 ± 6.7 | 0.896 | 22/0/8 |
| rollout (oracle) `rollout:auction:0:300:8` | 98.9 ± 0.4 | 99.1 ± 0.4 | 15.6 ± 7.3 | 505.5 ± 21.1 | +17.3 ± 2.4 | < 0.001 | 30/0/0 |
| rollout (causal) `rollout:auction:4:300:8` | 95.5 ± 1.4 | 96.1 ± 1.1 | 38.7 ± 13.2 | 503.0 ± 20.7 | +14.0 ± 2.0 | < 0.001 | 30/0/0 |

#### Waremax/MixedFleetTight-v1

| policy | service level % | on-time % (completed) | p95 lateness (s) | throughput (orders/h) | Δ service level vs random | p | W/T/L |
|---|---|---|---|---|---|---|---|
| random_masked | 42.2 ± 3.7 | 44.8 ± 3.6 | 82.5 ± 13.4 | 477.3 ± 15.8 | – | – | – |
| nearest_robot | 69.8 ± 3.0 | 73.4 ± 2.6 | 66.6 ± 9.9 | 495.3 ± 14.7 | +27.6 ± 3.7 | < 0.001 | 30/0/0 |
| least_busy | 4.3 ± 2.4 | 6.3 ± 3.2 | 281.3 ± 29.9 | 277.8 ± 23.3 | -37.9 ± 3.5 | < 0.001 | 0/0/30 |
| round_robin | 43.5 ± 4.0 | 45.8 ± 3.7 | 81.8 ± 13.3 | 482.7 ± 13.7 | +1.3 ± 3.7 | 0.472 | 14/0/16 |
| auction | 75.5 ± 3.7 | 79.1 ± 3.5 | 61.5 ± 15.6 | 499.7 ± 17.0 | +33.3 ± 4.5 | < 0.001 | 30/0/0 |
| workload_balanced | 52.6 ± 5.4 | 66.7 ± 3.4 | 70.5 ± 15.7 | 407.2 ± 37.9 | +10.4 ± 6.3 | 0.002 | 23/0/7 |
| rollout (oracle) `rollout:auction:0:300:8` | 93.5 ± 1.5 | 94.7 ± 1.2 | 32.2 ± 7.5 | 517.8 ± 16.5 | +51.3 ± 3.4 | < 0.001 | 30/0/0 |
| rollout (causal) `rollout:auction:4:300:8` | 84.8 ± 2.4 | 85.2 ± 2.3 | 50.3 ± 7.7 | 516.8 ± 16.3 | +42.6 ± 3.5 | < 0.001 | 30/0/0 |

#### Waremax/MixedFleetTightPeak-v1

| policy | service level % | on-time % (completed) | p95 lateness (s) | throughput (orders/h) | Δ service level vs random | p | W/T/L |
|---|---|---|---|---|---|---|---|
| random_masked | 18.6 ± 5.0 | 24.6 ± 5.3 | 176.4 ± 34.6 | 444.2 ± 42.1 | – | – | – |
| nearest_robot | 36.8 ± 7.8 | 48.4 ± 6.5 | 139.1 ± 24.7 | 483.3 ± 46.7 | +18.2 ± 6.1 | < 0.001 | 27/0/3 |
| least_busy | 2.1 ± 1.9 | 3.9 ± 2.3 | 366.1 ± 28.7 | 255.0 ± 24.8 | -16.5 ± 5.1 | < 0.001 | 1/0/29 |
| round_robin | 20.4 ± 5.7 | 27.4 ± 6.0 | 170.8 ± 36.5 | 440.3 ± 39.8 | +1.8 ± 4.9 | 0.464 | 14/0/16 |
| auction | 49.7 ± 8.3 | 59.6 ± 7.2 | 125.4 ± 30.0 | 534.2 ± 43.2 | +31.1 ± 7.7 | < 0.001 | 28/0/2 |
| workload_balanced | 35.0 ± 5.9 | 51.0 ± 6.4 | 121.6 ± 28.1 | 449.3 ± 48.3 | +16.4 ± 6.4 | < 0.001 | 26/0/4 |
| rollout (oracle) `rollout:auction:0:300:8` | 85.6 ± 2.5 | 88.2 ± 2.0 | 56.8 ± 8.9 | 667.8 ± 17.6 | +66.9 ± 4.3 | < 0.001 | 30/0/0 |
| rollout (causal) `rollout:auction:4:300:8` | 53.7 ± 7.8 | 59.3 ± 6.2 | 114.3 ± 29.8 | 591.5 ± 35.4 | +35.1 ± 5.9 | < 0.001 | 30/0/0 |

#### Waremax/MixedFleetTight30s-v1

| policy | service level % | on-time % (completed) | p95 lateness (s) | throughput (orders/h) | Δ service level vs random | p | W/T/L |
|---|---|---|---|---|---|---|---|
| random_masked | 10.5 ± 1.6 | 11.5 ± 1.7 | 103.8 ± 12.3 | 477.3 ± 15.8 | – | – | – |
| nearest_robot | 24.4 ± 2.3 | 26.1 ± 2.3 | 74.4 ± 6.2 | 495.3 ± 14.7 | +13.9 ± 1.9 | < 0.001 | 30/0/0 |
| least_busy | 0.7 ± 0.7 | 1.1 ± 0.9 | 309.8 ± 30.5 | 277.8 ± 23.3 | -9.8 ± 1.4 | < 0.001 | 0/0/30 |
| round_robin | 11.0 ± 1.7 | 11.9 ± 1.8 | 101.9 ± 13.4 | 482.7 ± 13.7 | +0.5 ± 1.7 | 0.566 | 15/1/14 |
| auction | 28.8 ± 2.2 | 30.7 ± 2.1 | 70.1 ± 13.5 | 499.7 ± 17.0 | +18.3 ± 2.4 | < 0.001 | 30/0/0 |
| workload_balanced | 14.7 ± 1.8 | 19.2 ± 1.9 | 82.8 ± 11.0 | 407.2 ± 37.9 | +4.2 ± 2.2 | < 0.001 | 25/0/5 |
| rollout (oracle) `rollout:auction:0:300:8` | 45.9 ± 1.7 | 48.5 ± 1.7 | 60.3 ± 6.3 | 509.5 ± 15.9 | +35.4 ± 1.8 | < 0.001 | 30/0/0 |
| rollout (causal) `rollout:auction:4:300:8` | 36.7 ± 2.1 | 37.7 ± 2.1 | 68.8 ± 6.6 | 511.3 ± 16.5 | +26.2 ± 1.9 | < 0.001 | 30/0/0 |

The throughput column of the heuristic and masked-random rows equals
MixedFleetTight-v1's: same dynamics and order stream, different due time.

### Cost of the rollout policies

Mean per episode over the 30 seeds. A rolled-out decision is one with more than
one valid action. The machine was shared with other jobs (24 cores, load
average 40–70), so read the times as upper bounds.

| scenario | policy | decisions | rolled-out decisions | wall s / episode | ms / rolled-out decision |
|---|---|---|---|---|---|
| Waremax/MixedFleetUrgent-v1 | oracle `rollout:auction:0:300:8` | 947 | 927 | 90.3 | 97 |
| Waremax/MixedFleetUrgent-v1 | causal `rollout:auction:4:300:8` | 540 | 456 | 164.2 | 360 |
| Waremax/MixedFleetTight-v1 | oracle `rollout:auction:0:300:8` | 915 | 903 | 87.2 | 97 |
| Waremax/MixedFleetTight-v1 | causal `rollout:auction:4:300:8` | 487 | 455 | 163.3 | 359 |
| Waremax/MixedFleetTightPeak-v1 | oracle `rollout:auction:0:300:8` | 1402 | 1207 | 180.6 | 150 |
| Waremax/MixedFleetTightPeak-v1 | causal `rollout:auction:4:300:8` | 2926 | 850 | 690.9 | 813 |
| Waremax/MixedFleetTight30s-v1 | oracle `rollout:auction:0:300:8` | 923 | 913 | 57.1 | 63 |
| Waremax/MixedFleetTight30s-v1 | causal `rollout:auction:4:300:8` | 508 | 452 | 66.9 | 148 |

For comparison, an `auction` episode takes 4–11 s on average
([`baselines_v1.csv`](../crates/waremax-gym/python/results/baselines_v1.csv),
`wall_s`). Rollout is an offline reference, not a practical dispatcher.

**Re-run on recorded hardware (2026-12-22).** Both v1 commands were re-run
in full from a fresh clone on an Intel Core i9-12950HX (load average
12–47). All 960 rows, rollouts included, are identical to the committed CSVs
except `wall_s`. The rollout episodes took 4.9 hours of single-process wall
time in this run against 12.5 hours in the committed run: 23–296 ms per
rolled-out decision instead of 63–813 ms. Receipt:
[`reproduction_2026-12-22.md`](../crates/waremax-gym/python/results/reproduction_2026-12-22.md).

### PPO on v1

MaskablePPO with the candidate-scoring policy, the v1 observation and the
registered `routed` reward; 50,000 timesteps, `n_steps=512`, `batch_size=128`,
hidden width 128; training seeds 0, 1, 2; each model evaluated
deterministically on seeds 1000–1029 and compared, paired by seed, with the
masked-random and best-heuristic rows above
([`train_ppo_v1.py`](../crates/waremax-gym/python/train_ppo_v1.py); raw rows in
[`ppo_v1.csv`](../crates/waremax-gym/python/results/ppo_v1.csv), summary in
[`ppo_v1.md`](../crates/waremax-gym/python/results/ppo_v1.md)).
MixedFleetUrgent-v1 was not trained.

| scenario | policy | service level % | Δ vs masked-random | p | Δ vs best heuristic | p |
|---|---|---|---|---|---|---|
| MixedFleetTight | PPO train seed 0 | 40.1 ± 7.1 | -2.1 ± 5.9 | 0.472 | -35.4 ± 6.0 | < 0.001 |
| MixedFleetTight | PPO train seed 1 | 71.6 ± 3.1 | +29.4 ± 3.9 | < 0.001 | -3.9 ± 2.8 | 0.009 |
| MixedFleetTight | PPO train seed 2 | 66.9 ± 4.3 | +24.7 ± 4.5 | < 0.001 | -8.6 ± 3.6 | < 0.001 |
| MixedFleetTight | PPO, mean of training seeds | 59.5 ± 3.9 | +17.3 ± 3.6 | < 0.001 | -15.9 ± 2.8 | < 0.001 |
| MixedFleetTight | best heuristic (auction) | 75.5 ± 3.7 | +33.3 ± 4.5 | < 0.001 | – | – |
| MixedFleetTight | masked-random | 42.2 ± 3.7 | – | – | -33.3 ± 4.5 | < 0.001 |
| MixedFleetTightPeak | PPO train seed 0 | 32.8 ± 7.8 | +14.2 ± 6.4 | < 0.001 | -16.9 ± 6.4 | < 0.001 |
| MixedFleetTightPeak | PPO train seed 1 | 33.9 ± 7.6 | +15.3 ± 6.7 | < 0.001 | -15.7 ± 6.3 | < 0.001 |
| MixedFleetTightPeak | PPO train seed 2 | 37.5 ± 7.5 | +18.9 ± 6.5 | < 0.001 | -12.1 ± 5.3 | < 0.001 |
| MixedFleetTightPeak | PPO, mean of training seeds | 34.7 ± 7.0 | +16.1 ± 5.8 | < 0.001 | -14.9 ± 5.2 | < 0.001 |
| MixedFleetTightPeak | best heuristic (auction) | 49.7 ± 8.3 | +31.1 ± 7.7 | < 0.001 | – | – |
| MixedFleetTightPeak | masked-random | 18.6 ± 5.0 | – | – | -31.1 ± 7.7 | < 0.001 |

- Five of the six runs beat masked-random (p < 0.001); training seed 0 on
  MixedFleetTight did not (−2.1 ± 5.9).
- All six are below `auction` (p ≤ 0.009); the closest is training seed 1 on
  MixedFleetTight, 3.9 ± 2.8 points below.
- The budget is short and untuned. These rows show where a briefly trained
  agent lands on v1, not what RL can reach.

```bash
python crates/waremax-gym/python/train_ppo_v1.py --scenarios MixedFleetTight MixedFleetTightPeak \
    --timesteps 50000 --train-seeds 0 1 2 --jobs 6
python crates/waremax-gym/python/train_ppo_v1.py --summarize
```

**Re-trained with saved models (2026-12-22).** The models of this run were
not saved. The six runs were re-trained with `--save-dir`, which writes each
model with a manifest: the SHA256 of the file and of the weights, `pip freeze`,
Python, CPU and git commit. Five of the six re-trained models reproduce the
rows above exactly. MixedFleetTightPeak training seed 0 does not: it scores
30.3 ± 7.9 against 32.8 ± 7.8, −2.5 ± 4.9 points paired (p = 0.32). The
original run recorded no library versions or hardware, so the cause is
unknown. Both bullets above hold for the re-trained run as well. `--eval-only`
reloads saved models and re-runs this evaluation; with one torch thread it
reproduces all 180 rows. Receipt:
[`reproduction_ppo_v1_2026-12-22.md`](../crates/waremax-gym/python/results/reproduction_ppo_v1_2026-12-22.md);
manifests in [`results/ppo_v1_models/`](../crates/waremax-gym/python/results/ppo_v1_models).

```bash
python crates/waremax-gym/python/train_ppo_v1.py --scenarios MixedFleetTight MixedFleetTightPeak \
    --timesteps 50000 --train-seeds 0 1 2 --jobs 3 --save-dir <models> \
    --out crates/waremax-gym/python/results/ppo_v1_retrain.csv
python crates/waremax-gym/python/train_ppo_v1.py \
    --eval-only crates/waremax-gym/python/results/ppo_v1_models/*.json --model-dir <models> \
    --out crates/waremax-gym/python/results/ppo_v1_retrain.csv
```

## v0 baselines

Results for the `Waremax/*-v0` environments. Their IDs, parameters and
trajectories are unchanged by v1. On these scenarios masked-random is
indistinguishable from the best heuristic, which is why v1 was added
([`headroom.md`](headroom.md#the-v0-finding-masked-random-matches-the-best-heuristic)).

### Summary (v0)

Service level (%), mean ± 95% CI over 30 seeds (1000–1029):

| policy | StandardModerate | StandardTight | PeakTight | Congested |
|---|---|---|---|---|
| round_robin | 99.5 ± 1.0 | 98.1 ± 1.4 | 99.8 ± 0.2 | 54.3 ± 10.6 |
| masked-random | 100.0 ± 0.0 | 98.4 ± 1.1 | 99.9 ± 0.1 | 54.3 ± 10.5 |
| nearest_robot (= auction = workload_balanced) | 99.7 ± 0.5 | 97.1 ± 2.2 | 96.8 ± 1.4 | 49.2 ± 10.1 |
| least_busy | 96.7 ± 2.2 | 86.1 ± 6.1 | 90.8 ± 3.3 | 33.5 ± 8.1 |

- **Masked-random is a strong baseline here.** A policy that picks a uniformly
  random valid robot is statistically indistinguishable from round-robin, the best
  heuristic, in every scenario. The paired service-level differences
  (masked-random − round-robin, same seeds, 95% CI) are
  +0.5 ± 1.0, +0.3 ± 1.4, +0.1 ± 0.2 and −0.1 ± 4.8 points. On StandardTight,
  masked-random has the same numbers of completed, late and overdue orders as
  round-robin on 25 of 30 seeds.
- **Least-busy is clearly worse everywhere** (−2.8 to −20.8 points vs
  round-robin), and nearest-robot is worse in PeakTight (−3.0 ± 1.4).
- **Only Congested leaves much headroom.** Its service level is 33–54%
  depending on the dispatcher; the other scenarios are at 86–100%.
- **`auction` and `workload_balanced` behave exactly like `nearest_robot`** in
  these scenarios (see [Known issues](#known-issues)).
- **The committed PPO agents do not beat masked-random.** On their own eval seeds,
  the best PPO configuration has a lower mean on-time rate than masked-random in
  StandardTight, PeakTight and Congested, and the same mean in StandardModerate.
  The confidence intervals overlap. See [PPO results](#ppo-results-committed).

The scenarios therefore test whether a learner avoids *harmful* dispatching
(least-busy, or a badly trained policy) more than whether it finds a better one.
The [v1 scenarios](#v1-baselines) were built to have more dispatching leverage.

### Heuristic and masked-random baselines (v0)

#### Method

- **Environments.** The four benchmark IDs `Waremax/StandardModerate-v0`,
  `StandardTight-v0`, `PeakTight-v0` and `Congested-v0`, with their registered
  parameters ([`scenarios.py`](../crates/waremax-gym/python/waremax_gym/scenarios.py)).
- **Policies.**
  - `nearest_robot`, `least_busy`, `round_robin`, `auction` and
    `workload_balanced` are the simulator's built-in dispatchers. The environment
    delegates each decision to them (`step_heuristic`). For the first seed of every
    (scenario, heuristic) pair, the script checks that this gives the same orders
    completed as the pure-Rust heuristic run (`run_baseline`).
  - `random_masked` picks uniformly among the valid actions (the action mask),
    with `numpy.random.default_rng(seed)`.
- **Seeds.** 1000–1029, so n = 30 episodes per cell; each policy sees the same 30 seeds.
- **Statistics.** Mean ± 95% confidence interval, Student t with n − 1 degrees of
  freedom, over per-episode values.
- **Metrics.**
  - `on-time % (completed)`: on-time completions ÷ completions (the metric of the
    committed PPO results).
  - `service level %`: on-time completions ÷ (completions + orders still open past
    their due time at the end of the shift).
  - `p95 lateness`: over completed orders.
  - `return (routed)`: the undiscounted episode return under the registered
    default reward, `routed`. It is only comparable within a reward mode.
- **Code version.** The simulator, environment and policies are those at
  commit `cd5dec3` (the generated file records it). `benchmark.py` was then
  changed only to run cells in parallel (`--jobs`) and was committed together
  with the results. Results do not depend on `--jobs`.
- **Raw data.** One row per (scenario, policy, seed):
  [`baselines_v0.csv`](../crates/waremax-gym/python/results/baselines_v0.csv).
  The generated summary is
  [`baselines_v0.md`](../crates/waremax-gym/python/results/baselines_v0.md).

```bash
pip install ./crates/waremax-gym
python crates/waremax-gym/python/benchmark.py --seeds 30 --jobs 8 --check-committed
```

No wall-clock or throughput numbers are reported: the machine that produced
these results was shared and heavily loaded, so timings would not be meaningful.

#### Results

##### Waremax/StandardModerate-v0

| policy | on-time % (completed) | service level % | p95 lateness (s) | throughput (orders/h) | return (routed) |
|---|---|---|---|---|---|
| nearest_robot | 99.8 ± 0.4 | 99.7 ± 0.5 | 1.3 ± 2.6 | 65.3 ± 5.2 | 16.1 ± 1.3 |
| least_busy | 97.9 ± 1.8 | 96.7 ± 2.2 | 7.3 ± 8.5 | 63.6 ± 5.3 | 14.4 ± 1.2 |
| round_robin | 100.0 ± 0.0 | 99.5 ± 1.0 | 0.0 ± 0.0 | 65.5 ± 5.4 | 16.2 ± 1.3 |
| auction | 99.8 ± 0.4 | 99.7 ± 0.5 | 1.3 ± 2.6 | 65.3 ± 5.2 | 16.1 ± 1.3 |
| workload_balanced | 99.8 ± 0.4 | 99.7 ± 0.5 | 1.3 ± 2.6 | 65.3 ± 5.2 | 16.1 ± 1.3 |
| random_masked | 100.0 ± 0.0 | 100.0 ± 0.0 | 0.0 ± 0.0 | 66.0 ± 5.3 | 16.3 ± 1.3 |

##### Waremax/StandardTight-v0

| policy | on-time % (completed) | service level % | p95 lateness (s) | throughput (orders/h) | return (routed) |
|---|---|---|---|---|---|
| nearest_robot | 97.4 ± 2.2 | 97.1 ± 2.2 | 6.7 ± 7.3 | 65.3 ± 5.2 | 15.2 ± 1.3 |
| least_busy | 87.5 ± 6.0 | 86.1 ± 6.1 | 29.3 ± 15.4 | 63.6 ± 5.3 | 10.7 ± 2.1 |
| round_robin | 98.6 ± 1.0 | 98.1 ± 1.4 | 2.6 ± 2.5 | 65.5 ± 5.4 | 15.7 ± 1.2 |
| auction | 97.4 ± 2.2 | 97.1 ± 2.2 | 6.7 ± 7.3 | 65.3 ± 5.2 | 15.2 ± 1.3 |
| workload_balanced | 97.4 ± 2.2 | 97.1 ± 2.2 | 6.7 ± 7.3 | 65.3 ± 5.2 | 15.2 ± 1.3 |
| random_masked | 98.4 ± 1.1 | 98.4 ± 1.1 | 3.6 ± 3.3 | 66.0 ± 5.3 | 15.7 ± 1.2 |

##### Waremax/PeakTight-v0

| policy | on-time % (completed) | service level % | p95 lateness (s) | throughput (orders/h) | return (routed) |
|---|---|---|---|---|---|
| nearest_robot | 98.8 ± 1.0 | 96.8 ± 1.4 | 4.1 ± 3.8 | 195.2 ± 9.4 | 36.9 ± 2.1 |
| least_busy | 93.3 ± 3.2 | 90.8 ± 3.3 | 25.1 ± 11.0 | 190.3 ± 7.8 | 28.9 ± 2.7 |
| round_robin | 100.0 ± 0.0 | 99.8 ± 0.2 | 0.0 ± 0.0 | 201.0 ± 9.7 | 39.7 ± 1.9 |
| auction | 98.8 ± 1.0 | 96.8 ± 1.4 | 4.1 ± 3.8 | 195.2 ± 9.4 | 36.9 ± 2.1 |
| workload_balanced | 98.8 ± 1.0 | 96.8 ± 1.4 | 4.1 ± 3.8 | 195.2 ± 9.4 | 36.9 ± 2.1 |
| random_masked | 100.0 ± 0.0 | 99.9 ± 0.1 | 0.0 ± 0.0 | 200.5 ± 9.5 | 39.6 ± 1.9 |

##### Waremax/Congested-v0

| policy | on-time % (completed) | service level % | p95 lateness (s) | throughput (orders/h) | return (routed) |
|---|---|---|---|---|---|
| nearest_robot | 70.1 ± 7.9 | 49.2 ± 10.1 | 197.6 ± 47.3 | 153.5 ± 17.6 | 9.9 ± 9.8 |
| least_busy | 55.7 ± 8.2 | 33.5 ± 8.1 | 273.0 ± 44.9 | 124.3 ± 8.6 | -7.8 ± 7.3 |
| round_robin | 72.7 ± 8.0 | 54.3 ± 10.6 | 173.2 ± 48.5 | 161.7 ± 17.8 | 12.7 ± 10.4 |
| auction | 70.1 ± 7.9 | 49.2 ± 10.1 | 197.6 ± 47.3 | 153.5 ± 17.6 | 9.9 ± 9.8 |
| workload_balanced | 70.1 ± 7.9 | 49.2 ± 10.1 | 197.6 ± 47.3 | 153.5 ± 17.6 | 9.9 ± 9.8 |
| random_masked | 73.8 ± 8.5 | 54.3 ± 10.5 | 175.1 ± 51.5 | 160.1 ± 16.0 | 12.4 ± 10.3 |

### PPO results (committed)

These results were **not** re-run for this release. They come from the
experiment grid committed earlier:

- `e9aae1e` (2026-05-26): RL benchmark.
- `7133411` (2026-05-26): `attribution_full` mode and architecture-aware grid.
- `2bb9600` (2026-05-27): learning curves; controllability ablation extended to 8 seeds.

The raw rows are in [`runs.csv`](../crates/waremax-gym/python/results/runs.csv)
and the rendered tables in [`tables.md`](../crates/waremax-gym/python/results/tables.md).

- **Algorithm.** MaskablePPO (sb3-contrib), 40,000 timesteps per run, `n_steps=512`,
  `batch_size=128` ([`train_ppo.py`](../crates/waremax-gym/python/train_ppo.py)).
- **Policies.** `candidate` is the permutation-equivariant per-robot scorer
  ([`candidate_policy.py`](../crates/waremax-gym/python/candidate_policy.py)).
  `mlp` is sb3's default MLP on the flattened observation.
- **Training seeds.** 0, 1, 2. In Congested, `attribution` and `attribution_full`
  use seeds 0–7. Training episodes draw their seeds from an RNG seeded with the
  training seed.
- **Evaluation.** 8 episodes on seeds 1000–1007 per trained model. A PPO cell's CI
  is over the per-training-seed means (n = number of training seeds). Heuristic
  cells' CIs are over the 8 eval seeds.
- **Reproduction check.** The heuristic rows reproduce exactly on the current
  code. `benchmark.py --check-committed` re-runs them on seeds 1000–1007:

| scenario | heuristic | committed on-time % | re-run on-time % | match |
|---|---|---|---|---|
| standard_mod | nearest_robot | 100.00 | 100.00 | yes |
| standard_mod | least_busy | 97.46 | 97.46 | yes |
| standard_mod | round_robin | 100.00 | 100.00 | yes |
| standard_mod | auction | 100.00 | 100.00 | yes |
| standard_tight | nearest_robot | 97.87 | 97.87 | yes |
| standard_tight | least_busy | 81.48 | 81.48 | yes |
| standard_tight | round_robin | 98.21 | 98.21 | yes |
| standard_tight | auction | 97.87 | 97.87 | yes |
| peak_tight | nearest_robot | 97.91 | 97.91 | yes |
| peak_tight | least_busy | 94.54 | 94.54 | yes |
| peak_tight | round_robin | 100.00 | 100.00 | yes |
| peak_tight | auction | 97.91 | 97.91 | yes |
| congested | nearest_robot | 59.84 | 59.84 | yes |
| congested | least_busy | 40.76 | 40.76 | yes |
| congested | round_robin | 66.47 | 66.47 | yes |
| congested | auction | 59.84 | 59.84 | yes |

The PPO models were not saved, so the PPO rows cannot be checked the same way. They
were produced by the same environment code path, apart from the changes listed in
the [changelog](../CHANGELOG.md), none of which alter trajectories.

On the same eval seeds (1000–1007), masked-random from `baselines_v0.csv` scores
(on-time %, mean ± 95% CI, n = 8):

| scenario | masked-random | round_robin | best PPO configuration |
|---|---|---|---|
| standard_mod | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 (attribution/candidate) |
| standard_tight | 97.4 ± 3.6 | 98.2 ± 3.1 | 96.9 ± 4.2 (routed/candidate) |
| peak_tight | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.1 ± 2.7 (dense/candidate) |
| congested | 67.7 ± 23.6 | 66.5 ± 21.9 | 58.5 ± 11.4 (routed/candidate) |

Committed tables (SLA on-time % = on-time % of completed orders; ± is the 95% CI):

##### standard_tight

```
policy                       SLA on-time %    p95 lateness s    throughput/h
----------------------------------------------------------------------------
nearest_robot (n=8)              97.9+-2.4         7.5+-11.6      67.0+-13.0
least_busy (n=8)                81.5+-11.5        47.9+-28.5      65.5+-11.7
round_robin (n=8)                98.2+-2.8          1.4+-2.6      66.0+-14.0
auction (n=8)                    97.9+-2.4         7.5+-11.6      67.0+-13.0
ppo/attribution/candidate (n=3)       96.4+-5.5         10.1+-5.9       66.0+-1.2
ppo/attribution/mlp (n=3)        82.4+-3.8        40.3+-10.0       65.3+-0.7
ppo/dense/candidate (n=3)       84.6+-12.9        35.6+-28.2       65.0+-1.2
ppo/dense/mlp (n=3)              82.5+-5.5         43.9+-2.7       64.2+-5.7
ppo/routed/candidate (n=3)       96.9+-4.2          8.4+-2.6       66.2+-0.7
ppo/routed/mlp (n=3)            84.6+-11.2        37.4+-27.4       65.5+-1.2
ppo/sparse/candidate (n=3)      88.0+-24.1        27.0+-48.9       65.3+-3.6
```

##### standard_mod

```
policy                       SLA on-time %    p95 lateness s    throughput/h
----------------------------------------------------------------------------
nearest_robot (n=8)             100.0+-0.0          0.0+-0.0      67.0+-13.0
least_busy (n=8)                 97.5+-3.1         9.3+-11.1      65.5+-11.7
round_robin (n=8)               100.0+-0.0          0.0+-0.0      66.0+-14.0
auction (n=8)                   100.0+-0.0          0.0+-0.0      67.0+-13.0
ppo/attribution/candidate (n=3)      100.0+-0.0          0.0+-0.0       66.7+-1.4
ppo/dense/candidate (n=3)        99.4+-2.7          2.1+-9.1       65.8+-1.9
ppo/routed/candidate (n=3)       98.2+-4.2         6.1+-14.6       64.2+-6.8
ppo/sparse/candidate (n=3)       99.8+-0.8          0.6+-2.5       65.8+-0.7
```

##### peak_tight

```
policy                       SLA on-time %    p95 lateness s    throughput/h
----------------------------------------------------------------------------
nearest_robot (n=8)              97.9+-3.0         7.4+-10.7     201.2+-20.2
least_busy (n=8)                 94.5+-5.7        17.3+-15.6     195.6+-15.9
round_robin (n=8)               100.0+-0.0          0.0+-0.0     208.8+-20.6
auction (n=8)                    97.9+-3.0         7.4+-10.7     201.2+-20.2
ppo/attribution/candidate (n=3)       95.6+-7.7        14.5+-20.0      196.9+-8.2
ppo/dense/candidate (n=3)        99.1+-2.7          3.0+-6.8      201.7+-7.0
ppo/routed/candidate (n=3)       94.7+-5.9        16.2+-11.6      199.4+-8.6
ppo/sparse/candidate (n=3)       94.7+-4.6        16.1+-16.2      199.0+-9.1
```

##### congested

```
policy                       SLA on-time %    p95 lateness s    throughput/h
----------------------------------------------------------------------------
nearest_robot (n=8)             59.8+-15.8       230.3+-78.8     135.0+-31.5
least_busy (n=8)                 40.8+-8.8       334.2+-57.8     113.0+-14.3
round_robin (n=8)               66.5+-20.4      211.2+-130.7     143.0+-37.1
auction (n=8)                   59.8+-15.8       230.3+-78.8     135.0+-31.5
ppo/attribution/candidate (n=8)       56.0+-5.6       266.1+-29.5      129.4+-7.7
ppo/attribution_full/candidate (n=8)       51.6+-4.5       282.3+-22.5      120.8+-5.4
ppo/dense/candidate (n=3)       48.3+-23.7       307.9+-98.9     119.2+-22.1
ppo/routed/candidate (n=3)      58.5+-11.4       233.4+-58.9     139.7+-26.2
```

### What the v0 results support

**Learned dispatchers match but do not beat strong heuristics here.**
- No PPO configuration has a higher mean on-time rate than the best heuristic in
  any of the four scenarios.
- The best configurations (candidate-scoring policy with the `routed` or
  `attribution` reward) reach the level of round-robin and of masked-random.
- The flattened MLP and the `dense`/`sparse` rewards on StandardTight end
  *below* masked-random, near least-busy (82–88% vs 97.4%).

**Scope.** This holds for:
- these four scenarios;
- allocation-only control (the agent picks a robot; routing, station choice and
  batching stay with the built-in policies);
- a 40k-step budget;
- 3 training seeds per cell (8 for two Congested cells).

It is not a claim about RL for warehouse dispatching in general. Larger budgets,
other architectures, richer control or scenarios with more dispatching leverage
could change it. The masked-random result suggests the scenarios have little
leverage to begin with. On v1, where they have more, the short PPO run above
also stays below the best heuristic.

**Controllability.** In Congested, attribution limited to the delay the decision
controls scores 56.0% on-time against 51.6% for attribution that also charges
uncontrollable delay (8 training seeds each). Welch's t = 1.45 and two-sided
p ≈ 0.17, computed from `runs.csv`, so the difference is not significant at
the 5% level.

## Seed split

Every v0 and v1 number on this page is measured on the **benchmark seeds**,
which nothing is chosen, tuned or selected on. The other seed sets are
disjoint from them:

| set | seeds | used by | what it is used for |
|---|---|---|---|
| benchmark | 1000–1029 | `benchmark.py` (all 30), `train_ppo_v1.py` evaluation (all 30), the LLM baseline (1000–1009), the v0 PPO grid's evaluation (1000–1007), `learning_curves.py` evaluation (from 1000; 1000–1003 by default) | reporting only |
| selection | 2000–2009 | `headroom_sweep.py` (the v1 sweep and the stage-3 hard-band sweep) | choosing the `-v1` scenarios and the rollout base heuristic |
| feasibility probe | 3000 | one `auction` episode before stage 3 ([`headroom.md`](headroom.md#a-hard-band-stage-3)) | checking that the `xl` layout builds |
| training | the training seed (0–2; 0–7 for two Congested cells), then draws from `numpy.random.default_rng(training seed)` | `train_ppo.py`, `train_ppo_v1.py`, `experiments.py`, `learning_curves.py` | PPO training episodes |

[`test_seed_split.py`](../crates/waremax-gym/python/tests/test_seed_split.py)
enforces this in CI. It fails if the sweep schedules a seed outside 2000–2009
(running its job planner for every phase and stage), if the committed sweep
CSVs contain one, if a selection module mentions a benchmark seed, if a
training script uses a benchmark seed for anything but its evaluation seeds,
or if the first 100,000 training episode seeds of training seeds 0–7 reach a
benchmark or selection seed (it also checks, on a real env, that training
resets follow that stream). `Waremax/Research-v0` has its own split
(selection 2000–2999, sealed 7000–7999), checked by `test_research.py`.

Limits of the split:

- **The v0 PPO grid has no selection seeds.** Every configuration is
  evaluated on 1000–1007 and every one is reported; "best PPO configuration"
  in the tables above is picked on those same seeds, so read it as the best
  of the reported rows, not as a held-out result.
- **No part of the benchmark comes from a held-out generator setting.** The
  selection and benchmark seeds draw from the same scenario distributions,
  and all four v1 scenarios share one layout family
  ([`headroom.md`](headroom.md#limitations)).

## Known issues

- **On v0, `auction` and `workload_balanced` equal `nearest_robot`.** In the v0
  scenarios both policies only consider *available* robots, which are idle with
  no current task, so their queue and workload terms are always zero. Both then
  reduce to nearest-by-distance, with the same tie-breaking. The `-v1` scenarios
  set `consider_busy_robots=True`, which lets both policies weigh busy robots;
  v0 keeps the old behaviour so its trajectories do not change.
- **On-time % vs service level.** On-time % ignores orders that never complete.
  In Congested, round-robin's on-time rate is 72.7% but its service level is
  54.3%. Prefer service level when comparing policies that may leave orders
  unserved.
- **Small n for PPO.** Three training seeds give wide CIs, on v0 and on v1.
  Treat the PPO rows as indicative.
