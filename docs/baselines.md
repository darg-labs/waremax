# Baselines

Reference results for the `Waremax/*-v0` environments: every built-in
heuristic dispatcher and a masked-random policy, measured for this release,
plus the PPO results already committed to the repository, with their provenance.
Every number on this page comes from a file in
[`crates/waremax-gym/python/results/`](../crates/waremax-gym/python/results).
The metric definitions are in [`environment.md`](environment.md#evaluation-kpis).

## Summary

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
  +0.5 ± 1.1, +0.3 ± 1.4, +0.1 ± 0.2 and −0.1 ± 4.8 points. On StandardTight,
  masked-random gives exactly the round-robin outcome on 25 of 30 seeds.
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
Scenarios with more dispatching leverage are open work.

## Heuristic and masked-random baselines (measured for this release)

### Method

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

### Results

#### Waremax/StandardModerate-v0

| policy | on-time % (completed) | service level % | p95 lateness (s) | throughput (orders/h) | return (routed) |
|---|---|---|---|---|---|
| nearest_robot | 99.8 ± 0.4 | 99.7 ± 0.5 | 1.3 ± 2.6 | 65.3 ± 5.2 | 16.1 ± 1.3 |
| least_busy | 97.9 ± 1.8 | 96.7 ± 2.2 | 7.3 ± 8.5 | 63.6 ± 5.3 | 14.4 ± 1.2 |
| round_robin | 100.0 ± 0.0 | 99.5 ± 1.0 | 0.0 ± 0.0 | 65.5 ± 5.4 | 16.2 ± 1.3 |
| auction | 99.8 ± 0.4 | 99.7 ± 0.5 | 1.3 ± 2.6 | 65.3 ± 5.2 | 16.1 ± 1.3 |
| workload_balanced | 99.8 ± 0.4 | 99.7 ± 0.5 | 1.3 ± 2.6 | 65.3 ± 5.2 | 16.1 ± 1.3 |
| random_masked | 100.0 ± 0.0 | 100.0 ± 0.0 | 0.0 ± 0.0 | 66.0 ± 5.3 | 16.3 ± 1.3 |

#### Waremax/StandardTight-v0

| policy | on-time % (completed) | service level % | p95 lateness (s) | throughput (orders/h) | return (routed) |
|---|---|---|---|---|---|
| nearest_robot | 97.4 ± 2.2 | 97.1 ± 2.2 | 6.7 ± 7.3 | 65.3 ± 5.2 | 15.2 ± 1.3 |
| least_busy | 87.5 ± 6.0 | 86.1 ± 6.1 | 29.3 ± 15.4 | 63.6 ± 5.3 | 10.7 ± 2.1 |
| round_robin | 98.6 ± 1.0 | 98.1 ± 1.4 | 2.6 ± 2.5 | 65.5 ± 5.4 | 15.7 ± 1.2 |
| auction | 97.4 ± 2.2 | 97.1 ± 2.2 | 6.7 ± 7.3 | 65.3 ± 5.2 | 15.2 ± 1.3 |
| workload_balanced | 97.4 ± 2.2 | 97.1 ± 2.2 | 6.7 ± 7.3 | 65.3 ± 5.2 | 15.2 ± 1.3 |
| random_masked | 98.4 ± 1.1 | 98.4 ± 1.1 | 3.6 ± 3.3 | 66.0 ± 5.3 | 15.7 ± 1.2 |

#### Waremax/PeakTight-v0

| policy | on-time % (completed) | service level % | p95 lateness (s) | throughput (orders/h) | return (routed) |
|---|---|---|---|---|---|
| nearest_robot | 98.8 ± 1.0 | 96.8 ± 1.4 | 4.1 ± 3.8 | 195.2 ± 9.4 | 36.9 ± 2.1 |
| least_busy | 93.3 ± 3.2 | 90.8 ± 3.3 | 25.1 ± 11.0 | 190.3 ± 7.8 | 28.9 ± 2.7 |
| round_robin | 100.0 ± 0.0 | 99.8 ± 0.2 | 0.0 ± 0.0 | 201.0 ± 9.7 | 39.7 ± 1.9 |
| auction | 98.8 ± 1.0 | 96.8 ± 1.4 | 4.1 ± 3.8 | 195.2 ± 9.4 | 36.9 ± 2.1 |
| workload_balanced | 98.8 ± 1.0 | 96.8 ± 1.4 | 4.1 ± 3.8 | 195.2 ± 9.4 | 36.9 ± 2.1 |
| random_masked | 100.0 ± 0.0 | 99.9 ± 0.1 | 0.0 ± 0.0 | 200.5 ± 9.5 | 39.6 ± 1.9 |

#### Waremax/Congested-v0

| policy | on-time % (completed) | service level % | p95 lateness (s) | throughput (orders/h) | return (routed) |
|---|---|---|---|---|---|
| nearest_robot | 70.1 ± 7.9 | 49.2 ± 10.1 | 197.6 ± 47.3 | 153.5 ± 17.6 | 9.9 ± 9.8 |
| least_busy | 55.7 ± 8.2 | 33.5 ± 8.1 | 273.0 ± 44.9 | 124.3 ± 8.6 | -7.8 ± 7.3 |
| round_robin | 72.7 ± 8.0 | 54.3 ± 10.6 | 173.2 ± 48.5 | 161.7 ± 17.8 | 12.7 ± 10.4 |
| auction | 70.1 ± 7.9 | 49.2 ± 10.1 | 197.6 ± 47.3 | 153.5 ± 17.6 | 9.9 ± 9.8 |
| workload_balanced | 70.1 ± 7.9 | 49.2 ± 10.1 | 197.6 ± 47.3 | 153.5 ± 17.6 | 9.9 ± 9.8 |
| random_masked | 73.8 ± 8.5 | 54.3 ± 10.5 | 175.1 ± 51.5 | 160.1 ± 16.0 | 12.4 ± 10.3 |

## PPO results (committed)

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

#### standard_tight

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

#### standard_mod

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

#### peak_tight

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

#### congested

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

## What the results support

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
leverage to begin with.

**Controllability.** In Congested, attribution limited to the delay the decision
controls scores 56.0% on-time against 51.6% for attribution that also charges
uncontrollable delay (8 training seeds each). Welch's t = 1.45 and two-sided
p ≈ 0.17, computed from `runs.csv`, so the difference is not significant at
the 5% level.

## Known issues

- **`auction` and `workload_balanced` equal `nearest_robot`.** Both policies only
  consider *available* robots, which are idle with no current task, so their queue
  and workload terms are always zero. Both then reduce to nearest-by-distance, with
  the same tie-breaking. They are kept as named baselines because changing them
  would change trajectories (a `-v1` bump).
- **On-time % vs service level.** On-time % ignores orders that never complete.
  In Congested, round-robin's on-time rate is 72.7% but its service level is
  54.3%. Prefer service level when comparing policies that may leave orders
  unserved.
- **Small n for PPO.** Three training seeds give wide CIs. Treat the PPO rows as
  indicative.
