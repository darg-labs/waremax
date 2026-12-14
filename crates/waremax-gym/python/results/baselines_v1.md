Generated 2026-12-14 by `benchmark.py` at commit `923a17e` (waremax-gym 0.1.0, Python 3.12.14, Linux x86_64).

Service level and other KPIs: mean ± 95% CI (Student t) over n = 30 seeds (1000–1029). Paired tests: per-seed difference in service level (percentage points) against masked-random on the same seeds; two-sided paired t-test. W/T/L = seeds where the policy is above / equal to / below masked-random.

## Headroom

Best heuristic = highest mean service level on these seeds. Gaps are paired differences in points (mean ± 95% CI).

| scenario | masked-random | best heuristic | rollout (causal) | rollout (oracle) | best heuristic − random | causal − random | causal − best heuristic | oracle − best heuristic |
|---|---|---|---|---|---|---|---|---|
| Waremax/MixedFleetUrgent-v1 | 81.5 ± 2.7 | 91.3 ± 2.5 (auction) | 95.5 ± 1.4 | 98.9 ± 0.4 | +9.8 ± 2.3 | +14.0 ± 2.0 | +4.3 ± 1.9 | +7.6 ± 2.2 |
| Waremax/MixedFleetTight-v1 | 42.2 ± 3.7 | 75.5 ± 3.7 (auction) | 84.8 ± 2.4 | 93.5 ± 1.5 | +33.3 ± 4.5 | +42.6 ± 3.5 | +9.3 ± 2.7 | +18.0 ± 3.0 |
| Waremax/MixedFleetTightPeak-v1 | 18.6 ± 5.0 | 49.7 ± 8.3 (auction) | 53.7 ± 7.8 | 85.6 ± 2.5 | +31.1 ± 7.7 | +35.1 ± 5.9 | +4.0 ± 6.1 | +35.9 ± 6.7 |

## Waremax/MixedFleetUrgent-v1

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

## Waremax/MixedFleetTight-v1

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

## Waremax/MixedFleetTightPeak-v1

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

## Cost of the rollout policies

Wall-clock seconds per episode and rollout decisions (decisions with more than one valid action) per episode, mean over seeds. Measured on a shared machine under heavy load from other jobs, so read them as rough upper bounds.

| scenario | policy | decisions | rollout decisions | wall s / episode | ms / rollout decision |
|---|---|---|---|---|---|
| Waremax/MixedFleetUrgent-v1 | oracle `rollout:auction:0:300:8` | 947 | 927 | 90.3 | 97 |
| Waremax/MixedFleetUrgent-v1 | causal `rollout:auction:4:300:8` | 540 | 456 | 164.2 | 360 |
| Waremax/MixedFleetTight-v1 | oracle `rollout:auction:0:300:8` | 915 | 903 | 87.2 | 97 |
| Waremax/MixedFleetTight-v1 | causal `rollout:auction:4:300:8` | 487 | 455 | 163.3 | 359 |
| Waremax/MixedFleetTightPeak-v1 | oracle `rollout:auction:0:300:8` | 1402 | 1207 | 180.6 | 150 |
| Waremax/MixedFleetTightPeak-v1 | causal `rollout:auction:4:300:8` | 2926 | 850 | 690.9 | 813 |
