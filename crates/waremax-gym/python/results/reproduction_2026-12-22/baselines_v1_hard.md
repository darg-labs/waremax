Generated 2026-12-22 by `benchmark.py` at commit `babf554` (waremax-gym 0.1.0, Python 3.13.15, Linux x86_64).

Service level and other KPIs: mean ± 95% CI (Student t) over n = 30 seeds (1000–1029). Paired tests: per-seed difference in service level (percentage points) against masked-random on the same seeds; two-sided paired t-test. W/T/L = seeds where the policy is above / equal to / below masked-random.

## Headroom

Best heuristic = highest mean service level on these seeds. Gaps are paired differences in points (mean ± 95% CI).

| scenario | masked-random | best heuristic | rollout (causal) | rollout (oracle) | best heuristic − random | causal − random | causal − best heuristic | oracle − best heuristic |
|---|---|---|---|---|---|---|---|---|
| Waremax/MixedFleetTight30s-v1 | 10.5 ± 1.6 | 28.8 ± 2.2 (auction) | 36.7 ± 2.1 | 45.9 ± 1.7 | +18.3 ± 2.4 | +26.2 ± 1.9 | +7.9 ± 2.3 | +17.1 ± 1.8 |

## Waremax/MixedFleetTight30s-v1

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

## Cost of the rollout policies

Wall-clock seconds per episode and rollout decisions (decisions with more than one valid action) per episode, mean over seeds. Measured on a shared machine under heavy load from other jobs, so read them as rough upper bounds.

| scenario | policy | decisions | rollout decisions | wall s / episode | ms / rollout decision |
|---|---|---|---|---|---|
| Waremax/MixedFleetTight30s-v1 | oracle `rollout:auction:0:300:8` | 923 | 913 | 20.9 | 23 |
| Waremax/MixedFleetTight30s-v1 | causal `rollout:auction:4:300:8` | 508 | 452 | 46.2 | 102 |
