Generated 2026-12-14 by `benchmark.py` at commit `cd5dec3` (waremax-gym 0.1.0, Python 3.12.14, Linux x86_64).

Mean ± 95% CI (Student t) over n = 30 seeds (1000–1029) per cell.

### Waremax/StandardModerate-v0

| policy | on-time % (completed) | service level % | p95 lateness (s) | throughput (orders/h) | return (routed) |
|---|---|---|---|---|---|
| nearest_robot | 99.8 ± 0.4 | 99.7 ± 0.5 | 1.3 ± 2.6 | 65.3 ± 5.2 | 16.1 ± 1.3 |
| least_busy | 97.9 ± 1.8 | 96.7 ± 2.2 | 7.3 ± 8.5 | 63.6 ± 5.3 | 14.4 ± 1.2 |
| round_robin | 100.0 ± 0.0 | 99.5 ± 1.0 | 0.0 ± 0.0 | 65.5 ± 5.4 | 16.2 ± 1.3 |
| auction | 99.8 ± 0.4 | 99.7 ± 0.5 | 1.3 ± 2.6 | 65.3 ± 5.2 | 16.1 ± 1.3 |
| workload_balanced | 99.8 ± 0.4 | 99.7 ± 0.5 | 1.3 ± 2.6 | 65.3 ± 5.2 | 16.1 ± 1.3 |
| random_masked | 100.0 ± 0.0 | 100.0 ± 0.0 | 0.0 ± 0.0 | 66.0 ± 5.3 | 16.3 ± 1.3 |

### Waremax/StandardTight-v0

| policy | on-time % (completed) | service level % | p95 lateness (s) | throughput (orders/h) | return (routed) |
|---|---|---|---|---|---|
| nearest_robot | 97.4 ± 2.2 | 97.1 ± 2.2 | 6.7 ± 7.3 | 65.3 ± 5.2 | 15.2 ± 1.3 |
| least_busy | 87.5 ± 6.0 | 86.1 ± 6.1 | 29.3 ± 15.4 | 63.6 ± 5.3 | 10.7 ± 2.1 |
| round_robin | 98.6 ± 1.0 | 98.1 ± 1.4 | 2.6 ± 2.5 | 65.5 ± 5.4 | 15.7 ± 1.2 |
| auction | 97.4 ± 2.2 | 97.1 ± 2.2 | 6.7 ± 7.3 | 65.3 ± 5.2 | 15.2 ± 1.3 |
| workload_balanced | 97.4 ± 2.2 | 97.1 ± 2.2 | 6.7 ± 7.3 | 65.3 ± 5.2 | 15.2 ± 1.3 |
| random_masked | 98.4 ± 1.1 | 98.4 ± 1.1 | 3.6 ± 3.3 | 66.0 ± 5.3 | 15.7 ± 1.2 |

### Waremax/PeakTight-v0

| policy | on-time % (completed) | service level % | p95 lateness (s) | throughput (orders/h) | return (routed) |
|---|---|---|---|---|---|
| nearest_robot | 98.8 ± 1.0 | 96.8 ± 1.4 | 4.1 ± 3.8 | 195.2 ± 9.4 | 36.9 ± 2.1 |
| least_busy | 93.3 ± 3.2 | 90.8 ± 3.3 | 25.1 ± 11.0 | 190.3 ± 7.8 | 28.9 ± 2.7 |
| round_robin | 100.0 ± 0.0 | 99.8 ± 0.2 | 0.0 ± 0.0 | 201.0 ± 9.7 | 39.7 ± 1.9 |
| auction | 98.8 ± 1.0 | 96.8 ± 1.4 | 4.1 ± 3.8 | 195.2 ± 9.4 | 36.9 ± 2.1 |
| workload_balanced | 98.8 ± 1.0 | 96.8 ± 1.4 | 4.1 ± 3.8 | 195.2 ± 9.4 | 36.9 ± 2.1 |
| random_masked | 100.0 ± 0.0 | 99.9 ± 0.1 | 0.0 ± 0.0 | 200.5 ± 9.5 | 39.6 ± 1.9 |

### Waremax/Congested-v0

| policy | on-time % (completed) | service level % | p95 lateness (s) | throughput (orders/h) | return (routed) |
|---|---|---|---|---|---|
| nearest_robot | 70.1 ± 7.9 | 49.2 ± 10.1 | 197.6 ± 47.3 | 153.5 ± 17.6 | 9.9 ± 9.8 |
| least_busy | 55.7 ± 8.2 | 33.5 ± 8.1 | 273.0 ± 44.9 | 124.3 ± 8.6 | -7.8 ± 7.3 |
| round_robin | 72.7 ± 8.0 | 54.3 ± 10.6 | 173.2 ± 48.5 | 161.7 ± 17.8 | 12.7 ± 10.4 |
| auction | 70.1 ± 7.9 | 49.2 ± 10.1 | 197.6 ± 47.3 | 153.5 ± 17.6 | 9.9 ± 9.8 |
| workload_balanced | 70.1 ± 7.9 | 49.2 ± 10.1 | 197.6 ± 47.3 | 153.5 ± 17.6 | 9.9 ± 9.8 |
| random_masked | 73.8 ± 8.5 | 54.3 ± 10.5 | 175.1 ± 51.5 | 160.1 ± 16.0 | 12.4 ± 10.3 |

#### Heuristics on the committed PPO eval seeds (1000–1007)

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
