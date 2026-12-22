# Reproduction run, 2026-12-22: the v1 baselines with rollouts

The [2026-12-17 run](reproduction_2026-12-17.md) re-checked every v1 row
except the rollout references, because those take hours. This run re-ran both
v1 benchmark commands from the README "Baselines" section in full, from a
fresh clone of `main`: all 960 rows, the oracle and causal rollouts included.
These are the benchmark seeds 1000–1029. Nothing was selected or tuned.

**Result: every row matches.** Every column except `wall_s` is identical to
the committed `baselines_v1.csv` and `baselines_v1_hard.csv`. That covers
720 + 240 rows, including all 240 rollout rows (8 rollout cells × 30 seeds).

## Machine and software

- 12th Gen Intel Core i9-12950HX: 16 cores (8 performance, 8 efficient),
  24 threads, max 5.0 GHz. 62.5 GB RAM (`MemTotal` 65,573,200 kB).
- Ubuntu 26.04.1 LTS, Linux 7.0.0-44-generic x86_64, glibc 2.43.
- The machine was shared with other jobs. The 5-minute load average was
  11.9–46.8 during the run (sampled every 5 minutes), and every process ran
  under `nice -n 10`. Wall times are therefore upper bounds, and no result
  depends on them.
- Python 3.13.15 in a fresh virtual environment, installed with
  `-c crates/waremax-gym/requirements/ci.txt`: numpy 2.5.5, gymnasium 1.4.0,
  cloudpickle 3.1.3, farama-notifications 0.0.6, typing-extensions 4.16.0,
  maturin 1.16.0, pytest 9.2.0.
- Rust 1.100.1 (`rust-toolchain.toml`); extension built with
  `maturin develop --release`.
- Code at commit `d45b7ef` (recorded by `benchmark.py` in the generated
  summaries). The checkout had no local changes.
- `RAYON_NUM_THREADS=4 OMP_NUM_THREADS=4`, `--jobs 4` (4 worker processes).

## Commands

From the repository root, with `PYTHONPATH=crates/waremax-gym/python`:

```bash
python crates/waremax-gym/python/benchmark.py --version 1 --seeds 30 --jobs 4 \
    --scenarios MixedFleetUrgent MixedFleetTight MixedFleetTightPeak --out-dir <scratch>
python crates/waremax-gym/python/benchmark.py --version 1 --seeds 30 --jobs 4 \
    --scenarios MixedFleetTight30s --out-name baselines_v1_hard --out-dir <scratch>
```

These are the README commands with `--jobs 4` in place of 16 and 8. The
results do not depend on `--jobs`. Outputs, unchanged:
[`reproduction_2026-12-22/`](reproduction_2026-12-22) (`baselines_v1.{csv,md}`,
`baselines_v1_hard.{csv,md}`).

- Three main scenarios: 1 h 15 min 10 s wall, 14,650 s user CPU.
- MixedFleetTight30s: 8 min 48 s wall, 2,043 s user CPU.

## Comparison

Each CSV with its `wall_s` column removed has the same SHA256 as the
committed file with its `wall_s` column removed:

| file | sha256 without `wall_s` (committed and re-run) |
|---|---|
| `baselines_v1.csv` | `9d0e371a80616b5951e7a1f2f5523afde59095e12f380fd98f4b69ed347b82a3` |
| `baselines_v1_hard.csv` | `7857601dda7818b52be39e0c1f7ddab82913ebb9b355f9ad6679c0e1d0f94f7f` |

The generated summaries match the committed `baselines_v1.md` and
`baselines_v1_hard.md` line for line, apart from the date in the header and
the "Cost of the rollout policies" table, which comes from wall time.

Every cell, service level mean ± 95% CI over the 30 seeds. Wall time is the
sum of `wall_s` over the 30 episodes, committed run vs this run:

| scenario | policy | rows identical | service level % (both runs) | wall s, committed | wall s, re-run |
|---|---|---|---|---|---|
| MixedFleetUrgent | masked-random | 30/30 | 81.5 ± 2.7 | 101 | 2 |
| MixedFleetUrgent | `nearest_robot` | 30/30 | 88.6 ± 1.7 | 88 | 2 |
| MixedFleetUrgent | `least_busy` | 30/30 | 65.7 ± 5.5 | 549 | 16 |
| MixedFleetUrgent | `round_robin` | 30/30 | 81.8 ± 3.2 | 57 | 1 |
| MixedFleetUrgent | `auction` | 30/30 | 91.3 ± 2.5 | 121 | 2 |
| MixedFleetUrgent | `workload_balanced` | 30/30 | 81.1 ± 6.9 | 289 | 9 |
| MixedFleetUrgent | oracle `rollout:auction:0:300:8` | 30/30 | 98.9 ± 0.4 | 2,709 | 1,045 |
| MixedFleetUrgent | causal `rollout:auction:4:300:8` | 30/30 | 95.5 ± 1.4 | 4,926 | 1,841 |
| MixedFleetTight | masked-random | 30/30 | 42.2 ± 3.7 | 93 | 3 |
| MixedFleetTight | `nearest_robot` | 30/30 | 69.8 ± 3.0 | 212 | 2 |
| MixedFleetTight | `least_busy` | 30/30 | 4.3 ± 2.4 | 1,501 | 34 |
| MixedFleetTight | `round_robin` | 30/30 | 43.5 ± 4.0 | 123 | 2 |
| MixedFleetTight | `auction` | 30/30 | 75.5 ± 3.7 | 124 | 4 |
| MixedFleetTight | `workload_balanced` | 30/30 | 52.6 ± 5.4 | 513 | 9 |
| MixedFleetTight | oracle `rollout:auction:0:300:8` | 30/30 | 93.5 ± 1.5 | 2,616 | 961 |
| MixedFleetTight | causal `rollout:auction:4:300:8` | 30/30 | 84.8 ± 2.4 | 4,898 | 1,998 |
| MixedFleetTightPeak | masked-random | 30/30 | 18.6 ± 5.0 | 1,150 | 36 |
| MixedFleetTightPeak | `nearest_robot` | 30/30 | 36.8 ± 7.8 | 566 | 21 |
| MixedFleetTightPeak | `least_busy` | 30/30 | 2.1 ± 1.9 | 1,778 | 74 |
| MixedFleetTightPeak | `round_robin` | 30/30 | 20.4 ± 5.7 | 834 | 38 |
| MixedFleetTightPeak | `auction` | 30/30 | 49.7 ± 8.3 | 329 | 23 |
| MixedFleetTightPeak | `workload_balanced` | 30/30 | 35.0 ± 5.9 | 895 | 35 |
| MixedFleetTightPeak | oracle `rollout:auction:0:300:8` | 30/30 | 85.6 ± 2.5 | 5,418 | 2,135 |
| MixedFleetTightPeak | causal `rollout:auction:4:300:8` | 30/30 | 53.7 ± 7.8 | 20,726 | 7,544 |
| MixedFleetTight30s | masked-random | 30/30 | 10.5 ± 1.6 | 52 | 2 |
| MixedFleetTight30s | `nearest_robot` | 30/30 | 24.4 ± 2.3 | 32 | 2 |
| MixedFleetTight30s | `least_busy` | 30/30 | 0.7 ± 0.7 | 282 | 18 |
| MixedFleetTight30s | `round_robin` | 30/30 | 11.0 ± 1.7 | 49 | 1 |
| MixedFleetTight30s | `auction` | 30/30 | 28.8 ± 2.2 | 46 | 2 |
| MixedFleetTight30s | `workload_balanced` | 30/30 | 14.7 ± 1.8 | 129 | 6 |
| MixedFleetTight30s | oracle `rollout:auction:0:300:8` | 30/30 | 45.9 ± 1.7 | 1,714 | 626 |
| MixedFleetTight30s | causal `rollout:auction:4:300:8` | 30/30 | 36.7 ± 2.1 | 2,006 | 1,386 |

Because every row is identical, every derived number is identical too: the
headroom tables, the paired gaps (for example causal − `auction` +9.3 ± 2.7
on MixedFleetTight-v1 and +7.9 ± 2.3 on MixedFleetTight30s-v1), and the
win/tie/loss counts.

## Timing

The 240 rollout episodes took 17,535 s (4.9 hours) of single-process wall
time in this run, against 45,014 s (12.5 hours) in the committed run. The
load was lower and the CPU is known this time. The longest episode was 1,632 s
(causal, MixedFleetTightPeak, seed 1016). The committed run's longest was
4,172 s. Per rolled-out decision this run took 35–296 ms on the three main
scenarios and 23–102 ms on MixedFleetTight30s. The committed run took 63–813 ms
(cost tables in the generated summaries). The documented costs ("about
0.1–0.8 s per decision") are the committed run's and remain upper bounds.
