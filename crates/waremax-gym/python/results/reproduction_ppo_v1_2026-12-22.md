# PPO on v1: re-trained with saved models, 2026-12-22

The six v1 PPO runs behind [`ppo_v1.csv`](ppo_v1.csv) (MixedFleetTight-v1 and
MixedFleetTightPeak-v1, training seeds 0–2, 50,000 steps each) were re-trained
from a clean checkout with `--save-dir`, so that each model now has a manifest
with its SHA256, library versions and hardware, and can be re-evaluated without
training. The evaluation is the same as before: one deterministic episode on
each benchmark seed 1000–1029. Nothing was selected or tuned.

## Machine and software

- Intel Core i9-12950HX (24 logical CPUs), 62.5 GB RAM, Linux 7.0 x86_64
  (glibc 2.43). The machine was shared with other jobs: load average 32–37
  during training (recorded in each manifest).
- Python 3.13.15, torch 2.16.0+cpu, stable-baselines3 2.9.2, sb3-contrib
  2.9.2, gymnasium 1.4.0, numpy 2.5.5 (installed from
  `crates/waremax-gym/requirements/train.txt`); Rust 1.100.1; extension built
  with `maturin develop --release`. Full `pip freeze` in each manifest.
- One torch thread per run (as the script sets), three runs in parallel.
- Code at commit `375f7f6` (recorded in each manifest).

## Commands

```bash
PYTHONPATH=crates/waremax-gym/python python crates/waremax-gym/python/train_ppo_v1.py \
    --scenarios MixedFleetTight MixedFleetTightPeak --timesteps 50000 --train-seeds 0 1 2 \
    --jobs 3 --save-dir <models> --out crates/waremax-gym/python/results/ppo_v1_retrain.csv
PYTHONPATH=crates/waremax-gym/python python crates/waremax-gym/python/train_ppo_v1.py \
    --summarize --out crates/waremax-gym/python/results/ppo_v1_retrain.csv
```

21 min 24 s wall for all six runs (2,638 s user CPU). Rows:
[`ppo_v1_retrain.csv`](ppo_v1_retrain.csv); summary:
[`ppo_v1_retrain.md`](ppo_v1_retrain.md); manifests:
[`ppo_v1_models/`](ppo_v1_models).

## The models

| model | params_sha256 | model_sha256 (file) | bytes | service level % (mean, seeds 1000–1029) |
|---|---|---|---|---|
| MixedFleetTight, seed 0 | `fea297a9d41dcdff…` | `70ff16f9826a1e7b…` | 502,868 | 40.11 |
| MixedFleetTight, seed 1 | `a926d6f3e163df00…` | `6e33e25e4ade4d16…` | 502,069 | 71.61 |
| MixedFleetTight, seed 2 | `307f1617f239798a…` | `e077f0517db2a843…` | 503,335 | 66.92 |
| MixedFleetTightPeak, seed 0 | `a627aadbfd4ed1b3…` | `f4713d601a8a5a0e…` | 501,305 | 30.30 |
| MixedFleetTightPeak, seed 1 | `18e4c56ce5c673ec…` | `90f1efa800873221…` | 500,811 | 33.95 |
| MixedFleetTightPeak, seed 2 | `a6b6ca82e1a0a660…` | `4207abddbc588c3a…` | 501,225 | 37.53 |

Full digests are in the manifests. `params_sha256` is computed from the
weights. It does not change when the file is re-saved, and it is the one to
compare after re-training. `model_sha256` identifies the file itself. sb3
stamps the zip entries with the time of saving, so every save gives a new value.

**Where the model files are.** They are not in git. They will be attached,
with their manifests, to the [v0.2.0 release](https://github.com/darg-labs/waremax/releases/tag/v0.2.0) as release assets;
compare a downloaded file's SHA256 with `model_sha256` in its manifest, then
pass its directory to `--model-dir` (see below). Training is deterministic on this stack: re-training
MixedFleetTightPeak seed 0 a second time gave the same `params_sha256` and
the same 30 evaluation rows. So the command above reproduces the weights,
which `params_sha256` lets anyone check. Whether it reproduces them on other
CPUs or library versions has not been tested.

## Re-trained against the committed rows

The re-trained rows (every column except `train_wall_s`) were compared with
the committed `ppo_v1.csv`:

- **Five of the six models reproduce the committed rows exactly**: all 30
  evaluation rows of MixedFleetTight seeds 0, 1, 2 and MixedFleetTightPeak
  seeds 1, 2 are identical.
- **MixedFleetTightPeak seed 0 does not.** All 30 of its rows differ. Its mean
  is 30.3 ± 7.9 against the committed 32.8 ± 7.8. Paired over the seeds, the
  difference is −2.5 ± 4.9 points (p = 0.32; re-trained ahead on 10 of 30
  seeds). The cause is not known. The original run did not record its library
  versions or hardware, and the training itself is deterministic here (see
  above).
- **The summary numbers are within their confidence intervals.**
  MixedFleetTight is unchanged: 59.5 ± 3.9 for the mean of the training seeds.
  On MixedFleetTightPeak the mean of the training seeds is 33.9 ± 7.1 against
  the committed 34.7 ± 7.0. Against masked-random it is +15.3 ± 6.0 (committed
  +16.1 ± 5.8). Against `auction` it is −15.7 ± 5.7 (committed −14.9 ± 5.2).
  The README's ranges "16–17 points above masked-random, 15–16 below
  `auction`" (claim A8) therefore hold for the committed run. For this re-run
  they would read 15.3–17.3 and 15.7–15.9. The committed numbers stay as they
  are, and this file is their reproduction check.

## Re-evaluating the saved models (`--eval-only`)

```bash
PYTHONPATH=crates/waremax-gym/python python crates/waremax-gym/python/train_ppo_v1.py \
    --eval-only crates/waremax-gym/python/results/ppo_v1_models/*.json --model-dir <models> \
    --out crates/waremax-gym/python/results/ppo_v1_retrain.csv
```

The command loads each model and checks both digests. It then re-runs the 30
evaluation episodes and compares every row with the rows written at training
time: **180 of 180 rows are identical.** Against the committed `ppo_v1.csv`,
150 of 180 rows are identical. The 30 that differ are the MixedFleetTightPeak
seed 0 rows described above.

**Torch thread count matters.** The first `--eval-only` run left torch at its
default thread count (4 here, from `OMP_NUM_THREADS`) and 29 of 180 rows
differed. A different summation order flips a near-tie between candidate
robots, and the rest of the episode then diverges. The same episodes with one
thread matched exactly. `--eval-only` now uses the thread count recorded in the
manifest (1), and the 180/180 result above is with that setting.
