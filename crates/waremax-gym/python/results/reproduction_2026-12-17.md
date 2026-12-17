# Reproduction run, 2026-12-17

A fresh clone of `main` re-ran the parts of the committed v0 and v1
baselines that need no rollout, and the longer random-prefix check of the
LLM baseline, to give those numbers a receipt with recorded hardware. No
simulator or environment code changed between the original runs and this one
(the commits in between touch docs, tests, CI and result files only).

## Machine and software

- Intel Core i9-12950HX (24 threads), 62 GB RAM, Linux 7.0 x86_64 (glibc 2.43).
- Shared with other jobs: load average about 30 during the runs. Wall times
  below are upper bounds; no result depends on them.
- Python 3.13.15, numpy 2.5.5, gymnasium 1.4.0 (installed with
  `-c crates/waremax-gym/requirements/ci.txt`); Rust 1.100.1
  (`rust-toolchain.toml`); extension built with `maturin develop --release`.
- Code at commit `f2877f5` (recorded by `benchmark.py`).

## v0: every policy, 4 scenarios x 30 seeds, and the committed PPO eval seeds

```bash
PYTHONPATH=crates/waremax-gym/python python crates/waremax-gym/python/benchmark.py \
    --seeds 30 --jobs 4 --check-committed --out-dir <scratch>
```

- 720 rows, **byte-identical** to the committed `baselines_v0.csv`
  (sha256 `2d937944cd341c1aeace3cf47ff50c7e990e7f881ffec687381b78e45bcad90c` for both).
- `--check-committed`: all 16 heuristic cells of `runs.csv` (seeds
  1000–1007) match the re-run to two decimals (the table in
  [`docs/baselines.md`](../../../../docs/baselines.md#ppo-results-committed)).
- 27 s wall, 34 s CPU (4 workers).

## v1: masked-random and the five heuristics, 4 scenarios x 30 seeds

```bash
PYTHONPATH=crates/waremax-gym/python python crates/waremax-gym/python/benchmark.py --version 1 \
    --seeds 30 --jobs 4 \
    --policies random_masked,nearest_robot,least_busy,round_robin,auction,workload_balanced \
    --scenarios MixedFleetUrgent MixedFleetTight MixedFleetTightPeak MixedFleetTight30s \
    --out-dir <scratch>
```

- 720 rows. Every column except `wall_s` is identical to the matching row
  of the committed `baselines_v1.csv` (MixedFleetUrgent, MixedFleetTight,
  MixedFleetTightPeak) or `baselines_v1_hard.csv` (MixedFleetTight30s).
- The rollout rows (oracle and causal) were not re-run: their episodes took
  12.5 hours of single-process wall time in the committed run (sum of
  `wall_s` over the rollout rows of both CSVs; see
  [`docs/baselines.md`](../../../../docs/baselines.md#cost-of-the-rollout-policies)).
- 75 s wall, 239 s CPU (4 workers).

## LLM baseline: longer random prefixes on MixedFleetTight

The scripted random-prefix agent of
[`waremax_llm_baseline.py`](../../../../integrations/llm_baseline/waremax_llm_baseline.py)
with 30 and 100 decisions instead of 10, then `auction`, seeds 1000–1009:

```bash
for n in 30 100; do
  PYTHONPATH=integrations/llm_baseline:crates/waremax-gym/python python \
      integrations/llm_baseline/waremax_llm_baseline.py run --agent random \
      --label "random prefix, $n decisions" --scenarios MixedFleetTight --seeds 1000-1009 \
      --max-decisions $n --max-turns $((n*3)) \
      --csv crates/waremax-gym/python/results/llm_v1_prefix_check.csv
done
```

Rows: [`llm_v1_prefix_check.csv`](llm_v1_prefix_check.csv). Service level
minus `auction` throughout, paired by seed (mean ± 95% CI, n = 10): 30
decisions +4.7 ± 6.9, 100 decisions −5.0 ± 8.7, as stated in
[`docs/llm-agents.md`](../../../../docs/llm-agents.md#results). The earlier
run of this check was not saved; this one reproduces its numbers exactly.
No model is called.
