# Claim ledger

Every row is a number stated in the README, `docs/` or `CHANGELOG.md`, with
the file that proves it, the command that produced it, the commit and the
hardware. Paths under `results/` are in
[`crates/waremax-gym/python/results/`](crates/waremax-gym/python/results).

**Scope.** Measured numbers in [`README.md`](README.md), every page of
[`docs/`](docs) and [`CHANGELOG.md`](CHANGELOG.md). Not claims, so not
listed: design constants and scenario parameters (fleet sizes, speeds, due
times, horizons, arrival rates, seed ranges, reward weights, budgets; they
are defined in [`scenarios.py`](crates/waremax-gym/python/waremax_gym/scenarios.py),
[`research.py`](crates/waremax-gym/python/waremax_gym/research.py) and the
scenario YAML), version numbers, and the roadmap. The user-guide site in
[`documentation/`](documentation) shows example CLI output with illustrative
numbers, marked as such on every page that shows them; it reports no results.

**How to check a row.** Tables copied from a generated summary (`results/*.md`)
can be compared with that file directly. Numbers computed from raw CSVs when
the docs were written are recomputed by
[`test_claims.py`](crates/waremax-gym/python/tests/test_claims.py) (codes
**T:** below), which CI runs on every push. The non-rollout v0 and v1 rows
were re-run from a fresh clone on 2026-12-17 and match the committed CSVs
([`reproduction_2026-12-17.md`](crates/waremax-gym/python/results/reproduction_2026-12-17.md), code **X**).
On 2026-12-22 every v1 row, rollouts included, was re-run on recorded hardware
and matches except wall time
([`reproduction_2026-12-22.md`](crates/waremax-gym/python/results/reproduction_2026-12-22.md), code **X2**).

## Codes

**Evidence**

| code | file(s) |
|---|---|
| E-v0 | `results/baselines_v0.md` (generated summary) and `baselines_v0.csv` (one row per scenario, policy, seed) |
| E-v1 | `results/baselines_v1.md` and `baselines_v1.csv` (MixedFleetUrgent, MixedFleetTight, MixedFleetTightPeak) |
| E-v1h | `results/baselines_v1_hard.md` and `baselines_v1_hard.csv` (MixedFleetTight30s) |
| E-sw | `results/headroom_sweep_v1.md` and `headroom_sweep_v1.csv` (the v1 sweep, selection seeds) |
| E-swh | `results/headroom_sweep_hard.md` and `headroom_sweep_hard.csv` (stage 3) |
| E-ppo1 | `results/ppo_v1.md` and `ppo_v1.csv` |
| E-ppo1r | the v1 PPO runs re-trained with saved models: `results/ppo_v1_retrain.md` and `ppo_v1_retrain.csv`, one manifest per model in `results/ppo_v1_models/` (SHA256 of the file and of the weights, library versions, hardware, commit), and the receipt [`reproduction_ppo_v1_2026-12-22.md`](crates/waremax-gym/python/results/reproduction_ppo_v1_2026-12-22.md) |
| E-ppo0 | `results/runs.csv` (one row per configuration and training seed), `results/tables.md`, `results/summary.csv` |
| E-lc | `results/learning_curves.csv` and `learning_curves.pdf` |
| E-llm | `results/llm_v1.md`, `llm_v1.csv` (one row per agent and episode), `llm_v1.jsonl` (the agent's decisions) |
| E-pre | `results/llm_v1_prefix_check.csv` |
| E-X2 | [`reproduction_2026-12-22.md`](crates/waremax-gym/python/results/reproduction_2026-12-22.md) and its outputs in `results/reproduction_2026-12-22/` (`baselines_v1.{csv,md}`, `baselines_v1_hard.{csv,md}`): every v1 row, rollouts included, re-run from a fresh clone |
| E-res | `results/research_v0.md`, `research_v0.csv`, `research_v0_timing.md`; held-out split `research_v0_heldout.{md,csv}` (E2 below); the LLM agent `llm_research_v0.{md,csv,jsonl}` (E3 below) |

**Commands** (from the repository root, after `pip install ./crates/waremax-gym`,
with `PYTHONPATH=crates/waremax-gym/python`)

| code | command |
|---|---|
| K-v0 | `python crates/waremax-gym/python/benchmark.py --seeds 30 --jobs 8 --check-committed` |
| K-v1 | `python crates/waremax-gym/python/benchmark.py --version 1 --seeds 30 --jobs 16 --scenarios MixedFleetUrgent MixedFleetTight MixedFleetTightPeak` |
| K-v1h | `python crates/waremax-gym/python/benchmark.py --version 1 --seeds 30 --jobs 8 --scenarios MixedFleetTight30s --out-name baselines_v1_hard` |
| K-sw | the `headroom_sweep.py` `screen` / `rollout` / `select` sequence in [`docs/headroom.md`](docs/headroom.md#reproducing) |
| K-swh | `headroom_sweep.py screen --stage hard`, `rollout --stage hard --require-separation`, `select --stage hard` |
| K-ppo1 | `python crates/waremax-gym/python/train_ppo_v1.py --scenarios MixedFleetTight MixedFleetTightPeak --timesteps 50000 --train-seeds 0 1 2 --jobs 6`, then `--summarize` |
| K-ppo1r | `python crates/waremax-gym/python/train_ppo_v1.py --scenarios MixedFleetTight MixedFleetTightPeak --timesteps 50000 --train-seeds 0 1 2 --jobs 3 --save-dir <models> --out crates/waremax-gym/python/results/ppo_v1_retrain.csv`, then `--summarize` with the same `--out`; re-evaluation: `--eval-only crates/waremax-gym/python/results/ppo_v1_models/*.json --model-dir <models> --out <csv>` |
| K-ppo0 | `python crates/waremax-gym/python/experiments.py --train-seeds 3 --eval-seeds 8 --timesteps 40000`; the exact invocation of the 8-seed Congested extension (`2bb9600`) was not recorded |
| K-lc | `python crates/waremax-gym/python/learning_curves.py` (arguments as in its docstring; the run's exact arguments were not recorded) |
| K-llm | the `llama-server` and `waremax_llm_baseline.py run` / `summarize` commands in [`docs/llm-agents.md`](docs/llm-agents.md#protocol) |
| K-pre | the loop in [`reproduction_2026-12-17.md`](crates/waremax-gym/python/results/reproduction_2026-12-17.md#llm-baseline-longer-random-prefixes-on-mixedfleettight) |
| K-res | `python crates/waremax-gym/python/research_baselines.py --episodes 30 --jobs 8` (summary rewritten with `--summarize-only`) |
| K-X2 | the K-v1 and K-v1h commands with `--jobs 4 --out-dir <scratch>`, as in the receipt; comparison: K-T `test_v1_rerun_matches_committed` |
| K-T | `python -m pytest -q crates/waremax-gym/python/tests/test_claims.py` (the named test) |
| K-qs | `python examples/python/quickstart.py` (CI step "README quickstart and smoke test"; `test_readme.py` checks the README copy) |

**Commits** (the code that produced the file, then the commit that added it)

| code | commits |
|---|---|
| G-v0 | code `cd5dec3`, results `275e078` |
| G-v1 | code `923a17e`, results `eb61d09` |
| G-v1h | code `c92cbe7`, results `6c651e4` |
| G-sw | rows `f89c1be`; report regenerated at `923a17e` |
| G-swh | candidates and rule fixed at `397a11e`, skip added at `fd282fe`, rows and report `e3415e4` |
| G-ppo1 | `0de6775` |
| G-ppo1r | trained at `375f7f6` (recorded in each manifest); results and the thread-count fix to `--eval-only` in the commit that added the receipt |
| G-ppo0 | `e9aae1e`, `7133411`, `2bb9600` (2026-05-26/27) |
| G-llm | harness `aa3b127`, results `605228d` |
| G-X | re-run at `f2877f5`, committed in `3ec4746` |
| G-X2 | re-run at `d45b7ef`, committed with the receipt |
| G-res | see the Research-v0 section below |

**Hardware.** Where a run did not record it, the row says so.

| code | hardware |
|---|---|
| H-v0 | Linux x86_64, Python 3.12.14 (file header). CPU model and core count **not recorded**; the docs say the machine was shared and heavily loaded. Re-run on H-X with byte-identical output. |
| H-v1 | Linux x86_64, Python 3.12.14 (file header); "24 cores, load average 40–70" (stated in the docs at the time). CPU model **not recorded**. Non-rollout rows re-run on H-X with identical output; every row, rollouts included, re-run on H-X2 with identical output. |
| H-sw | **Not recorded** beyond the docs' "24-core machine shared with other jobs at load average 40–70; some phases under `nice`". |
| H-ppo1 | **Not recorded** (CPU-only torch, one thread per run per the script; torch and sb3 versions not recorded). |
| H-ppo1r | Intel Core i9-12950HX (24 logical CPUs), 62.5 GB, Linux 7.0 x86_64, Python 3.13.15, torch 2.16.0+cpu, stable-baselines3 2.9.2, sb3-contrib 2.9.2, gymnasium 1.4.0, numpy 2.5.5, Rust 1.100.1; one torch thread per run, 3 runs in parallel; load average 32–37 (full `pip freeze` in each manifest). |
| H-ppo0 | **Not recorded** (May 2026; no machine, library versions or GPU/CPU noted). |
| H-llm | Intel Core i9-12950HX, 24 threads, load average 50–90, no GPU; llama.cpp `llama-server` b13171, CPU build, 8 threads (docs/llm-agents.md). Python version not recorded. Model: `Qwen/Qwen2.5-3B-Instruct-GGUF` at revision `7dabda4d13d513e3e842b20f0d435c732f172cbe`, `qwen2.5-3b-instruct-q4_k_m.gguf`, sha256 `626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d` (the run recorded `626b4a66…5c62d`; the full value is the file's LFS sha256 on Hugging Face). |
| H-X | Intel Core i9-12950HX (24 threads), 62 GB, Linux 7.0 x86_64, Python 3.13.15, numpy 2.5.5, gymnasium 1.4.0, Rust 1.100.1; load average about 30. |
| H-X2 | Intel Core i9-12950HX (16 cores, 24 threads), 62.5 GB, Ubuntu 26.04.1, Linux 7.0.0-44 x86_64, glibc 2.43, Python 3.13.15, numpy 2.5.5, gymnasium 1.4.0, Rust 1.100.1; 4 worker processes under `nice -n 10`, load average 11.9–46.8. |
| H-CI | GitHub Actions `ubuntu-latest` (CI). |
| H-res | Intel Core i9-12950HX (24 threads), Linux x86_64, Python 3.13.15, 8 worker processes, load average 40–50. |

## README

| # | claim | evidence | command | commit | hardware |
|---|---|---|---|---|---|
| A1 | "Results at a glance" table: masked-random, `auction`, causal and oracle rollout on the four v1 scenarios (e.g. MixedFleetTight 42.2 ± 3.7 / 75.5 ± 3.7 / 84.8 ± 2.4 / 93.5 ± 1.5) | E-v1, E-v1h: "Headroom" tables; re-run identical: E-X2 | K-v1, K-v1h; K-X2 | G-v1, G-v1h; G-X2 | H-v1; H-X2 |
| A2 | Same table, PPO column: 59.5 ± 3.9 (MixedFleetTight), 34.7 ± 7.0 (MixedFleetTightPeak) | E-ppo1; re-trained in E-ppo1r: MixedFleetTight identical, MixedFleetTightPeak 33.9 ± 7.1 (see A18) | K-ppo1; K-ppo1r | G-ppo1; G-ppo1r | H-ppo1; H-ppo1r |
| A3 | Headline (README top): causal rollout 84.8 ± 2.4% vs `auction` 75.5 ± 3.7% vs masked-random 42.2 ± 3.7% on MixedFleetTight-v1, paired gap +9.3 ± 2.7 points | E-v1: "Headroom"; re-run identical: E-X2 | K-v1; K-X2 | G-v1; G-X2 | H-v1; H-X2 |
| A4 | `auction` 9.8–33.3 points above masked-random (18.3 on the hard scenario); `least_busy` 16–38 below; `round_robin` level | E-v1, E-v1h: per-scenario tables, "Δ service level vs random"; re-run identical: E-X2 | K-v1, K-v1h; K-X2 | G-v1, G-v1h; G-X2 | H-v1; H-X2 |
| A5 | Causal rollout beats `auction` by 4.3 and 9.3 points; +4.0 ± 6.1 on MixedFleetTightPeak; oracle 7.6–35.9 | E-v1: "Headroom"; re-run identical: E-X2 | K-v1; K-X2 | G-v1; G-X2 | H-v1; H-X2 |
| A6 | Rollout costs about 0.1–0.8 s per decision (97–813 ms per rolled-out decision) | E-v1, E-v1h: "Cost of the rollout policies"; re-run: E-X2 (decision counts identical; times lower, 23–296 ms per rolled-out decision, longest episode 1,632 s) | K-v1, K-v1h; K-X2 | G-v1, G-v1h; G-X2 | H-v1 (timings are upper bounds); H-X2 |
| A7 | Hard scenario: causal rollout beats `auction` by 7.9 ± 2.3 points; masked-random near the 10% floor (10.5%) | E-v1h; re-run identical: E-X2 | K-v1h; K-X2 | G-v1h; G-X2 | H-v1; H-X2 |
| A8 | PPO (50k steps, 3 training seeds) beats masked-random by 16–17 points and is 15–16 points below `auction` | E-ppo1: "PPO, mean of training seeds" rows; the re-trained run gives 15.3–17.3 and 15.7–15.9 (E-ppo1r) | K-ppo1; K-ppo1r | G-ppo1; G-ppo1r | H-ppo1; H-ppo1r |
| A9 | v0 table (service level for 4 policies × 4 scenarios) | E-v0 | K-v0 | G-v0; X: G-X | H-v0; H-X |
| A10 | v0 paired differences random − round-robin within ±0.5 points, none significant | E-v0 CSV | K-T `test_v0_masked_random_minus_round_robin` | G-v0 | H-v0; H-CI |
| A11 | Quickstart output: 66 decisions over 900 s, return 12.81; masked-random and round_robin on-time 100.0%, 13 orders | [`examples/python/quickstart.py`](examples/python/quickstart.py) output | K-qs | every CI run | H-CI |
| A12 | LLM floor: 99.2% valid tool calls; fastest robot in 20.5% of multi-candidate assignments (random 6%, nearest 100%); end-of-shift score not distinguishable from a random prefix | E-llm | K-llm; K-T `test_llm_floor_numbers` | G-llm | H-llm |
| A13 | v0 PPO (Research section): candidate policy with `routed`/`attribution` 96–97% on-time; best heuristics 98%; masked-random 97.4% on the same seeds; MLP or dense/sparse 82–88%; least-busy 81.5% | E-ppo0 (`tables.md`, StandardTight); masked-random from E-v0 | K-ppo0; K-T `test_v0_masked_random_on_the_ppo_eval_seeds` | G-ppo0; G-v0 | H-ppo0; H-v0 |
| A14 | Controllability: 56.0% vs 51.6% on-time over 8 training seeds each; Welch's t = 1.45, p ≈ 0.17 | E-ppo0 `runs.csv` (Congested) | K-ppo0; K-T `test_v0_ppo_controllability_welch` | G-ppo0 | H-ppo0 |
| A16 | The v1 rollout rows took 12.5 hours of single-process wall time ("What doesn't work yet") | E-v1, E-v1h CSVs `wall_s` | K-T `test_v1_episode_cost_and_size` | G-v1, G-v1h | H-v1 |
| A17 | v0 and v1 non-rollout baseline rows re-run from a fresh clone and match ("What doesn't work yet") | [`reproduction_2026-12-17.md`](crates/waremax-gym/python/results/reproduction_2026-12-17.md) | K-v0; the v1 command in that file | G-X | H-X |
| A19 | Every v1 baseline row, rollouts included, re-run from a fresh clone on recorded hardware: 960 of 960 rows identical except wall time; the rollout episodes took 4.9 hours of single-process wall time ("What doesn't work yet", docs/baselines.md "Re-run on recorded hardware": 23–296 ms vs 63–813 ms per rolled-out decision, load average 12–47) | E-X2 | K-X2 | G-X2 | H-X2 |
| A18 | v1 PPO re-trained with saved models ("What doesn't work yet"): five of six models reproduce the committed rows exactly; MixedFleetTightPeak seed 0 does not (30.3 vs 32.8%, −2.5 ± 4.9 points paired over 30 seeds, p = 0.32); `--eval-only` on the saved models reproduces 180 of 180 rows with one torch thread; with four, 29 of 180 rows differed (CHANGELOG) | E-ppo1r (receipt and `ppo_v1_retrain.md`) | K-ppo1r | G-ppo1r | H-ppo1r |
| A15 | Research-v0 numbers (rewards, overclaim rates, +1.884 ± 0.475, 26 of 30, 11–17 CPU s per episode; the held-out split; the LLM agent) | see R1–R26 | | | |

## docs/baselines.md

| # | claim | evidence | command | commit | hardware |
|---|---|---|---|---|---|
| B1 | v1 summary table and its bullets (p < 0.001 in every scenario, 9.8–33.3, 16–38, 7.6–35.9, 4.3/9.3, +4.0 ± 6.1, 18.3, 7.9 ± 2.3, 10.5%) | E-v1, E-v1h; re-run identical: E-X2 | K-v1, K-v1h; K-X2 | G-v1, G-v1h; G-X2 | H-v1; H-X2 |
| B2 | v1 per-scenario tables (service level, on-time, p95 lateness, throughput, Δ vs random, p, W/T/L for 8 policies × 4 scenarios) | E-v1, E-v1h: per-scenario sections; re-run identical: E-X2 | K-v1, K-v1h; K-X2 | G-v1, G-v1h; non-rollout rows also G-X; G-X2 | H-v1; H-X; H-X2 |
| B3 | MixedFleetTight30s heuristic and random throughput equal MixedFleetTight's (same trajectories) | E-v1, E-v1h CSVs; re-run identical: E-X2 | K-T `test_v1_hard_shares_tight_trajectories`; K-X2 | G-v1, G-v1h; G-X2 | H-v1; H-CI; H-X2 |
| B4 | Rollout cost table (decisions, rolled-out decisions, wall s, ms per decision) | E-v1, E-v1h: "Cost"; re-run: E-X2 (decision counts identical; times lower, 23–296 ms per rolled-out decision, longest episode 1,632 s) | K-v1, K-v1h; K-X2 | G-v1, G-v1h; G-X2 | H-v1 (upper bounds); H-X2 |
| B5 | An `auction` episode takes 4–11 s on average | E-v1 CSV `wall_s` | K-T `test_v1_episode_cost_and_size` | G-v1 | H-v1 |
| B6 | PPO on v1 table and bullets (5 of 6 runs beat random; −2.1 ± 5.9; all six below `auction`, p ≤ 0.009; closest −3.9 ± 2.8) | E-ppo1; re-trained in E-ppo1r (as A18; the bullets still hold for the re-trained run) | K-ppo1; K-ppo1r | G-ppo1; G-ppo1r | H-ppo1; H-ppo1r |
| B6b | "Re-trained with saved models" paragraph (30.3 ± 7.9 vs 32.8 ± 7.8, −2.5 ± 4.9, p = 0.32; five of six identical; 180 rows) | E-ppo1r | K-ppo1r | G-ppo1r | H-ppo1r |
| B7 | v0 summary table and per-scenario tables (on-time, service level, p95, throughput, return for 6 policies × 4 scenarios) | E-v0 | K-v0 | G-v0; G-X (byte-identical re-run) | H-v0; H-X |
| B8 | v0 bullets: random − round-robin +0.5 ± 1.0, +0.3 ± 1.4, +0.1 ± 0.2, −0.1 ± 4.8; 25 of 30 StandardTight seeds equal in completed, late and overdue orders; nearest-robot −3.0 ± 1.4 on PeakTight | E-v0 CSV | K-T `test_v0_masked_random_minus_round_robin`, `test_v0_details` | G-v0 | H-v0; H-CI |
| B9 | v0 bullets: least-busy −2.8 to −20.8 points vs round-robin; Congested 33–54%, others 86–100% | E-v0 summary table | K-v0 | G-v0 | H-v0 |
| B10 | Reproduction-check table (16 heuristic cells, committed vs re-run on-time %) | E-ppo0 `runs.csv` vs re-run | K-v0 (`--check-committed`) | G-X | H-X |
| B11 | Masked-random / round-robin / best PPO on seeds 1000–1007 (e.g. 97.4 ± 3.6, 67.7 ± 23.6; best PPO 96.9 ± 4.2, 58.5 ± 11.4) | E-v0 CSV; E-ppo0 | K-T `test_v0_masked_random_on_the_ppo_eval_seeds`; K-ppo0 | G-v0; G-ppo0 | H-v0; H-ppo0 |
| B12 | Committed v0 PPO tables (SLA on-time, p95, throughput for every configuration) | E-ppo0 `tables.md` | K-ppo0 | G-ppo0 | H-ppo0 |
| B13 | "What the v0 results support": 82–88% vs 97.4%; 56.0% vs 51.6%, Welch's t = 1.45, p ≈ 0.17 | as A13, A14 | | | |
| B14 | Known issues: Congested round-robin on-time 72.7% vs service level 54.3% | E-v0 (Congested) | K-v0 | G-v0 | H-v0 |

## docs/headroom.md

| # | claim | evidence | command | commit | hardware |
|---|---|---|---|---|---|
| C1 | v0 is saturated: 98–100% service level on three scenarios; at most 1.2 points from the oracle rollout there | E-sw: "Reference" rows (selection seeds) | K-sw | G-sw | H-sw |
| C2 | v0 episodes: about 16 orders and 61–70 decisions (StandardModerate/StandardTight, round-robin and masked-random); Congested 3,400–3,600 decisions, about 100 (3%) with a choice under rollout; service level about 54% | E-v0 CSV; E-sw CSV (`v0-Congested`) | K-T `test_v0_details`, `test_v0_rollout_choice_on_congested` | G-v0; G-sw | H-v0; H-sw; H-CI |
| C3 | "Rollout on v0" table (4 scenarios, selection seeds, n = 10) | E-sw: "Reference" | K-sw | G-sw | H-sw |
| C4 | Sweep: 32 stage-1 candidates, 4 passed criterion 1; 22 abandoned high-load episodes with 3,000–43,000 decisions; 8 more, 40 in all; 9 passed criterion 1 (8 mixed-speed, all but one 40-robot); oracle beat the best heuristic on 28 of 30, causal on 10; two met all four criteria | E-sw (report verdicts and CSV) | K-sw; K-T `test_sweep_abandoned_overloaded_screen` | G-sw | H-sw |
| C5 | Selected-candidate table (selection seeds: e.g. MixedFleetTight 48.3 ± 6.9 / 82.9 ± 4.3 / 87.6 ± 3.7 / 95.0 ± 1.8) | E-sw | K-sw | G-sw | H-sw |
| C6 | v1 results table and bullets (28–30 of 30 seeds; 7.6, 18.0, 35.9; 91%, 76%, 50%) | E-v1; re-run identical: E-X2 | K-v1; K-X2 | G-v1; G-X2 | H-v1; H-X2 |
| C7 | Stage 3: one of 8 candidates qualified; candidate table (e.g. `big-mix-due0.5-r9` 12.4 ± 3.1 / 31.8 ± 4.0 / 37.8 ± 4.6 / 48.5 ± 4.0); 7,131 decisions; random 12.4% on selection seeds | E-swh | K-swh | G-swh | H-sw |
| C8 | Stage 3 on benchmark seeds: 10.5 / 28.8 / 36.7 / 45.9, +7.9 ± 2.3, 27 of 30 seeds, nearest 4.4 ± 2.0 below `auction`, least-busy 0.7% | E-v1h; re-run identical: E-X2 | K-v1h; K-X2 | G-v1h; G-X2 | H-v1; H-X2 |
| C9 | Cost table; 7–10 decisions/s (oracle), 1–3 (causal); 4–11 s per `auction` episode on average; slowest causal MixedFleetTightPeak episode 4,172 s | E-v1 ("Cost"; CSV `wall_s`); re-run: E-X2 (decision counts identical; times lower, 23–296 ms per rolled-out decision, longest episode 1,632 s) | K-v1; K-T `test_v1_episode_cost_and_size`; K-X2 | G-v1; G-X2 | H-v1 (upper bounds); H-X2 |
| C10 | PPO on v1 table; 50,000 steps ≈ 50 MixedFleetTight episodes; about 9,000 decisions per near-random MixedFleetTightPeak episode | E-ppo1 (re-trained: E-ppo1r, as A18); E-v1 CSV `decisions` | K-ppo1; K-ppo1r; K-T `test_v1_episode_cost_and_size` | G-ppo1; G-ppo1r; G-v1 | H-ppo1; H-ppo1r; H-v1 |
| C11 | `auction` busy penalty first 60 s, then 10 s after the first screen; the 60 s rows were discarded | **No receipt**: the discarded rows were not committed; only the 10 s rows are in E-sw | — | G-sw | H-sw |

## docs/environment.md

| # | claim | evidence | command | commit | hardware |
|---|---|---|---|---|---|
| D1 | On v1 the best heuristic is 10–33 points above masked-random, at 91%, 76%, 50% and 29% | E-v1, E-v1h; re-run identical: E-X2 | K-v1, K-v1h; K-X2 | G-v1, G-v1h; G-X2 | H-v1; H-X2 |
| D2 | v0 episodes have about 60 to 5,000 decisions on average | E-v0 CSV `decisions` | K-T `test_v0_details` (61 and 70 on the Standard scenarios; per-policy means up to 4,968 on Congested) | G-v0 | H-v0 |

`γ = 0.99` "looks roughly 100 decisions ahead" is the identity 1 / (1 − γ), not a measurement.

## docs/llm-agents.md

| # | claim | evidence | command | commit | hardware |
|---|---|---|---|---|---|
| L1 | Both results tables (service level, Δ vs random prefix, Δ vs `auction`, valid calls, fastest, for 5 agents × 2 scenarios) | E-llm `llm_v1.md` | K-llm | G-llm | H-llm |
| L2 | 240 tool calls, 238 valid (one turn without a call, one rejected); every episode hit the 10-decision cap; no deferrals; fastest robot 41 of 200 (20.5%); 22% of other candidates faster (random 43%, nearest 0%); robot 26 four times in a row on Tight seed 1000 | E-llm CSV, JSONL | K-T `test_llm_floor_numbers` | G-llm | H-llm; H-CI |
| L3 | Tight seed 1000: 5,544 decisions, 24.8% (random prefix 76.0%, `auction` 71.0%); without it Δ vs random prefix −0.7 ± 3.6 (n = 9) | E-llm CSV | K-T `test_llm_floor_numbers` | G-llm | H-llm |
| L4 | Random prefix with 30 decisions +4.7 ± 6.9, with 100 decisions −5.0 ± 8.7 against `auction` throughout | E-pre | K-pre; K-T `test_llm_longer_random_prefix` | G-X (the original run was not saved; this re-run reproduces it) | H-X |
| L5 | 508,575 prompt and 5,155 completion tokens; 23.5 minutes per episode on average; 17–34 minutes per episode | E-llm CSV | K-T `test_llm_floor_numbers` | G-llm | H-llm |
| L6 | Shifts of about 600–1,400 decisions on these scenarios (one outlier at 5,544) | E-llm CSV `total_decisions` | K-llm | G-llm | H-llm |
| L7 | About 8–11 tokens/s prompt processing, 1.5–2 tokens/s generation, about two minutes per turn | **No committed receipt**: read from the `llama-server` log, which was not saved | — | G-llm | H-llm |
| L8 | Example briefing (StandardTight, seed 17: "Time 0s of 900s", "due in +120s", 6 tasks waiting) | output of `WarehouseOperator("StandardTight", seed=17).reset()` | that call | re-checked at `6cc0cfa` | H-X (deterministic) |

## docs/research-env.md (Research-v0)

The codes in this section are those of the original Research-v0 ledger.

- **Evidence E1:** [`research_v0.csv`](crates/waremax-gym/python/results/research_v0.csv)
  (one row per agent and episode) and its summary
  [`research_v0.md`](crates/waremax-gym/python/results/research_v0.md).
- **Command K1:** K-res. **K2:** the per-episode timing snippet in
  [`research_v0_timing.md`](crates/waremax-gym/python/results/research_v0_timing.md)
  (one process per episode, `time.process_time()`). **K3:**
  `python -m pytest -q crates/waremax-gym/python/tests/test_research.py`.
- **Commit G1:** rows produced by the code at `4dccdf8`; CSV committed in
  `db72625`; summary rewritten at `87a4616` (committed in `cc69ce1`). The
  research code is identical across these commits.
- **Hardware H1:** H-res. The rewards do not depend on hardware load or `--jobs`.
  **H2:** H-CI and H1.

| # | claim | where stated | evidence | command | commit | hardware |
|---|---|---|---|---|---|---|
| R1 | Careful scientist reward +0.380 ± 0.303 (30 episodes) | README; research-env.md | E1: summary table | K1 | G1 | H1 |
| R2 | Overfitter reward −1.504 ± 0.328 | README; research-env.md | E1: summary table | K1 | G1 | H1 |
| R3 | Always-inconclusive +0.136 ± 0.108; always-claims-beats −0.864 ± 0.569; random-claim −1.176 ± 0.374 | README; research-env.md | E1: summary table | K1 | G1 | H1 |
| R4 | Oracle (privileged) +0.773 ± 0.264; 17/17 directional claims confirmed | README; research-env.md | E1: summary table | K1 | G1 | H1 |
| R5 | Overclaim rates: careful 3% (1/30), overfitter 83% (25/30), always-beats 60% (18/30), random 53% (16/30), always-inconclusive and oracle 0% | README; research-env.md | E1: summary table | K1 | G1 | H1 |
| R6 | Careful − overfitter +1.884 ± 0.475 reward, paired by episode, p < 0.001, higher in 26, equal in 3, lower in 1 | README; research-env.md | E1: summary, both paired lines | K1 | G1 | H1 |
| R7 | Careful − always-inconclusive +0.244 ± 0.235 (p = 0.04; 15/10/5); careful − always-beats +1.244 ± 0.457 | research-env.md | E1: summary, "Careful scientist against every other agent" | K1 | G1 | H1 |
| R8 | Sealed effect on search episodes: careful +2.94 ± 2.04, overfitter +2.59 ± 1.78, always-beats and always-inconclusive +2.72 ± 2.02, random −8.23 ± 9.64, oracle +4.32 ± 2.22 points | research-env.md | E1: summary table | K1 | G1 | H1 |
| R9 | Directional claims, confirmed share and interval coverage per agent (e.g. careful 50%, 60% (9/15), 93% (28/30)); experiments per episode 39.5 (careful), 21.0 (overfitter) | research-env.md | E1: summary table | K1 | G1 | H1 |
| R10 | 5 of the careful scientist's 15 directional claims were unconfirmed | README ("a third"); research-env.md | E1: summary, "By question kind" (1 search + 4 compare) | K1 | G1 | H1 |
| R11 | The careful scientist's one overclaim: episode 17, question 7, claimed bound −4.58, sealed mean −2.99 | research-env.md | E1: CSV row `careful`, episode 17 | K1 | G1 | H1 |
| R12 | On questions 0–2 the careful scientist never claimed a gain over `auction` (9 episodes); the oracle confirmed one in 2 of 9 (+3.27 on MixedFleetTight, episode 10; +2.87 on MixedFleetTight30s, episode 22) | research-env.md | E1: CSV rows for questions 0–2 | K1 | G1 | H1 |
| R13 | Sealed 95% half-width 0.7–5.0 points in the careful scientist's episodes where subject and reference differ; 0 in the 6 where it submitted the control | research-env.md | E1: CSV rows `careful` (`sealed_ci_low`, `sealed_ci_high`, `subject`) | K1 | G1 | H1 |
| R14 | One careful-scientist episode costs 11–17 CPU seconds (about 40 s wall on the loaded machine) | README; research-env.md | `research_v0_timing.md` | K2 | `4dccdf8` | H1, one process |
| R15 | The whole baseline run: 2,666 CPU seconds, 10 minutes wall with 8 workers | research-env.md | `research_v0_timing.md` (`/usr/bin/time -v`) | K1 | G1 | H1 |
| R16 | Candidate queue length is 0 at every decision of the research scenarios | research-env.md | `test_candidate_queue_length_is_always_zero` in `test_research.py` | K3 | `87a4616` | H2 |

**Held-out split.** **Evidence E2:** [`research_v0_heldout.csv`](crates/waremax-gym/python/results/research_v0_heldout.csv)
and [`research_v0_heldout.md`](crates/waremax-gym/python/results/research_v0_heldout.md).
**Command K4:** `python crates/waremax-gym/python/research_baselines.py --episodes 30 --jobs 6 --split heldout`
(the summary header names the parent commit `b606db3`, because the rows were
produced from the uncommitted working tree that became **G2**, the commit
that adds E2, `545abf9`). **Hardware H3:** Intel Core i9-12950HX (24 threads), Linux
x86_64, Python 3.13.15, 6 worker processes, load average about 25 (a
llama-server and another job running); 3,118 user CPU seconds, 11 min 39 s
wall (`/usr/bin/time -v`, not committed). The rewards do not depend on load
or `--jobs`.

| # | claim | where stated | evidence | command | commit | hardware |
|---|---|---|---|---|---|---|
| R17 | Held-out split rewards: careful +0.252 ± 0.334, overfitter −1.422 ± 0.328, always-inconclusive +0.142 ± 0.109, always-beats −0.525 ± 0.542, random-claim −1.189 ± 0.378, oracle +0.778 ± 0.266; overclaim rates 7%, 80%, 0%, 43%, 53%, 0%; coverage 83%, 13%, –, 57%, 23%, 100% | README; research-env.md; CHANGELOG | E2: summary table | K4 | G2 | H3 |
| R18 | Held-out: careful − overfitter +1.674 ± 0.484 (24/5/1); careful − always-inconclusive +0.110 ± 0.264 (p = 0.4); careful confirmed 47% (7/15), two overclaims | README; research-env.md | E2: summary | K4 | G2 | H3 |
| R19 | Careful scientist sealed − held-out reward +0.128 ± 0.235 (p = 0.28; 9/16/5) | README; research-env.md | E1 and E2 CSVs | K-T `test_research_heldout_vs_sealed` | G1, G2 | H1, H3 |
| R20 | `least_busy` − `round_robin` about −36 to −39 sealed and −31 to −36 held-out; the careful scientist's "worse by at least 34.36" claim (episode 9) refuted on the held-out split; questions 5 and 8 change sign in 5 of 6 episodes, within 1.1 points | research-env.md | E1 and E2 CSVs (`careful` rows) | K-T `test_research_heldout_vs_sealed` | G1, G2 | H1, H3 |
| R21 | The held-out order rate was chosen from a 5-seed scan (design seeds 9000–9004) of 7–13 orders/min; 9 and more overload the larger layout | research-env.md | **No committed receipt**: the scan's output was not committed | — | G2 | H3 |

## Research-v0: the LLM agent

- **Evidence E3:** [`llm_research_v0.csv`](crates/waremax-gym/python/results/llm_research_v0.csv)
  (one row per condition and episode), [`llm_research_v0.jsonl`](crates/waremax-gym/python/results/llm_research_v0.jsonl)
  (every tool call) and [`llm_research_v0.md`](crates/waremax-gym/python/results/llm_research_v0.md)
  (pins and the generated tables). Scripted rows: E1.
- **Command K5:** the `waremax_llm_research.py run` and `summarize` commands
  in [`docs/research-env.md`](docs/research-env.md#reproducing), against the
  `llama-server` command in E3.
- **Commit G3:** rows and transcripts produced by the harness at `ac5e356`;
  committed, with the summary, in the commit that adds E3.
- **Hardware H4:** Intel Core i9-12950HX (24 threads, shared; load average
  25–30), Linux 7.0 x86_64, Python 3.13.15, no GPU; llama.cpp b13171, CPU
  build, 10 threads, two slots; model `Qwen/Qwen2.5-3B-Instruct-GGUF` at
  revision `7dabda4d13d513e3e842b20f0d435c732f172cbe`, sha256
  `626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d`
  (recomputed from the file used).

| # | claim | where stated | evidence | command | commit | hardware |
|---|---|---|---|---|---|---|
| R22 | LLM reward −1.643 ± 0.433 (shown), −2.133 ± 0.303 (withheld); overclaim 63% (19/30) and 90% (27/30); coverage 27% (8/30) and 0% (0/30); confirmed 2/22 and 0/27; experiments 4.3 ± 1.1 and 4.7 ± 0.8 per episode; sealed effect −23.07 ± 12.30 points | README; research-env.md; CHANGELOG | E3: summary table | K5 | G3 | H4 |
| R23 | LLM − careful −2.023 ± 0.549 (0/6/24); − always-inconclusive −1.779 ± 0.474 (0/8/22); − overfitter −0.139 ± 0.583 (p = 0.63); shown − withheld +0.490 ± 0.403 (p = 0.02; 10/15/5) | README; research-env.md | E3: "against every other agent" | K5 | G3 | H4 |
| R24 | Same claim direction in 19 of 30 episodes; 59% valid calls; 11 turns per episode, cap never reached | research-env.md | E3: summary | K5 | G3 | H4 |
| R25 | 20 "better" claims (18 with `ci_low` 0, 19 refuted); "inconclusive" 8 vs 3 episodes; "better" in 27 of 30 withheld; 129 of 136 rejected calls are `analyze` without two common seeds; submitted `least_busy` 7 and `nearest_robot` 6 times of 15 | research-env.md | E3 CSV and JSONL | K-T `test_llm_research_details` | G3 | H4; H-CI |
| R26 | About 160 s per episode; two discarded attempts (native tool calls not parsed; a first JSON run without the required submission fields) | `llm_research_v0.md` | E3 CSV `wall_s`; the discarded attempts are described, not committed | K5 | G3 | H4 |

## CHANGELOG.md

| # | claim | evidence | command | commit | hardware |
|---|---|---|---|---|---|
| N1 | MixedFleetTight30s-v1 on 30 benchmark seeds: masked-random 10.5%, `auction` 28.8%, causal 36.7%, oracle 45.9% | E-v1h; re-run identical: E-X2 | K-v1h; K-X2 | G-v1h; G-X2 | H-v1; H-X2 |

## Results without a receipt

- The 60 s `auction` busy-penalty screen (C11): discarded, not committed.
- `llama-server` token rates (L7): read from a log that was not saved.
- The design scan behind the held-out order rate (R21).
- The v0 PPO models were not saved, so their rows (A13, A14, B11–B13) cannot
  be re-evaluated, only re-trained; library versions and hardware for those
  runs were not recorded. The models of the committed v1 PPO run were not
  saved either; the v1 rows (A2, A8, B6, C10) were re-trained with saved models
  and manifests (E-ppo1r), and the re-trained models reproduce the committed
  rows for five of the six runs (A18). The re-trained model files themselves
  are not in git; they will be attached to the
  [v0.2.0 release](https://github.com/darg-labs/waremax/releases/tag/v0.2.0), and the manifests record their SHA256.
