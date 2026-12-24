# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.0] - 2026-12-24

### Added

- Inspect AI: a `waremax` task with the operator tools and a scorer re-checked by replay (`integrations/inspect/`) (#31). CI runs it with Inspect's offline `mockllm` model in its own venv, locked by `crates/waremax-gym/requirements/inspect.txt` (inspect_ai caps fsspec below the shared CI lock).
- README: a "More from Darg Labs" section linking related projects, their docs and the org discussions, and links to the integrations and the contributor track near the top.
- A Colab quickstart notebook (`examples/notebooks/quickstart.ipynb`): seeded `Waremax/MixedFleetTight-v1` episodes with masked-random and the `auction` heuristic, with a Colab badge in the README and on the docs site, and a `notebook` CI workflow that executes it (on changes, weekly and on demand).
- RLlib and CleanRL-style PPO examples (`examples/python/rllib_ppo.py`, `examples/python/cleanrl_ppo.py`, `docs/rl-libraries.md`): `ray.tune.register_env` with RLlib's action-masking module, and a single-file masked PPO; pinned CPU lock `requirements/rl.txt`; a CI job runs both for a few updates (plumbing only, no measured result).

### Changed

- The web front end and API server Dockerfiles no longer hard-code the old
  hosted addresses: the front end takes the API URL as a build argument
  (`--build-arg PUBLIC_API_URL=...`, default `http://localhost:8080`), the
  Astro `site` comes from an optional `SITE_URL`, and `docker/Dockerfile.api`
  documents `WAREMAX_CORS_ORIGINS` (it set a misspelled variable the server
  never read, so CORS behaviour is unchanged). The API reference says to run
  your own `waremax-api-server`. Documentation stays at
  https://darg-labs.github.io/waremax/.
- `CITATION.cff` now carries the release version, its release date and the documentation site URL.

## [0.2.1] - 2026-12-24

A packaging and licensing release. The simulator, environments and results
are unchanged.

### Fixed

- The root `waremax` package declares its licence (MIT, inherited from the
  workspace), repository and description; it had none.
- Every crate, the `waremax-gym` sdist and wheel and the `waremax-openenv`
  sdist and wheel now carry the licence text (none did). `waremax-openenv`
  declares `license-files` and requires setuptools 77 or later, the first
  release that reads a PEP 639 licence string.
- Both frontends declare `"license": "MIT"`; `apps/frontend` is marked private
  (it is a site, not an npm package).
- The getting-started article clones from `darg-labs/waremax`.

### Changed

- README: results, PPO manifests and the PPO model files on the v0.2.0 release
  are MIT, like the code. CI checks dependency licences with `cargo deny`.
- Frontend dependencies: TypeScript 7.1.2 and Pinia 4.1.1 in both frontends
  (#33, #34, #35, #36), and the `apps/frontend` container builds on
  `node:26-alpine` (#15). The OpenEnv CI pin is `openenv` 1.1.0 (#37).

## [0.2.0] - 2026-12-22

The first release tagged in git. The workspace and Python package versions
move from 0.1.0 to 0.2.0 because 0.1.0 is already on crates.io (published
2026-02-06 from an earlier tree). Nothing in 0.2.0 is published to crates.io
or PyPI; build from source as the README describes.

### Added
- The six re-trained v1 PPO models (MixedFleetTight and MixedFleetTightPeak,
  training seeds 0–2) are attached to the GitHub release as assets, with
  their JSON manifests; the SHA256 of each zip matches `model_sha256` in its
  committed manifest.
- A second reproduction receipt (`results/reproduction_2026-12-22.md`,
  [#43](https://github.com/darg-labs/waremax/issues/43)): both
  v1 benchmark commands re-run in full from a fresh clone on a recorded
  machine (i9-12950HX), rollouts included. All 960 rows are identical to the
  committed CSVs except wall time; the rollout episodes took 4.9 hours of
  single-process time (12.5 in the committed run).
- PPO models can be saved and re-evaluated
  ([#42](https://github.com/darg-labs/waremax/issues/42)): `train_ppo_v1.py --save-dir`
  writes each model with a JSON manifest (SHA256 of the file and of the
  weights, `pip freeze`, Python, CPU, RAM and git commit; `model_store.py`),
  and `--eval-only` reloads the models, checks the digests and re-runs the
  benchmark-seed evaluation. `train_ppo.py` and `experiments.py` gained
  `--save-dir`. The v1 PPO runs were re-trained with it
  (`results/reproduction_ppo_v1_2026-12-22.md`, manifests in
  `results/ppo_v1_models/`): five of six models reproduce the committed rows
  exactly; MixedFleetTightPeak seed 0 scores 30.3% against 32.8% (−2.5 ± 4.9
  points paired, p = 0.32). `--eval-only` reproduces 180 of 180 rows with one
  torch thread; with four, 29 rows change.
- The user guide in `documentation/` is published at
  https://darg-labs.github.io/waremax/
  ([#40](https://github.com/darg-labs/waremax/issues/40)) by `.github/workflows/docs.yml`, which
  builds it with `mkdocs build --strict` (pinned in
  `documentation/requirements.txt`) on every push and pull request and
  deploys it from `main`. Its nav now points at the pages that exist.
- The first LLM agent on Research-v0: Qwen2.5-3B-Instruct (Q4_K_M) through
  the research harness with schema-constrained JSON actions, 30 episodes,
  with its experiment results shown and withheld (the control). Reward
  −1.643 ± 0.433 shown and −2.133 ± 0.303 withheld (careful scientist
  +0.380); overclaim rate 63% and 90%. Rows, transcripts and pins in
  `results/llm_research_v0.{csv,jsonl,md}`. The harness gained
  `--action-format json`, `--evidence withheld`, `--turn-notice`, JSONL
  transcripts and `summarize`.
- Research-v0 held-out split (experimental): `ResearchSession(split="heldout")`,
  `Waremax/ResearchHeldout-v0` and `research_baselines.py --split heldout`
  verify claims on a held-out variant of each scenario (the `high_load`
  layout at 8 orders/min) and on held-out seeds 8000–8999, which no
  experiment can reach; `test_research.py` enforces it. Scripted baselines
  on it: careful scientist +0.252 ± 0.334, overfitter −1.422 ± 0.328
  (`results/research_v0_heldout.{csv,md}`). `Waremax/Research-v0` and its
  numbers are unchanged.
- `CLAIMS.md` now covers every number in the README, `docs/` and this
  changelog (v0/v1 baselines, headroom sweeps, PPO, the LLM floor,
  Research-v0), with evidence file, command, commit and hardware, and lists
  the numbers that have no receipt. `test_claims.py` recomputes the derived
  numbers from the committed CSVs.
- A seed split for v0/v1 (`docs/baselines.md#seed-split`) and
  `test_seed_split.py`, which fails if the headroom sweep or a training
  script reads the benchmark seeds 1000–1029.
- `rust-toolchain.toml` (1.100.1, the version CI uses; the MSRV job keeps
  1.89) and Python constraints in `crates/waremax-gym/requirements/`
  (`ci.txt`, which CI installs from, and `train.txt`).
- A reproduction receipt (`results/reproduction_2026-12-17.md`): the v0
  baselines re-run byte-identical, and the v1 heuristic and masked-random rows
  identical except wall time; the longer random-prefix check of the LLM
  baseline is re-run and committed (`results/llm_v1_prefix_check.csv`).
- README: a one-line thesis, the headline result with its receipt, and a map
  of every top-level path.

- `Waremax/Research-v0` (experimental): an environment whose output is a
  claim. The agent runs up to 40 experiments on selection seeds
  (2000–2999) with named heuristics or a weighted scoring rule, then
  submits a policy and a claim that the world checks on 30 sealed seeds
  (7000–7999, drawn at submission) against `auction` and masked-random:
  confirmed +1, overclaim −2, inconclusive 0, plus the sealed effect for
  search questions. Gymnasium env, text tools (`ResearchSession`), an LLM
  harness (`integrations/llm_baseline/waremax_llm_research.py`, scripted
  tests only), tests that experiments never reach sealed seeds, and six
  scripted baselines over 30 episodes (`research_baselines.py`,
  `results/research_v0.{csv,md}`). See `docs/research-env.md`.
- `CLAIMS.md`, a claim ledger (Research-v0 numbers at first), and a
  "What doesn't work yet" section in the README.
- `Waremax/MixedFleetTight30s-v1`, a hard-band v1 scenario (every order due
  30 s after arrival), selected by a separate sweep stage under the v1 rule
  without its amendment (`headroom_sweep.py --stage hard`,
  `results/headroom_sweep_hard.{csv,md}`). On 30 benchmark seeds:
  masked-random 10.5%, `auction` 28.8%, causal rollout 36.7%, oracle rollout
  45.9% (`results/baselines_v1_hard.{csv,md}`). `benchmark.py --version 1`
  gains `--scenarios` and `--out-name`.
- `integrations/llm_baseline`: a harness that drives the operator tool
  interface with any OpenAI-compatible chat endpoint (temperature 0, committed
  prompt), with tool-call validity accounting and scripted baselines; tested in
  CI against a fake endpoint. A first result, reported as a floor:
  Qwen2.5-3B-Instruct (Q4_K_M) on MixedFleetUrgent-v1 and MixedFleetTight-v1,
  seeds 1000–1009, first 10 decisions (`results/llm_v1.{csv,jsonl,md}`). See
  `docs/llm-agents.md`.
- `-v1` Gymnasium IDs: scenarios selected for dispatching headroom by an
  auditable sweep (`headroom_sweep.py`, `results/headroom_sweep_v1.{csv,md}`),
  with the v1 observation layout (robot speed, estimated travel time, a finer
  due-time feature) and busy-aware `auction` / `workload_balanced`. The `-v0`
  IDs and their trajectories are unchanged. See `docs/headroom.md`.
- Simulator snapshots: `SimulationRunner::try_clone`, `step`, `run_until`, and
  `clone_box` on the policy and distribution traits. `RlEnv` / `WaremaxAllocEnv`
  gain `snapshot`, `restore`, `fork` and `rollout` (opt-in, `snapshots=True`);
  restoring reproduces the original continuation bit-for-bit.
- `waremax_gym.RolloutPolicy`: one-step rollout over a base heuristic on the
  true future (oracle) or on resampled futures, used as a search-based reference
  in the v1 baselines.
- Scenario levers: per-robot speeds (`robot_speeds`), a fraction of urgent orders
  with their own due time (`urgent_fraction`, `urgent_due_minutes`), the task
  priority policy (`priority_policy`) and `consider_busy_robots`, which lets
  `auction` and `workload_balanced` weigh robots that are still busy (if one
  wins, the task waits for it instead of going to a worse idle robot).
- `benchmark.py --version 1`: every heuristic, masked-random and the rollout
  references on the v1 scenarios, with paired t-tests against masked-random
  (`results/baselines_v1.{csv,md}`); `train_ppo_v1.py` for short MaskablePPO
  runs on the v1 IDs (`results/ppo_v1.{csv,md}`). On the v1 scenarios busy-aware
  `auction` beats masked-random by 9.8–33.3 service-level points and the oracle
  rollout beats `auction` by 7.6–35.9; see `docs/baselines.md`.
- `docs/headroom.md`: why v0 does not separate dispatchers, how the v1 scenarios
  were selected, and what the rollout reference does and does not show.
- Versioned Gymnasium IDs `Waremax/<Scenario>-v0` for a smoke-test scenario and the
  four benchmark scenarios (StandardModerate, StandardTight, PeakTight, Congested),
  registered on `import waremax_gym`.
- `waremax-gym` is now an installable mixed Rust/Python package
  (`pip install ./crates/waremax-gym`) that ships the Gymnasium wrapper.
- Environment contract documentation (`docs/environment.md`) and baseline results
  for every heuristic and a masked-random policy over 30 held-out seeds
  (`docs/baselines.md`, `crates/waremax-gym/python/benchmark.py`).
- Heuristic delegation in the RL seam (`ActionMsg::Heuristic`): delegating every
  decision reproduces the pure heuristic run exactly.
- Raw decision context (candidates, task, open orders) alongside the numeric
  observation; `service_level`, `orders_open` and `orders_open_overdue` in the
  final metrics.
- Experimental LLM-agent interface: `waremax_gym.WarehouseOperator` (text tools,
  replayable action logs), an OpenEnv MCP server (`integrations/openenv`) and a TRL
  `environment_factory` adapter (`integrations/trl`). See `docs/llm-agents.md`.
- pytest suites (Gymnasium `check_env`, determinism, operator replay, OpenEnv
  end-to-end), CI jobs for them, an MSRV job (Rust 1.89) and a Python 3.10/3.13
  matrix.
- `CITATION.cff`, `CODE_OF_CONDUCT.md` and a private security reporting route.
- Added after 0.1.0, before this changelog was maintained: the `waremax-rl`
  control seam, the PyO3 Gymnasium environment, the sparse/dense/attribution/routed
  reward modes, MaskablePPO training scripts and the committed experiment grid.

### Changed
- `waremax --version` reports the crate version from `Cargo.toml` instead of a
  hard-coded string (part of
  [#61](https://github.com/darg-labs/waremax/issues/61)).
- Resetting mid-episode no longer round-trips every remaining decision.
- Building an RL env for a fleet larger than 64 robots raises instead of silently
  truncating the candidate list.
- Unseeded `reset()` calls follow the last explicit seed (Gymnasium semantics).
- The compiled extension module is now `waremax_gym._native`; `waremax_alloc_env`
  remains as an import shim.

### Fixed
- Four derived numbers in `docs/` corrected against the committed CSVs (see
  `git log` for `docs: correct four derived numbers`). The full GGUF sha256
  and Hugging Face revision of the LLM-floor model are in
  `docs/llm-agents.md` (it was shortened before).
- The user-guide pages in `documentation/` that show example output say
  their numbers are illustrative.
- The simulation report summed per-robot and per-station values in hash-map
  order, so the last bits of aggregates such as `robot_utilization` could differ
  between runs of the same seed. They are now summed in id order. Trajectories
  were not affected.
- Several `HashMap`-iteration-order dependencies in the simulator that made seeded
  runs irreproducible (inventory placement, heuristic tie-breaking).
- Licence notices: MIT only, held by the Darg Labs contributors.

### Security
- OpenSSF Scorecard workflow (`.github/workflows/scorecard.yml`) that
  publishes results to scorecard.dev and uploads SARIF to code scanning, and
  a CodeQL workflow for Rust, Python, JavaScript/TypeScript and the workflows
  themselves ([#26](https://github.com/darg-labs/waremax/issues/26)).
- Every third-party GitHub Action is pinned to a full commit SHA with a
  version comment; Dependabot keeps them current
  ([#26](https://github.com/darg-labs/waremax/issues/26)).

## [0.1.0] - 2026-02-06

Published to crates.io (core, map, storage, entities, policies, config, metrics,
sim, testing, analysis). There is no corresponding git tag.

### Added
- Discrete event simulation engine for warehouse robotics
- YAML-based scenario configuration
- Multiple task allocation policies (nearest_idle, least_busy, round_robin)
- Station assignment strategies (nearest, shortest_queue, fastest_completion)
- Routing policies (shortest_path, congestion_aware)
- Parameter sweep functionality for optimization
- A/B testing and statistical comparison tools
- Benchmarking and stress testing capabilities
- Metrics collection and analysis
- CLI with run, validate, demo, sweep, compare, and analyze commands
- Built-in presets for quick simulations
- Comprehensive documentation
- Core simulation framework
- Robot movement and task lifecycle modeling
- Battery and maintenance simulation
- Traffic management with capacity and congestion handling
- Deadlock detection and resolution
- Path reservation system
- Storage and map configuration
- Order generation (Poisson, burst, scheduled)
- Metrics export in multiple formats
- Web-based UI for visualization

[Unreleased]: https://github.com/darg-labs/waremax/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/darg-labs/waremax/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/darg-labs/waremax/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/darg-labs/waremax/releases/tag/v0.2.0
[0.1.0]: https://crates.io/crates/waremax-core/0.1.0
