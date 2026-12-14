# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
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
- Resetting mid-episode no longer round-trips every remaining decision.
- Building an RL env for a fleet larger than 64 robots raises instead of silently
  truncating the candidate list.
- Unseeded `reset()` calls follow the last explicit seed (Gymnasium semantics).
- The compiled extension module is now `waremax_gym._native`; `waremax_alloc_env`
  remains as an import shim.

### Fixed
- Several `HashMap`-iteration-order dependencies in the simulator that made seeded
  runs irreproducible (inventory placement, heuristic tie-breaking).
- Licence notices: MIT only, held by the Skelf Labs contributors.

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

[Unreleased]: https://github.com/skelf-labs/waremax/commits/main
