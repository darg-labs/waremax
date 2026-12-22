# Contributing to Waremax

Thank you for your interest in contributing to Waremax! This document provides guidelines and information for contributors.

## Where to start

- **[Good first issues](https://github.com/darg-labs/waremax/issues?q=is%3Aopen+label%3A%22good+first+issue%22)**: small, with exact file pointers and a checkable "Done when".
- **By track**: every issue carries one `track:` label, so you can filter by the kind of work you like: [fleets and operations](https://github.com/darg-labs/waremax/issues?q=is%3Aopen+label%3A%22track%3A+fleets-and-ops%22), [robot learning](https://github.com/darg-labs/waremax/issues?q=is%3Aopen+label%3A%22track%3A+robot-learning%22), [robotics integration](https://github.com/darg-labs/waremax/issues?q=is%3Aopen+label%3A%22track%3A+robotics-integration%22) (ROS 2, Nav2, Open-RMF), [benchmarks and data](https://github.com/darg-labs/waremax/issues?q=is%3Aopen+label%3A%22track%3A+benchmarks-and-data%22) and [curation](https://github.com/darg-labs/waremax/issues?q=is%3Aopen+label%3A%22track%3A+curation%22). The same labels are used across Darg Labs, so an [org-wide search](https://github.com/search?q=org%3Adarg-labs+is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22&type=issues) finds starting points in every project.
- **Larger work**: [help wanted](https://github.com/darg-labs/waremax/issues?q=is%3Aopen+label%3A%22help+wanted%22) issues, and the open questions labelled [`research`](https://github.com/darg-labs/waremax/issues?q=is%3Aopen+label%3Aresearch) and [`benchmark`](https://github.com/darg-labs/waremax/issues?q=is%3Aopen+label%3Abenchmark).

## Start here

- **Find an issue.** The plan is in [ROADMAP.md](ROADMAP.md) (Now, Next, Later), and every item on it is an issue on the [Darg Labs roadmap board](https://github.com/orgs/darg-labs/projects/1). [Good first issues](https://github.com/darg-labs/waremax/issues?q=is%3Aopen+label%3A%22good+first+issue%22) are small and come with pointers; [help wanted](https://github.com/darg-labs/waremax/issues?q=is%3Aopen+label%3A%22help+wanted%22) issues are larger. Sizes: S is under two hours, M about a day, L several days.
- **Claim it.** Comment on the issue to say you are taking it; a maintainer will assign it to you. If you stop, say so, so someone else can pick it up. For a substantial change with no issue, open one first so we can agree on direction.
- **Set up and run the tests** (Rust 1.89+ and Python 3.10–3.13; use a virtual environment):

```bash
git clone https://github.com/darg-labs/waremax.git && cd waremax
pip install -e "./crates/waremax-gym[test]"
cargo test --workspace && pytest crates/waremax-gym/python/tests
```

The fuller setup, including clippy, the LLM-agent integrations and the quickstart check, is under [Development Setup](#development-setup).

## The quality bar

WareMax is a benchmark, so its numbers have to be checkable by anyone. Pull requests are reviewed against these rules:

- **Receipts.** Every number in the README or `docs/` comes from a committed file under `crates/waremax-gym/python/results/` (CSV, JSON or Markdown summary). Large artefacts such as model checkpoints are recorded by SHA256 and location, not committed.
- **A CLAIMS row for every number.** Add or update the row in [CLAIMS.md](CLAIMS.md): claim, evidence file, command, commit and hardware. [`test_claims.py`](crates/waremax-gym/python/tests/test_claims.py) recomputes many of them in CI.
- **Sealed seeds are never used for selection.** Benchmark seeds (1000–1029) are for reporting only. Choose scenarios, hyperparameters, heuristics' parameters and checkpoints on selection seeds, never on benchmark seeds; Research-v0's sealed (7000–7999) and held-out (8000–8999) seeds are read only by its verifier. [`test_seed_split.py`](crates/waremax-gym/python/tests/test_seed_split.py) and `test_research.py` enforce this; don't weaken them. The full split is in [`docs/baselines.md`](docs/baselines.md#seed-split).
- **Controls next to every win.** Report masked-random and the best heuristic on the same seeds, paired by seed, with 95% confidence intervals.
- **Keep "What doesn't work yet" honest.** If your change finds a limit, a failure or a comparison that isn't like-for-like, add it to that section of the README. Negative results are welcome.

## Pull requests in short

- Keep them small: one logical change per pull request.
- CI must be green (fmt, clippy, Rust tests, the Gymnasium job on Python 3.10–3.13, the integration tests and the frontend builds).
- Link the issue (`Fixes #N`) and fill in the pull request checklist.
- There is no CLA and no DCO sign-off; contributions are licensed under the repository's MIT licence (see [License](#license)).

## Code of Conduct

By participating in this project, you agree to abide by our [Code of Conduct](CODE_OF_CONDUCT.md).

## How to Contribute

### Reporting Bugs

Before creating a bug report, please check existing issues to avoid duplicates. When filing a bug report, include:

- A clear, descriptive title
- Steps to reproduce the issue
- Expected behavior vs actual behavior
- Your environment (OS, Rust version, Waremax version)
- Relevant configuration files (with sensitive data removed)
- Any error messages or logs

### Suggesting Features

Feature requests are welcome. Please provide:

- A clear description of the feature
- The problem it solves or use case it enables
- Any implementation ideas you have

### Pull Requests

1. **Fork the repository** and create your branch from `main`
2. **Follow the code style** (see below)
3. **Add tests** for new functionality
4. **Update documentation** as needed
5. **Ensure all tests pass** before submitting
6. **Write a clear PR description** explaining your changes

## Development Setup

```bash
# Clone your fork
git clone https://github.com/YOUR_USERNAME/waremax.git
cd waremax

# Build the project
cargo build

# Run tests
cargo test

# Run clippy for linting (CI uses -D warnings)
cargo clippy --workspace --all-targets -- -D warnings

# Format code
cargo fmt
```

### Python / RL environment

```bash
python -m venv .venv && . .venv/bin/activate
pip install maturin numpy "gymnasium>=1.0" pytest
maturin develop -m crates/waremax-gym/Cargo.toml --release   # rebuild after Rust changes
python -m pytest -q crates/waremax-gym/python/tests           # check_env, determinism, operator
python examples/python/quickstart.py                          # must match the README quickstart

# LLM-agent integrations (optional)
pip install -e integrations/openenv transformers
python -m pytest -q integrations/openenv/tests
PYTHONPATH=integrations/trl python -m pytest -q integrations/trl/tests
```

Changes that alter trajectories for a fixed seed and action sequence (scenario
parameters, observation or reward definitions, simulator dynamics) must bump the
Gymnasium env version (`ENV_VERSION` in
`crates/waremax-gym/python/waremax_gym/scenarios.py`), update
`docs/environment.md` and regenerate `docs/baselines.md` with
`crates/waremax-gym/python/benchmark.py`.

Good first contributions: a new baseline policy evaluated with `benchmark.py`, an
additional determinism or replay test, or a new scenario with measured baselines.

## Code Style

### Rust Guidelines

- Follow standard Rust naming conventions
- Use `cargo fmt` before committing
- Address all `cargo clippy` warnings
- Write documentation comments for public APIs
- Keep functions focused and reasonably sized

### Commit Messages

- Use clear, descriptive commit messages
- Start with a verb in present tense (e.g., "Add", "Fix", "Update")
- Reference issue numbers when applicable

Example:
```
Add congestion-aware routing policy

Implements a new routing strategy that considers current traffic
conditions when planning robot paths.

Fixes #123
```

### Testing

- Write unit tests for new functionality
- Include integration tests for complex features
- Use descriptive test names that explain what is being tested
- Aim for meaningful test coverage, not just high percentages

## Project Structure

```
waremax/
├── src/                    # CLI binary entry point
├── crates/
│   ├── waremax-core        # Core simulation engine
│   ├── waremax-config      # Configuration parsing
│   ├── waremax-map         # Map and pathfinding
│   ├── waremax-entities    # Domain entities
│   ├── waremax-policies    # Allocation policies
│   ├── waremax-metrics     # Metrics collection
│   ├── waremax-sim         # Simulation orchestration
│   ├── waremax-testing     # Test utilities
│   └── waremax-analysis    # Statistical analysis
├── docs/                   # Additional documentation
├── examples/               # Example configurations
└── documentation/          # MkDocs documentation site
```

## Review Process

1. All PRs require at least one maintainer review
2. CI checks must pass (tests, formatting, clippy)
3. Changes may require documentation updates
4. Large changes should be discussed in an issue first

## Getting Help

- Open an issue for bugs or feature discussions
- Check existing documentation and issues first
- Be patient and respectful in all interactions

## License

By contributing to Waremax, you agree that your contributions will be licensed under the MIT License.
