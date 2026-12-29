# waremax-gym

**Python (PyO3) bindings exposing the [WareMax](../../README.md) warehouse-dispatching environment as a [Gymnasium](https://gymnasium.farama.org/) env, with a permutation-equivariant MaskablePPO policy and a resumable experiment-grid harness.**

Part of the [WareMax](../../README.md) workspace — a deterministic warehouse-robotics simulator and reinforcement-learning benchmark for Robotic Mobile Fulfillment Systems (RMFS). The environment contract is in [`docs/environment.md`](../../docs/environment.md).

## Role

This crate is the bridge that makes WareMax's RL control seam ([`waremax-rl`](../waremax-rl/)) usable from Python. It is a mixed Rust/Python package: the compiled `waremax_gym._native` module exposes `WaremaxEnv` (the raw env) and `run_baseline` (heuristic-on-identical-seed evaluator), and the `waremax_gym` package wraps the env as `gymnasium.Env`, registers the `Waremax/<Scenario>-v0` IDs and provides the experimental `WarehouseOperator` text/tool interface. Training, baseline and experiment scripts live beside the package in `python/`.

## Build

```bash
python -m venv .venv && . .venv/bin/activate
pip install .                      # from crates/waremax-gym: builds the extension (needs Rust)
# or, for development: pip install maturin && maturin develop --release
# for the training scripts:
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r python/requirements.txt
```

## Layout

```
crates/waremax-gym/
├── Cargo.toml                 # pyo3 cdylib (waremax_gym._native)
├── pyproject.toml             # maturin build backend (mixed Rust/Python)
├── src/lib.rs                 # PyO3: WaremaxEnv + run_baseline
└── python/
    ├── waremax_gym/           # the installable package
    │   ├── env.py             #   gymnasium.Env wrapper (WaremaxAllocEnv)
    │   ├── scenarios.py       #   named scenarios + Waremax/<Scenario>-v0 registration
    │   └── operator.py        #   text/tool interface for LLM agents (experimental)
    ├── tests/                 # pytest: check_env, determinism, operator replay
    ├── waremax_alloc_env.py   # import shim for the old module path
    ├── benchmark.py           # baseline table for docs/baselines.md
    ├── candidate_policy.py    # MaskableActorCriticPolicy (per-candidate scorer)
    ├── train_ppo.py           # MaskablePPO training + held-out comparison
    ├── baseline.py            # heuristic baseline runner
    ├── experiments.py         # resumable multi-scenario grid
    ├── learning_curves.py     # candidate-vs-MLP sample-efficiency curves
    ├── metrics.py             # metric extraction + CI table rendering
    └── results/               # persisted CSVs, tables, figures
```

## Quickstart

### Heuristic baselines

```bash
PYTHONPATH=python python python/baseline.py --preset standard --duration 15 --due-time 2 --seeds 8
```

### Train MaskablePPO and compare reward modes

```bash
PYTHONPATH=python python python/train_ppo.py \
    --preset standard --duration 15 --due-time 2 \
    --timesteps 40000 --eval-seeds 8 \
    --reward-modes sparse,dense,attribution,routed \
    --policy candidate
```

### Use the env directly

```python
import gymnasium as gym
import waremax_gym  # registers Waremax/<Scenario>-v0

env = gym.make("Waremax/StandardTight-v0")  # = WaremaxAllocEnv(preset="standard", duration_minutes=15, due_time_minutes=2, reward_mode="routed")
obs, info = env.reset(seed=42)
# observation_space = Dict({"robots": (64, 8), "task": (6,), "action_mask": (64,)})
# action_space      = Discrete(64), use sb3-contrib MaskablePPO with env.action_masks()
```

### Run the full experiment grid

```bash
PYTHONPATH=python python python/experiments.py --train-seeds 3 --eval-seeds 8 --timesteps 40000
# writes results/runs.csv (resumable), results/summary.csv, results/tables.md
```

## Scenario knobs (forwarded as kwargs)

`preset`, `scenario_path`, `duration_minutes`, `warmup_minutes`, `due_time_minutes`, `n_robots`, `order_rate`, `node_capacity`, `edge_capacity`, `congestion_weight`, `smart_bins`, `inventory_skus`. See [main README — Configuration](../../README.md#configuration).

## Determinism across the FFI boundary

The Python `--check-determinism` mode asserts that `(seed, action script)` produces identical returns and event counts across runs, confirming that the Rust↔Python handshake preserves reproducibility.

## Used by

- The WareMax research grid (results in [`python/results/`](python/results/)).

## See also

- [`waremax-rl`](../waremax-rl/) — the underlying Rust control seam.
- [WareMax README — Reinforcement Learning Quickstart](../../README.md#quickstart).

## Experiment data

The public [Waremax experiment logs](https://huggingface.co/datasets/dipankarsarkar/waremax-experiment-logs) dataset contains seven experiment logs and the associated tables. See the [loading example](../../README.md#experiment-archive) for a pinned revision. Browse the [Physical AI collection](https://huggingface.co/collections/dipankarsarkar/physical-ai-6b34387cf19900f10d687930).
