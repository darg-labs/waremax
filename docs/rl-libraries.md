# Training with RL libraries: RLlib and CleanRL-style PPO

The measured learned baselines in this repo use sb3-contrib's MaskablePPO
([`baselines.md`](baselines.md)). Two more entry points show how the
`Waremax/*` environments plug into other common training stacks. Both are
**plumbing only**: CI runs each for a few updates on CPU and checks that
training runs end to end with finite losses and no invalid action. Neither has
been tuned or measured, and no result from them appears in
[`CLAIMS.md`](../CLAIMS.md).

| script | library | masking | CI smoke run |
|---|---|---|---|
| [`examples/python/rllib_ppo.py`](../examples/python/rllib_ppo.py) | RLlib (Ray 2.61, new API stack) | `ActionMaskingTorchRLModule` | 2 iterations of 256 steps on `Waremax/Quick-v0` |
| [`examples/python/cleanrl_ppo.py`](../examples/python/cleanrl_ppo.py) | none (single-file PyTorch PPO in the style of CleanRL) | masked logits | 3 updates of 2 × 64 steps on `Waremax/Quick-v0` |

## Install

Both scripts share one pinned, CPU-only environment
([`crates/waremax-gym/requirements/rl.txt`](../crates/waremax-gym/requirements/rl.txt),
Linux x86-64, Python 3.12):

```bash
python -m venv .venv-rl && . .venv-rl/bin/activate
pip install -r crates/waremax-gym/requirements/rl.txt --extra-index-url https://download.pytorch.org/whl/cpu
maturin develop -m crates/waremax-gym/Cargo.toml --release
```

On other platforms, `pip install "ray[rllib]==2.61.0" torch` and build the
extension the same way.

## RLlib

RLlib finds environments by name. The script registers one name for every
WareMax ID and picks the ID through `env_config`:

```python
from ray.tune.registry import register_env
register_env("waremax", env_creator)   # env_config: env_id, base_seed, strict
config = (PPOConfig()
          .environment("waremax", env_config={"env_id": "Waremax/StandardTight-v0"})
          .env_runners(num_env_runners=0)
          .rl_module(rl_module_spec=RLModuleSpec(module_class=ActionMaskingTorchRLModule)))
algo = config.build_algo()
algo.train()
```

`ActionMaskingTorchRLModule` (from `ray.rllib.examples`) needs a `Dict`
observation with keys `action_mask` and `observations`; `RLlibMaskedObs`
flattens the robot rows and task features into `observations` and passes the
mask through. The same config runs under Ray Tune
(`tune.Tuner("PPO", param_space=config)`) or with remote env runners
(`num_env_runners=N`).

```bash
python examples/python/rllib_ppo.py --env-id Waremax/StandardTight-v0 --iterations 20
python examples/python/rllib_ppo.py --smoke     # what CI runs
```

## CleanRL-style PPO

`cleanrl_ppo.py` is one file of plain PyTorch with CleanRL's `ppo.py`
structure (vectorised rollouts, GAE, clipped objective, value clipping, entropy
bonus, learning-rate annealing) and invalid-action masking on the logits. It is
meant to be read and edited. Dict observations are flattened for an MLP; the
mask comes from `obs["action_mask"]`. It prints one JSON line per update and a
summary line.

```bash
python examples/python/cleanrl_ppo.py --env-id Waremax/StandardTight-v0 --total-timesteps 50000
python examples/python/cleanrl_ppo.py --smoke --env-id Waremax/Quick-v0   # what CI runs
```

## Seeds

Both scripts follow the training convention in
[`baselines.md`](baselines.md#seed-split): each environment draws its episode
seeds from `numpy.random.default_rng(base_seed)` (the run seed plus the env
index), so training never schedules a benchmark seed (1000–1029). Evaluate any
policy you train on the benchmark seeds the same way the baselines are
evaluated (`evaluate()` in `crates/waremax-gym/python/train_ppo_v1.py`) before
comparing it with the committed numbers.
