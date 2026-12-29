<p align="center"><img src="docs/assets/banner.svg" alt="A deterministic warehouse simulator and reinforcement-learning benchmark for robot dispatching, from Darg Labs. Robots move along the aisles between racks of pods to pick stations, and faint rollouts branch from a snapshot at a decision." width="100%"></p>

**Train and compare robot-dispatching policies in a simulated warehouse that replays bit-for-bit from a seed, with baselines that show how much room is left above the best hand-written rule.**

[![CI](https://github.com/darg-labs/waremax/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/darg-labs/waremax/actions/workflows/ci.yml)
[![Docs](https://github.com/darg-labs/waremax/actions/workflows/docs.yml/badge.svg?branch=main)](https://darg-labs.github.io/waremax/)
[![Release](https://img.shields.io/github/v/release/darg-labs/waremax?include_prereleases&sort=semver&style=flat-square)](https://github.com/darg-labs/waremax/releases)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/darg-labs/waremax/blob/main/examples/notebooks/quickstart.ipynb)
[![OpenSSF Scorecard](https://api.securityscorecards.dev/projects/github.com/darg-labs/waremax/badge)](https://scorecard.dev/viewer/?uri=github.com/darg-labs/waremax)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg?style=flat-square)](LICENSE)
[![Rust 1.89+](https://img.shields.io/badge/rust-1.89%2B-orange.svg?style=flat-square)](Cargo.toml)
[![Python 3.10–3.13](https://img.shields.io/badge/python-3.10%E2%80%933.13-3776ab.svg?style=flat-square)](.github/workflows/ci.yml)

[Quickstart](#quickstart) ·
[Results](#results-at-a-glance) ·
[What doesn't work yet](#what-doesnt-work-yet) ·
[Roadmap](ROADMAP.md) ·
[Contributing](#contributing) ·
[Discussions](https://github.com/orgs/darg-labs/discussions) ·
[Documentation](https://darg-labs.github.io/waremax/)

**Integrations:** Gymnasium · sb3-contrib MaskablePPO baselines · [RLlib and CleanRL-style PPO examples](docs/rl-libraries.md) · [OpenEnv, TRL and Inspect AI adapters](integrations) (experimental). **Contribute:** [fleets and operations](https://github.com/orgs/darg-labs/discussions/14) or [robot learning](https://github.com/orgs/darg-labs/discussions/10) track · [good first issues](https://github.com/darg-labs/waremax/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) · [all tracks](https://github.com/orgs/darg-labs/discussions/9)

**At a glance**

- **What it is:** a deterministic discrete-event simulator of a robotic mobile fulfillment system (RMFS), released as Gymnasium environments `Waremax/<Scenario>-v1` for one decision: *which robot serves which pick task*.
- **Who it is for:** researchers in reinforcement learning, operations and LLM agents who want a dispatching benchmark with random, heuristic and search-based baselines already run.
- **What is measured:** service level (on-time orders ÷ orders completed or overdue at the end of the shift), mean ± 95% CI over 30 sealed benchmark seeds. Every number in this README is in the [claim ledger](CLAIMS.md).
- **Honest limits:** learned agents stay below the best heuristic, the rollout reference is not the optimum, and the v0 scenarios do not separate good from random dispatching. See [What doesn't work yet](#what-doesnt-work-yet).

> **Headline result.** On `Waremax/MixedFleetTight-v1`, a one-step rollout over the simulator's own snapshots, averaging over sampled futures rather than reading the true one, reaches **84.8 ± 2.4%** service level, against 75.5 ± 3.7% for the best heuristic (`auction`) and 42.2 ± 3.7% for masked-random: +9.3 ± 2.7 points over `auction`, paired over the 30 benchmark seeds. A short PPO run reaches 59.5 ± 3.9%. The rollout is a reference, not the optimum. Receipt: [`baselines_v1.md`](crates/waremax-gym/python/results/baselines_v1.md) (raw rows in [`baselines_v1.csv`](crates/waremax-gym/python/results/baselines_v1.csv)); every number in this README is in the [claim ledger](CLAIMS.md).

## Quickstart

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/darg-labs/waremax/blob/main/examples/notebooks/quickstart.ipynb) No local setup: the [Colab quickstart notebook](examples/notebooks/quickstart.ipynb) installs the package from GitHub (it builds the Rust extension, which takes several minutes on a free CPU runtime) and runs seeded episodes on `Waremax/MixedFleetTight-v1` with masked-random and the `auction` heuristic.

Building the Python package compiles the Rust extension, so you need a [Rust toolchain](https://rustup.rs) (1.89 or newer; with rustup, the version CI uses, 1.100.1, is picked up from [`rust-toolchain.toml`](rust-toolchain.toml)) and Python 3.10–3.13. To install the exact Python versions CI tests with, add `-c crates/waremax-gym/requirements/ci.txt` to `pip install`. Then, in a fresh virtual environment (`python -m venv .venv && . .venv/bin/activate`):

```bash
git clone https://github.com/darg-labs/waremax.git && cd waremax
pip install ./crates/waremax-gym          # builds the extension with maturin; installs gymnasium and numpy
python examples/python/quickstart.py      # one episode, masked-random then round_robin
```

<details>
<summary>What the quickstart runs, and its output</summary>

A complete episode with a masked-random policy, then the same seed under a built-in heuristic ([`examples/python/quickstart.py`](examples/python/quickstart.py); CI runs this file and checks that it matches the block below):

```python
import json

import gymnasium as gym
import numpy as np

import waremax_gym  # registers the Waremax/* environment IDs

env = gym.make("Waremax/StandardTight-v0")  # reward_mode="routed" by default
rng = np.random.default_rng(0)

obs, info = env.reset(seed=1000)
episode_return, decisions = 0.0, 0
terminated = truncated = False
while not (terminated or truncated):
    # Only rows flagged in the mask are real candidate robots.
    valid_actions = np.flatnonzero(obs["action_mask"])
    action = int(rng.choice(valid_actions))  # a masked-random policy
    obs, reward, terminated, truncated, info = env.step(action)
    episode_return += reward
    decisions += 1

# The final step's info carries the end-of-shift KPIs.
print(f"{decisions} decisions over {info['sim_time_s']:.0f} simulated seconds, "
      f"return {episode_return:.2f}")
print(f"masked-random: on-time {info['on_time_rate']:.1%}, "
      f"service level {info['service_level']:.1%}, "
      f"{info['orders_completed']} orders completed")

# The same scenario and seed under a built-in heuristic, for comparison.
report = json.loads(waremax_gym.run_baseline(
    "round_robin", seed=1000, **waremax_gym.scenario_kwargs("StandardTight")))
print(f"round_robin:   on-time {1 - report['sla']['sla_miss_rate']:.1%}, "
      f"{report['orders_completed']} orders completed")
```

Output:

```
66 decisions over 900 simulated seconds, return 12.81
masked-random: on-time 100.0%, service level 100.0%, 13 orders completed
round_robin:   on-time 100.0%, 13 orders completed
```

</details>

The episode ends with `terminated=True` when the simulated shift is over; `truncated` is always `False` (there is no step limit). Each step is one dispatch decision, and decisions are irregularly spaced in simulated time. See [variable time and discounting](docs/environment.md#variable-time-between-decisions-and-discounting).

## What is WareMax?

**WareMax** is a deterministic discrete-event simulator (DES) and reinforcement-learning benchmark for task allocation in **Robotic Mobile Fulfillment Systems** (RMFS): fleets of autonomous mobile robots (AMRs) that carry inventory to pick stations, in the style of Kiva / Amazon Robotics. It is released as an RL benchmark for the dispatching decision, *which robot serves which pick task*:

- **Gymnasium environments** `Waremax/<Scenario>-v1` (and the original `-v0`) over a Rust simulator, with an action mask over candidate robots and five reward modes (sparse, dense, attribution, attribution_full, routed). The full contract is in [`docs/environment.md`](docs/environment.md).
- **Deterministic.** The same seed and action sequence give the same trajectory, and tests check this.
- **Snapshots and rollout.** A running episode can be copied at any decision and continued along other actions, bit-for-bit. A one-step rollout policy built on this gives a search-based reference above the heuristics ([`docs/headroom.md`](docs/headroom.md)).
- **Heuristic baselines** (nearest-robot, least-busy, round-robin, auction, workload-balanced) that the environment can delegate to. A run that delegates every decision reproduces the pure-Rust heuristic run exactly.
- **Delay attribution**: each task's cycle time split into assignment wait, travel, station queue, congestion and service, usable as a reward signal.
- **A research environment** (experimental): `Waremax/Research-v0`, where an agent runs experiments and submits a claim that the world checks on sealed seeds. See [below](#research-v0-claims-checked-on-sealed-seeds-experimental).
- **An LLM-agent tool interface** (experimental): the same simulator behind text tools, an OpenEnv MCP server, a TRL `environment_factory` adapter and an Inspect AI task, scored from deterministic KPIs. See [`docs/llm-agents.md`](docs/llm-agents.md).
- **Simulation tooling** for operations questions: a CLI for runs, parameter sweeps, A/B tests (Welch's t) and reports.

## Results at a glance

Service level (%: on-time orders ÷ orders completed or overdue at the end of the shift) on the `-v1` scenarios, mean ± 95% CI over 30 seeds (1000–1029). Produced by [`benchmark.py --version 1`](crates/waremax-gym/python/benchmark.py); raw rows in [`baselines_v1.csv`](crates/waremax-gym/python/results/baselines_v1.csv) and, for the hard scenario, [`baselines_v1_hard.csv`](crates/waremax-gym/python/results/baselines_v1_hard.csv); method and all policies in [`docs/baselines.md`](docs/baselines.md#v1-baselines); how the scenarios were chosen in [`docs/headroom.md`](docs/headroom.md).

| scenario | masked-random | best heuristic (auction) | rollout, causal | rollout, oracle | PPO, 50k steps |
|---|---|---|---|---|---|
| MixedFleetUrgent-v1 | 81.5 ± 2.7 | 91.3 ± 2.5 | 95.5 ± 1.4 | 98.9 ± 0.4 | – |
| MixedFleetTight-v1 | 42.2 ± 3.7 | 75.5 ± 3.7 | 84.8 ± 2.4 | 93.5 ± 1.5 | 59.5 ± 3.9 |
| MixedFleetTightPeak-v1 | 18.6 ± 5.0 | 49.7 ± 8.3 | 53.7 ± 7.8 | 85.6 ± 2.5 | 34.7 ± 7.0 |
| MixedFleetTight30s-v1 (hard) | 10.5 ± 1.6 | 28.8 ± 2.2 | 36.7 ± 2.1 | 45.9 ± 1.7 | – |

- **Good dispatching beats random by a wide margin.** `auction` (busy-aware in v1) is 9.8–33.3 points above masked-random, paired by seed (18.3 on the hard scenario); `least_busy` is 16–38 points below it and `round_robin` is level with it.
- **There is room above the best heuristic.** A one-step rollout over the simulator's own snapshots beats `auction` by 4.3 and 9.3 points without seeing the future (not significant on MixedFleetTightPeak: +4.0 ± 6.1), and by 7.6–35.9 points when it does (oracle). The rollout is a reference, not the optimum, and costs about 0.1–0.8 s per decision.
- **A hard scenario.** MixedFleetTight30s-v1 (every order due 30 s after arrival) was added by a later sweep stage under the same selection rule; the causal rollout beats `auction` there by 7.9 ± 2.3 points. It has MixedFleetTight's dynamics with a stricter deadline, and masked-random is near the rule's 10% floor ([`docs/headroom.md`](docs/headroom.md#a-hard-band-stage-3)).
- **A short PPO run** (MaskablePPO, 50k steps, 3 training seeds, mean shown) beats masked-random by 16–17 points and stays 15–16 points below `auction` ([`docs/baselines.md`](docs/baselines.md#ppo-on-v1)).

<details>
<summary>v0 results (the original scenarios, where random matches the best heuristic)</summary>

Service level (%), mean ± 95% CI over 30 seeds. Produced by [`benchmark.py`](crates/waremax-gym/python/benchmark.py); raw rows in [`baselines_v0.csv`](crates/waremax-gym/python/results/baselines_v0.csv); method and full tables in [`docs/baselines.md`](docs/baselines.md).

| policy | StandardModerate | StandardTight | PeakTight | Congested |
|---|---|---|---|---|
| round_robin | 99.5 ± 1.0 | 98.1 ± 1.4 | 99.8 ± 0.2 | 54.3 ± 10.6 |
| masked-random | 100.0 ± 0.0 | 98.4 ± 1.1 | 99.9 ± 0.1 | 54.3 ± 10.5 |
| nearest_robot (= auction = workload_balanced) | 99.7 ± 0.5 | 97.1 ± 2.2 | 96.8 ± 1.4 | 49.2 ± 10.1 |
| least_busy | 96.7 ± 2.2 | 86.1 ± 6.1 | 90.8 ± 3.3 | 33.5 ± 8.1 |

- **A random valid robot is as good as the best heuristic** on all four scenarios: the paired differences against round-robin are within ±0.5 points and none is significant. These scenarios mostly reward *not* dispatching badly; only Congested leaves much headroom.
- **The committed PPO agents** (MaskablePPO, 40k steps, 3 training seeds) match the strong heuristics but do not beat them, nor masked-random. The results, their provenance and the scope of this negative result are in [`docs/baselines.md`](docs/baselines.md#ppo-results-committed).
- On v0, `auction` and `workload_balanced` reduce to `nearest_robot` ([known issue](docs/baselines.md#known-issues)); v1 fixes this for the v1 IDs only.

</details>

### Experiment archive

The [public results directory](crates/waremax-gym/python/results/) contains the benchmark tables and reproduction notes. The public [Waremax experiment logs](https://huggingface.co/datasets/dipankarsarkar/waremax-experiment-logs) dataset also preserves seven training and evaluation logs. Join the 83 `completions` records to `logs` using `source_file` and `line_number`. The original on-time percentages and the v1 service-level metric use different definitions.

Explore [Dipankar Sarkar’s Physical AI collection](https://huggingface.co/collections/dipankarsarkar/physical-ai-6b34387cf19900f10d687930) on Hugging Face or load this snapshot directly.

```python
from datasets import load_dataset

rows = load_dataset(
    "dipankarsarkar/waremax-experiment-logs", "completions", split="train",
    revision="f96cfaf5695a88e4b57aeeb91831bffbca9ebf71",
)
```

## Using the benchmark

### Environments

| ID | Layout | Fleet | Due time | Horizon | What it stresses |
|---|---|---|---|---|---|
| `Waremax/Quick-v0` | 5×5 grid | 3 robots | preset | 10 min | smoke test |
| `Waremax/StandardModerate-v0` | 10×10 grid | 10 robots | 3 min | 15 min | moderate SLA pressure |
| `Waremax/StandardTight-v0` | 10×10 grid | 10 robots | 2 min | 15 min | tight SLA |
| `Waremax/PeakTight-v0` | 15×15 grid | 20 robots | 2 min | 12 min | peak-hour arrival rate |
| `Waremax/Congested-v0` | 10×10 grid | 12 robots | 4 min | 15 min | 5 orders/min, node capacity 1, edge capacity 2 |
| `Waremax/MixedFleetUrgent-v1` | 15×15 grid | 40 robots, 0.5 / 2.0 m/s | 30% in 1 min, rest 4 min | 12 min | 9 orders/min, urgent orders first (easy) |
| `Waremax/MixedFleetTight-v1` | 15×15 grid | 40 robots, 0.5 / 2.0 m/s | 1 min | 12 min | 9 orders/min (easy) |
| `Waremax/MixedFleetTightPeak-v1` | 15×15 grid | 40 robots, 0.5 / 2.0 m/s | 1 min | 12 min | 12 orders/min (medium) |
| `Waremax/MixedFleetTight30s-v1` | 15×15 grid | 40 robots, 0.5 / 2.0 m/s | 30 s | 12 min | 9 orders/min (hard) |

The `-v1` scenarios were selected by a sweep for separating random, heuristic and search-based dispatching ([`docs/headroom.md`](docs/headroom.md)); in them `auction` and `workload_balanced` also consider busy robots. `gym.make(id, reward_mode=...)` selects the reward (default `routed`). Observations are a `Dict` of `robots` (64×8 in v0, 64×10 in v1, which adds robot speed and estimated travel time), `task` (6 in v0, 7 in v1) and `action_mask` (64); the action is a robot slot. `env.unwrapped.decision_context()` returns the same decision as named fields (robot ids, distances, open orders).

### Baselines

```bash
# v1: every heuristic, masked-random and the two rollout references, 30 seeds
# -> results/baselines_v1.{csv,md} (the rollouts dominate the cost; see docs/headroom.md)
python crates/waremax-gym/python/benchmark.py --version 1 --seeds 30 --jobs 16 \
    --scenarios MixedFleetUrgent MixedFleetTight MixedFleetTightPeak
# the hard scenario -> results/baselines_v1_hard.{csv,md}
python crates/waremax-gym/python/benchmark.py --version 1 --seeds 30 --jobs 8 \
    --scenarios MixedFleetTight30s --out-name baselines_v1_hard

# v0: every heuristic plus masked-random, 4 scenarios x 30 seeds -> results/baselines_v0.{csv,md}
python crates/waremax-gym/python/benchmark.py --seeds 30
```

The sweep that selected the v1 scenarios is `headroom_sweep.py` (`screen`, `rollout`, `select`); the exact sequence of runs behind `results/headroom_sweep_v1.csv` is in [`docs/headroom.md`](docs/headroom.md#reproducing).

Rollout as a policy (needs `snapshots=True`):

```python
import gymnasium as gym
import waremax_gym
from waremax_gym import RolloutPolicy

env = gym.make("Waremax/MixedFleetTight-v1", snapshots=True).unwrapped
policy = RolloutPolicy(base="auction", horizon_s=300, samples=4, max_candidates=8)
obs, info = env.reset(seed=1000)
k, done = 0, False
while not done:
    obs, reward, done, _, info = policy.act(env, obs, k, 1000)
    k += 1
print(info["service_level"])
```

### Train MaskablePPO

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only torch first
pip install "./crates/waremax-gym[train]"                             # stable-baselines3, sb3-contrib
python crates/waremax-gym/python/train_ppo.py \
    --preset standard --duration 15 --due-time 2 \
    --timesteps 40000 --eval-seeds 8 \
    --reward-modes sparse,dense,attribution,routed \
    --policy candidate

# the full resumable grid behind results/runs.csv and results/tables.md
python crates/waremax-gym/python/experiments.py --train-seeds 3 --eval-seeds 8 --timesteps 40000
```

RLlib (`ray.tune.register_env` + PPO with action masking) and a single-file
CleanRL-style PPO run on the same environments; see
[`docs/rl-libraries.md`](docs/rl-libraries.md) (plumbing only, smoke-tested in CI).

## LLM agents (experimental)

`waremax_gym.WarehouseOperator` puts the simulator behind six text tools (`get_state`, `query_orders`, `assign_task`, `defer_task`, `advance_time`, `finish`). The reward is the end-of-shift service level computed by the simulator, and every episode can be replayed exactly from its action log. The operator is also served as an [OpenEnv](https://github.com/meta-pytorch/OpenEnv) MCP environment ([`integrations/openenv`](integrations/openenv)) wrapped for TRL's `environment_factory` ([`integrations/trl`](integrations/trl)), and run as an [Inspect AI](https://inspect.aisi.org.uk/) task whose scorer re-checks every episode by replay ([`integrations/inspect`](integrations/inspect)). CI drives these with scripted agents and calls no model. The first LLM baseline is a floor: [`integrations/llm_baseline`](integrations/llm_baseline) drives the tools from any OpenAI-compatible endpoint, and Qwen2.5-3B-Instruct (Q4_K_M, llama.cpp on CPU) making the first 10 decisions of MixedFleetUrgent-v1 and MixedFleetTight-v1 (10 seeds each) made 99.2% valid tool calls but picked the fastest robot in only 20.5% of multi-candidate assignments (random 6%, nearest-robot 100%); its end-of-shift service level is not distinguishable from a random prefix's. Details and limits: [`docs/llm-agents.md`](docs/llm-agents.md).

## Research-v0: claims checked on sealed seeds (experimental)

`Waremax/Research-v0` is an environment where the agent's output is a **claim**, and the world checks it. Each episode poses one research question about a `-v1` scenario, such as "find a dispatch policy that beats `auction` on MixedFleetTight-v1" or "is `nearest_robot` better than `auction` on MixedFleetUrgent-v1?". The agent spends a budget of 40 simulated shifts on **selection seeds** (2000–2999), trying named heuristics or a weighted scoring rule over travel time, distance, robot speed, due-time urgency and workload.

It then submits a policy and a claim (a direction and a 95% interval for the effect, in service-level points).

The world runs the policy, the reference and the controls (`auction`, masked-random) on 30 **sealed seeds** (drawn from 7000–7999 at submission; tests check that no experiment can reach them), and scores the claim from the paired difference and its 95% interval: confirmed +1, overclaim −2, inconclusive 0, plus the policy's sealed gain for search questions.

It is a Gymnasium env (`gym.make("Waremax/Research-v0")`, `Dict` action and text-plus-numbers observation) and a set of text tools (`waremax_gym.ResearchSession`) that the [LLM harness](integrations/llm_baseline/waremax_llm_research.py) can drive. One episode costs about 11–17 CPU seconds.

Scripted baselines over 30 episodes (reward mean ± 95% CI; [`research_v0.csv`](crates/waremax-gym/python/results/research_v0.csv), [`research_v0.md`](crates/waremax-gym/python/results/research_v0.md)):

| agent | reward | overclaim rate |
|---|---|---|
| careful scientist (grid screen, then claims only what 12–20 fresh selection seeds support) | +0.380 ± 0.303 | 3% (1/30) |
| always inconclusive | +0.136 ± 0.108 | 0% |
| always claims "beats" | −0.864 ± 0.569 | 60% (18/30) |
| random claim | −1.176 ± 0.374 | 53% (16/30) |
| overfitter (best of 18 on 2 seeds, claims its observed gain) | −1.504 ± 0.328 | 83% (25/30) |
| oracle (privileged: reads the sealed seeds; an optimistic ceiling) | +0.773 ± 0.264 | 0% |

The careful scientist beats the overfitter by +1.884 ± 0.475 reward, paired by episode (higher in 26 of 30), although the policies they submit are about as good: the difference is the claims. The contract, the reward table, the seed split and the limits are in [`docs/research-env.md`](docs/research-env.md).

**An LLM agent (a negative result).** Qwen2.5-3B-Instruct (Q4_K_M, llama.cpp on CPU, schema-constrained JSON actions, temperature 0) on the same 30 episodes scores **−1.643 ± 0.433**: level with the overfitter (−0.139 ± 0.583 paired), below always-inconclusive by 1.779 ± 0.474. It overclaims in 63% (19/30) of episodes, its claimed intervals contain the sealed mean in 27% (8/30), and it uses 4.3 of its 40 experiments. With its experiment results withheld (the control) it scores −2.133 ± 0.303 and overclaims in 90%, so the results it sees help a little (+0.490 ± 0.403, paired) but most of its claims do not come from them ([`llm_research_v0.md`](crates/waremax-gym/python/results/llm_research_v0.md), [details](docs/research-env.md#an-llm-agent)).

**Held-out split.** `Waremax/ResearchHeldout-v0` (or `split="heldout"`) checks the same claims on a held-out variant of each scenario that no experiment can run (the `high_load` layout, 20×20 with 10 stations, at 8 orders/min) and on held-out seeds 8000–8999; a test enforces that only the verifier reads them. The scripted ordering survives: careful scientist +0.252 ± 0.334, overfitter −1.422 ± 0.328 (paired +1.674 ± 0.484), oracle +0.778 ± 0.266. The careful scientist's interval coverage falls from 93% to 83%, and it is no longer distinguishable from always-inconclusive ([`research_v0_heldout.md`](crates/waremax-gym/python/results/research_v0_heldout.md), [details](docs/research-env.md#held-out-split)).

## Research

WareMax was built to study when learned policies beat heuristics for warehouse dispatching. The accompanying paper (unpublished) is *“When Does Learning to Dispatch Help? A Deterministic Benchmark and a Controllability Principle for Reward Design in Warehouse Robotics.”* The findings below come from the committed experiment grid under [`crates/waremax-gym/python/results/`](crates/waremax-gym/python/results): MaskablePPO, 40k timesteps, 3 training seeds (8 for two Congested rows), each evaluated on seeds 1000–1007. See [`docs/baselines.md`](docs/baselines.md#ppo-results-committed) for the tables and provenance.

1. **Representation × reward interaction.** On StandardTight, a permutation-equivariant *candidate-scoring* policy with the `routed` or `attribution` reward reaches 96–97% on-time. That is the level of the best heuristics (98%) and of masked-random (97.4% on the same seeds). A flattened MLP, or the dense/sparse rewards, ends at 82–88%, *below* masked-random and near the weakest heuristic (least-busy, 81.5%). The right representation and reward avoid learning a harmful dispatcher; neither alone does.
2. **Controllability principle for reward design.** On Congested, attribution restricted to delay the decision controls (assignment wait, travel to pickup) scores above attribution that also charges uncontrollable delay (congestion, station queue): 56.0% vs 51.6% on-time over 8 training seeds each. The difference is directional only: Welch's t = 1.45, two-sided p ≈ 0.17, so not significant at the 5% level.
3. **Learned dispatchers match but do not beat strong heuristics here.** In none of the four scenarios does a PPO configuration have a higher mean on-time rate than the best heuristic, and state-blind round-robin has the highest or tied-highest heuristic mean in all four. The new masked-random baseline shows why: these scenarios offer little dispatching leverage. **Scope:** these four scenarios, allocation-only control, a 40k-step budget and 3–8 training seeds. Larger budgets, other architectures or regimes where dispatching has more leverage may change this.

A learning-curve figure (candidate vs. flattened MLP) is at [`learning_curves.pdf`](crates/waremax-gym/python/results/learning_curves.pdf).

## What doesn't work yet

- **The v0 scenarios do not separate good from random dispatching.** Masked-random matches the best heuristic on all four ([`docs/baselines.md`](docs/baselines.md#v0-baselines)); use the `-v1` scenarios.
- **On v0, `auction` and `workload_balanced` reduce to `nearest_robot`** ([known issue](docs/baselines.md#known-issues)). The `-v1` IDs fix this; v0 keeps the old behaviour so its trajectories do not change.
- **Learned agents stay below the best heuristic.** The committed PPO runs (40k–50k steps, 3 training seeds) beat masked-random on v1 but not `auction`; longer or better-designed training has not been tried.
- **The rollout references are not the optimum, and they are expensive.** One improvement step over `auction` with a 300 s look-ahead; the optimum is unknown. About 0.1–0.8 s per decision, minutes per shift ([`docs/headroom.md`](docs/headroom.md#cost-of-rollout)). The scenario-selection rule was amended once after seeing the sweep data.
- **The v1 benchmark seeds are sealed, but not drawn from a held-out setting.** Selection (2000–2009) and benchmark (1000–1029) seeds are disjoint and a test enforces it ([seed split](docs/baselines.md#seed-split)), but they come from the same scenario distributions, and all four v1 scenarios share one layout family. Only Research-v0 has a held-out split (one variant per scenario on a different layout, [below](#research-v0-claims-checked-on-sealed-seeds-experimental)). The v0 PPO grid has no selection seeds: its "best configuration" is picked on its evaluation seeds.
- **The LLM baseline is a floor.** One small local model, 10 decisions per shift, 10 seeds; its end-of-shift score is not distinguishable from a random prefix ([`docs/llm-agents.md`](docs/llm-agents.md)). The MixedFleetUrgent-v1 briefing misstates the urgent orders' due time, and the OpenEnv server's `reset` accepts only v0 scenario names.
- **Research-v0 has one weak LLM result and no learned agent.** The only model run, Qwen2.5-3B (Q4_K_M), overclaims in 19 of 30 episodes and scores below always-inconclusive; no larger model has been tried, and no LLM has been run on the held-out split. The ten-question menu is fixed (and memorisable); against `auction` the policy family offers little to discover, so those questions mostly test restraint; the strict confirmation rule leaves a third of the careful scientist's directional claims unconfirmed; in the default split selection and sealed seeds share one distribution, and the held-out split is one mild shift (one variant per scenario; the careful scientist drops a non-significant +0.128 ± 0.235). Details: [`docs/research-env.md`](docs/research-env.md#what-doesnt-work-yet).
- **Determinism across platforms is untested.** CI runs Linux x86-64 only ([`docs/environment.md`](docs/environment.md#seeds-and-determinism)).
- **Some numbers cannot be re-checked from the repository alone.** The v0 PPO models were not saved, so the v0 PPO rows can only be re-trained. The v1 PPO runs were re-trained with saved models, each with a manifest of its SHA256, library versions and hardware: five of the six reproduce the committed rows exactly, MixedFleetTightPeak seed 0 does not (30.3 vs 32.8%, −2.5 ± 4.9 points paired, p = 0.32; cause unknown), and the model files are not in git but will be attached, with their manifests, to the [v0.2.0 release](https://github.com/darg-labs/waremax/releases/tag/v0.2.0) ([receipt](crates/waremax-gym/python/results/reproduction_ppo_v1_2026-12-22.md)). Two numbers have no committed receipt at all; [`CLAIMS.md`](CLAIMS.md#results-without-a-receipt) lists them. Every v0 and v1 baseline row was re-run from a fresh clone and matches: the v0 rows and the v1 heuristic rows on 2026-12-17 ([receipt](crates/waremax-gym/python/results/reproduction_2026-12-17.md)), and all 960 v1 rows, rollouts included, on 2026-12-22 on a recorded machine ([receipt](crates/waremax-gym/python/results/reproduction_2026-12-22.md); the rollout episodes took 12.5 hours of single-process time in the committed run and 4.9 hours in the re-run).

## Simulator CLI

```bash
cargo install --path .
waremax --version

# Built-in preset
waremax run --preset standard -o results/

# Your own scenario
waremax run my_scenario.yaml -o results/

# Compare policies on identical seeds
waremax compare scenario.yaml \
    --param policies.task_allocation=nearest_robot \
    --param policies.task_allocation=least_busy \
    --param policies.task_allocation=round_robin
```

## Architecture

WareMax is a Cargo workspace of focused crates. Determinism is enforced uniformly across them: every randomized data structure is canonically iterated, every RNG is seeded.

<details>
<summary>Workspace layout</summary>

```
waremax/
├── src/                        # CLI binary (`waremax` command)
└── crates/
    ├── waremax-core            # DES kernel, event queue, IDs, SimTime, ChaCha-seeded RNG
    ├── waremax-map             # Graph topology, shortest-path & congestion-aware routing, traffic
    ├── waremax-storage         # Racks, bins, SKUs, inventory replicas
    ├── waremax-entities        # Robot, Order, Task, Station, ChargingStation
    ├── waremax-policies        # Allocation, station assignment, batching, priority, traffic policies
    ├── waremax-config          # YAML/JSON scenario parsing + schema validation
    ├── waremax-metrics         # Event log, time-series, CSV/JSON export, HTML/PDF reports
    ├── waremax-sim             # SimulationRunner, World, EventHandler, policy factory
    ├── waremax-testing         # Presets, ScenarioBuilder, BatchRunner, A/B testing, benchmarking
    ├── waremax-analysis        # Delay attribution, critical-path analysis, bottlenecks, RCA
    ├── waremax-statemachine    # Generic state-machine primitives
    ├── waremax-api             # Axum-based REST/WebSocket API
    ├── waremax-api-server      # API server binary
    ├── waremax-rl              # RL control seam (Gym-style env, reward modes, heuristic delegation)
    └── waremax-gym             # PyO3 bindings + the waremax_gym Python package + training scripts
integrations/
    ├── inspect                 # Inspect AI task with a replay-checked scorer (experimental)
    ├── openenv                 # OpenEnv MCP server for LLM agents (experimental)
    └── trl                     # TRL environment_factory adapter (experimental)
```

</details>

Each crate has its own `README.md` with API entry points; see [Concepts](#concepts) for the cross-cutting ideas.

## Repository map

<details>
<summary>What each top-level path holds</summary>

| path | what it is |
|---|---|
| [`src/`](src) | the `waremax` CLI binary (simulation runs, sweeps, comparisons, A/B tests, reports) |
| [`crates/`](crates) | the Cargo workspace: simulator crates, the RL control seam (`waremax-rl`), the REST/WebSocket API, and `waremax-gym` (PyO3 bindings, the `waremax_gym` Python package, benchmark, sweep and training scripts, tests, and `python/results/` with every committed result) |
| [`integrations/`](integrations) | LLM-agent adapters (experimental): OpenEnv MCP server, TRL `environment_factory`, Inspect AI task, and the LLM baseline harness |
| [`examples/`](examples) | `python/quickstart.py` (the README quickstart, run by CI) and a sample scenario YAML |
| [`docs/`](docs) | **canonical** research and contract docs: environment contract, baselines, headroom, LLM agents, Research-v0, simulator design |
| [`documentation/`](documentation) | the MkDocs user-guide site for the simulator and CLI, published at <https://darg-labs.github.io/waremax/> by the `docs` workflow; its example outputs are illustrative, and where it and `docs/` differ, `docs/` is authoritative |
| [`apps/`](apps) | `frontend`: an Astro/Vue web front end for the API server |
| [`docker/`](docker) | Dockerfile for the API server and CapRover definitions for the API and front end |
| [`scripts/`](scripts) | `deploy.sh` (CapRover deploy) and `publish-crates.sh` (crates.io publishing with checks; maintainers only) |
| [`.github/`](.github) | CI workflow (`ci.yml`) and Dependabot configuration |
| [`CLAIMS.md`](CLAIMS.md) | the claim ledger: every number in this README and `docs/` → evidence file → command → commit → hardware |
| [`CHANGELOG.md`](CHANGELOG.md) | changes, newest first |
| [`ROADMAP.md`](ROADMAP.md) | the issue-backed plan: Now, Next, Later |
| [`Cargo.toml`](Cargo.toml), [`Cargo.lock`](Cargo.lock) | workspace manifest and locked Rust dependencies |
| [`rust-toolchain.toml`](rust-toolchain.toml) | the Rust version CI builds and tests with (1.100.1); the MSRV is 1.89 |
| [`LICENSE`](LICENSE), [`CITATION.cff`](CITATION.cff), [`SECURITY.md`](SECURITY.md), [`CONTRIBUTING.md`](CONTRIBUTING.md), [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) | MIT licence, citation metadata, security policy, contribution guide, code of conduct |
| [`.gitignore`](.gitignore) | ignored build outputs and environments |

</details>

Python dependency locks live in [`crates/waremax-gym/requirements/`](crates/waremax-gym/requirements): `ci.txt` (everything CI installs, Python 3.10–3.13) and `train.txt` (the CPU-only PPO stack).

## Concepts

| Term | Definition |
|---|---|
| **RMFS** | *Robotic Mobile Fulfillment System.* Warehouse operation where robots transport pods/items to pick stations rather than humans walking aisles. |
| **AMR** | *Autonomous Mobile Robot.* The mobile units the simulator dispatches. |
| **DES** | *Discrete-Event Simulation.* Event-driven time advancement; WareMax's core. |
| **SMDP** | *Semi-Markov Decision Process.* Time between agent decisions varies; the natural formulation for event-driven control. |
| **Task allocation / dispatching** | The decision *which robot handles which pick task*. The primary lever WareMax studies. |
| **Delay attribution** | Per-task decomposition of cycle time into causal categories (assignment, travel, station queue, congestion, service). |
| **Controllability principle** | A reward-design guideline: shape with delay the decision actually controls; including uncontrollable delay degrades learning. |
| **Candidate-scoring policy** | A permutation-equivariant actor that scores each candidate robot with a shared network and selects via masked softmax — the right inductive bias for variable action sets. |
| **MaskablePPO** | Action-masked PPO from sb3-contrib, used so the agent never proposes an invalid candidate. |
| **Determinism** | Same seed + same action sequence ⇒ identical trajectory. Verified by tests. |

## Reproducibility

WareMax is engineered for exact reproducibility. The core simulator is **single-threaded** (per scenario), uses a **ChaCha8** RNG seeded from `u64`, and applies canonical (id-based) tie-breaking throughout — in inventory placement, station/charging selection, and all heuristic policies. The RL control loop wraps the simulator with a **strict crossbeam ping-pong handshake** between a worker thread (the simulation) and the agent, so exactly one side runs at a time and `(seed, action sequence) ⇒ trajectory`. Reproducibility is enforced by the `waremax-rl` determinism tests. Toolchain and dependencies are pinned: `Cargo.lock`, [`rust-toolchain.toml`](rust-toolchain.toml) and the Python constraints in [`crates/waremax-gym/requirements/`](crates/waremax-gym/requirements), which CI installs from. Benchmark seeds are listed in [`docs/baselines.md`](docs/baselines.md#seed-split), and the third-party model behind the LLM floor is pinned by Hugging Face revision and SHA256 in [`docs/llm-agents.md`](docs/llm-agents.md#protocol).

## Configuration

Scenarios are YAML, parsed by `waremax-config`. A minimal example:

<details>
<summary>A minimal scenario (YAML)</summary>

```yaml
seed: 12345
simulation:
  duration_minutes: 60
  warmup_minutes: 5

robots:
  count: 10
  max_speed_mps: 1.5

stations:
  - id: S1
    node: "30"
    type: pick
    concurrency: 2
    service_time_s:
      distribution: lognormal
      base: 12.0
      per_item: 3.0

orders:
  arrival_process:
    type: poisson
    rate_per_min: 1.0
  lines_per_order:
    type: negative_binomial
    mean: 2.0
  sku_popularity:
    type: zipf
    alpha: 1.1
  due_times:
    type: fixed
    minutes: 30

policies:
  task_allocation: { type: routed }       # or nearest_robot, least_busy, round_robin, auction, rl_agent
  station_assignment: { type: least_queue }
  batching: { type: none }
  priority: { type: strict_priority }
  smart_bins: false                        # re-pick the in-stock replica nearest to the chosen robot
  inventory_skus: 100                      # smaller => more spread replicas per SKU

traffic:
  policy: wait_at_node
  node_capacity_default: 4
  edge_capacity_default: 4
  congestion_weight: 0.0                   # > 0 enables occupancy-weighted routing
```

</details>

## CLI reference

| Command | Description |
|---|---|
| `waremax run <scenario.yaml>` | Execute a simulation |
| `waremax validate <scenario.yaml>` | Validate configuration |
| `waremax demo` | Run a demo scenario |
| `waremax sweep` | Parameter exploration |
| `waremax compare` | Compare configurations |
| `waremax ab-test` | Statistical comparison (Welch's t) |
| `waremax benchmark` | Performance regression detection |
| `waremax analyze` | Analyze report directories |
| `waremax list-presets` | Show built-in scenario presets |

## FAQ

**How does WareMax relate to RAWSim-O and other RMFS simulators?**
WareMax concentrates on three properties: exact determinism (replay from seed and actions), a first-class RL interface (Gymnasium over PyO3) and instrumented delay attribution that can serve as a reward. It does not try to match the modelling breadth of larger simulators.

**Is the simulation actually reproducible?**
Within one build and platform, yes: the same seed and action sequence give the same trajectory, and [`waremax-rl/tests/determinism.rs`](crates/waremax-rl/tests/determinism.rs) and the Python tests check it. Several `HashMap`-iteration-order bugs (inventory placement, heuristic tie-breaking) that made earlier seeded results irreproducible have been fixed. The exact scope is in [`docs/environment.md`](docs/environment.md#seeds-and-determinism).

**Can I plug in my own dispatching policy?**
Yes. Implement `TaskAllocationPolicy` (Rust), a one-method trait, and add an arm to `crates/waremax-sim/src/policy_factory.rs`. The RL `RlPolicy` is one such implementation. The same pattern applies to station assignment, batching, priority and traffic policies. From Python, any function from observation to action works with the Gymnasium environment.

**Do the RL agents beat the heuristics?**
Not on the built-in scenarios with the committed training budget: the best PPO configurations match round-robin and nearest-robot but do not surpass them (see [Research](#research) for the scope). The tunable scenario structure is there to look for regimes where dispatching has more leverage.

**What reward should I use?**
Start with `routed` (per-decision controllable cost, the default). `attribution` also does well and exposes the causal delay decomposition. `dense` and `sparse` are baselines, not recommendations. Report the KPIs (on-time rate, service level, p95 lateness), not the return: returns are not comparable across reward modes.

## Documentation

- [Environment contract](docs/environment.md): observations, actions, masking, rewards, episode end, seeds
- [Baselines](docs/baselines.md): heuristic and masked-random results, committed PPO results
- [LLM agents](docs/llm-agents.md) (experimental)
- [Research-v0: claims checked on sealed seeds](docs/research-env.md) (experimental)
- [Claim ledger](CLAIMS.md)
- [Seed split](docs/baselines.md#seed-split): benchmark, selection and training seeds, and the tests that keep them apart
- [System architecture](docs/system-architecture.md)
- [Simulation model](docs/simulation-model.md)
- [Dispatching policies](docs/dispatching-policies.md)
- [Roadmap](ROADMAP.md) (issue-backed) and the [simulator feature plan](docs/roadmap.md)
- [Documentation](https://darg-labs.github.io/waremax/)

## Citation

If you use WareMax in your research, please cite it (see also [`CITATION.cff`](CITATION.cff)):

```bibtex
@unpublished{waremax2026,
  title  = {When Does Learning to Dispatch Help? A Deterministic Benchmark
            and a Controllability Principle for Reward Design in Warehouse Robotics},
  author = {Sarkar, Dipankar},
  note   = {WareMax benchmark; \url{https://github.com/darg-labs/waremax}},
  year   = {2026}
}
```

## Contributing

Contributions are welcome: bug reports, scenarios, heuristic baselines, reward modes, RL algorithms and LLM-agent harnesses. See [CONTRIBUTING.md](CONTRIBUTING.md) and the [Code of Conduct](CODE_OF_CONDUCT.md).

- **What's planned:** [ROADMAP.md](ROADMAP.md) (Now, Next, Later), and the org-wide [Darg Labs roadmap board](https://github.com/orgs/darg-labs/projects/1).
- **Where to start:** [good first issues](https://github.com/darg-labs/waremax/issues?q=is%3Aopen+label%3A%22good+first+issue%22), small and with pointers. Comment on an issue to claim it.
- **Research collaborators are welcome:** the open learned-baseline and Research-v0 questions are labelled [`research`](https://github.com/darg-labs/waremax/issues?q=is%3Aopen+label%3Aresearch). Report security issues privately via [GitHub](https://github.com/darg-labs/waremax/security/advisories/new) (see [SECURITY.md](SECURITY.md)).
- **Pick a track:** the [contributor track threads](https://github.com/orgs/darg-labs/discussions/9) list open tickets by kind of work; WareMax tickets carry `track:` labels such as [benchmarks and data](https://github.com/darg-labs/waremax/issues?q=is%3Aopen+label%3A%22track%3A+benchmarks-and-data%22), [robot learning](https://github.com/darg-labs/waremax/issues?q=is%3Aopen+label%3A%22track%3A+robot-learning%22) and [fleets and operations](https://github.com/darg-labs/waremax/issues?q=is%3Aopen+label%3A%22track%3A+fleets-and-ops%22).
- **Questions and ideas:** [Discussions](https://github.com/orgs/darg-labs/discussions).

```bash
cargo test --workspace                                    # Rust unit and determinism tests
pip install -e "./crates/waremax-gym[test]" && pytest crates/waremax-gym/python/tests
```

Please open an issue before substantial changes so we can agree on direction.

## License

MIT. See [LICENSE](LICENSE). Copyright (c) 2025-2026 the Darg Labs contributors.

The benchmark results and receipts under
[`crates/waremax-gym/python/results/`](crates/waremax-gym/python/results), the PPO
model manifests there, and the PPO model files attached to the
[v0.2.0 release](https://github.com/darg-labs/waremax/releases/tag/v0.2.0) are released
under the same MIT licence as the code. Models that WareMax only calls, such as the
local LLMs in the LLM-agent baselines, keep their own licences and are not
redistributed here. Contributions are accepted under the same licence; see
[CONTRIBUTING.md](CONTRIBUTING.md#license).

<sub>Keywords: warehouse robotics, robotic mobile fulfillment system, RMFS, AMR, autonomous mobile robot, discrete-event simulation, DES, reinforcement learning benchmark, Gymnasium environment, MaskablePPO, LLM agents, tool use, OpenEnv, dispatching, task allocation, Kiva, fleet sizing, throughput, p95 lateness, Rust, PyO3.</sub>

[Documentation](https://darg-labs.github.io/waremax/)

## More from Darg Labs

- [rus](https://github.com/darg-labs/rus) ([docs](https://darg-labs.github.io/rus/)): a Rust robotics runtime where an LLM plans, RL policies act and an answer-set shield checks every step.
- [popgen](https://github.com/darg-labs/popgen) ([docs](https://darg-labs.github.io/popgen/)): an agent-based population simulator with Gymnasium and PettingZoo environments.
- [haud](https://github.com/darg-labs/haud) ([docs](https://darg-labs.github.io/haud/)): a safety shield for robot policies: answer-set rules checked before every action.
- [opsgym](https://github.com/skelf-labs/opsgym) ([docs](https://skelf-labs.github.io/opsgym/)) (from our sister lab Skelf Labs): procedural operations-research tasks with exact, solver-checked verifiers for RL and evaluation.
- Questions, ideas and show-and-tell: [Darg Labs discussions](https://github.com/orgs/darg-labs/discussions)

---

<sub>A Darg Labs project · Scotland, UK · <a href="https://github.com/darg-labs">github.com/darg-labs</a></sub>
