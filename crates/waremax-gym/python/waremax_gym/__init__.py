"""WareMax: deterministic warehouse task-allocation environments.

Importing this package registers the Gymnasium IDs ``Waremax/<Scenario>-v0`` and
``Waremax/<Scenario>-v1``::

    import gymnasium as gym
    import waremax_gym  # noqa: F401  (registers the IDs)

    env = gym.make("Waremax/StandardTight-v0")

Contents:

- :class:`WaremaxAllocEnv`: the Gymnasium environment (one step per allocation decision).
- :data:`SCENARIOS` / :data:`SCENARIOS_V1` / :data:`ENV_IDS`: the named benchmark
  scenarios (v0 and v1) and their IDs.
- :class:`RolloutPolicy`: the search-based reference policy (needs ``snapshots=True``).
- :func:`run_baseline`: run a built-in heuristic on a scenario and seed, returning the
  simulation report as JSON.
- :class:`WarehouseOperator`: a text/tool interface for LLM agents (experimental).
- :class:`ResearchSession` and ``Waremax/Research-v0``: run experiments on selection
  seeds, then submit a policy and a claim that the world checks on sealed seeds
  (experimental; ``docs/research-env.md``).
"""

from importlib.metadata import PackageNotFoundError, version

from waremax_gym._native import (
    HEURISTICS,
    MAX_OPEN_ORDERS,
    MAX_ROBOTS,
    ROBOT_FEATS,
    TASK_FEATS,
    WaremaxEnv,
    run_baseline,
)
from waremax_gym.env import WaremaxAllocEnv, make_env
from waremax_gym.operator import WarehouseOperator, replay
from waremax_gym.research import ResearchSession
from waremax_gym.research_env import RESEARCH_ENV_ID, RESEARCH_HELDOUT_ENV_ID, ResearchEnv
from waremax_gym.research_env import register as _register_research
from waremax_gym.rollout import RolloutPolicy
from waremax_gym.scenarios import (
    BENCHMARK_SCENARIOS,
    BENCHMARK_SCENARIOS_V1,
    DEFAULT_REWARD_MODE,
    ENV_IDS,
    SCENARIOS,
    SCENARIOS_V1,
    env_id,
    register_envs,
    scenario_kwargs,
)

try:
    __version__ = version("waremax-gym")
except PackageNotFoundError:  # running from a source tree
    __version__ = "0.0.0+unknown"

register_envs()
_register_research()

__all__ = [
    "BENCHMARK_SCENARIOS",
    "BENCHMARK_SCENARIOS_V1",
    "DEFAULT_REWARD_MODE",
    "ENV_IDS",
    "HEURISTICS",
    "MAX_OPEN_ORDERS",
    "MAX_ROBOTS",
    "RESEARCH_ENV_ID",
    "RESEARCH_HELDOUT_ENV_ID",
    "ROBOT_FEATS",
    "ResearchEnv",
    "ResearchSession",
    "RolloutPolicy",
    "SCENARIOS",
    "SCENARIOS_V1",
    "TASK_FEATS",
    "WarehouseOperator",
    "WaremaxAllocEnv",
    "WaremaxEnv",
    "env_id",
    "make_env",
    "register_envs",
    "replay",
    "run_baseline",
    "scenario_kwargs",
]
