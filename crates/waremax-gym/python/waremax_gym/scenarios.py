"""Named benchmark scenarios and their versioned Gymnasium IDs.

Each scenario is a dict of overrides forwarded to the simulator (preset,
horizon, due time, fleet size, order rate, traffic capacity). The four
benchmark scenarios are the ones used for the committed results under
``python/results/`` (where they appear as ``standard_mod``, ``standard_tight``,
``peak_tight`` and ``congested``); ``Quick`` is a small smoke-test scenario.

Registered IDs follow ``Waremax/<Scenario>-v0``. The version is bumped
whenever a change would alter trajectories for a fixed (seed, action sequence):
scenario parameters, observation or reward definitions, or simulator dynamics.
"""

from __future__ import annotations

import gymnasium as gym

ENV_VERSION = 0

#: Default reward mode of the registered IDs (override with ``gym.make(..., reward_mode=...)``).
DEFAULT_REWARD_MODE = "routed"

SCENARIOS: dict[str, dict] = {
    # Smoke test: 5x5 grid, 3 robots, the preset's own order stream.
    "Quick": dict(preset="quick", duration_minutes=10.0, warmup_minutes=0.0),
    # 10x10 grid, 10 robots, 2-minute fixed due times relaxed to 3 minutes.
    "StandardModerate": dict(
        preset="standard", duration_minutes=15.0, warmup_minutes=0.0, due_time_minutes=3.0
    ),
    # Same layout with 2-minute due times: SLA pressure.
    "StandardTight": dict(
        preset="standard", duration_minutes=15.0, warmup_minutes=0.0, due_time_minutes=2.0
    ),
    # 15x15 grid, 20 robots, peak-hour arrival rate, 2-minute due times.
    "PeakTight": dict(
        preset="peak_hours", duration_minutes=12.0, warmup_minutes=0.0, due_time_minutes=2.0
    ),
    # Undersized fleet, high order rate and tight node/edge capacity: congestion-bound.
    "Congested": dict(
        preset="standard",
        duration_minutes=15.0,
        warmup_minutes=0.0,
        due_time_minutes=4.0,
        n_robots=12,
        order_rate=5.0,
        node_capacity=1,
        edge_capacity=2,
    ),
}

#: Names used for the same scenarios in ``experiments.py`` and ``results/runs.csv``.
LEGACY_NAMES: dict[str, str] = {
    "standard_tight": "StandardTight",
    "standard_mod": "StandardModerate",
    "peak_tight": "PeakTight",
    "congested": "Congested",
}

#: Benchmark scenarios (excludes the Quick smoke test).
BENCHMARK_SCENARIOS: tuple[str, ...] = ("StandardModerate", "StandardTight", "PeakTight", "Congested")


def env_id(name: str, version: int = ENV_VERSION) -> str:
    """Gymnasium ID for a scenario name, e.g. ``Waremax/StandardTight-v0``."""
    return f"Waremax/{name}-v{version}"


ENV_IDS: tuple[str, ...] = tuple(env_id(name) for name in SCENARIOS)


def scenario_kwargs(name: str) -> dict:
    """Simulator overrides for a scenario (accepts the legacy snake_case names too)."""
    name = LEGACY_NAMES.get(name, name)
    try:
        return dict(SCENARIOS[name])
    except KeyError:
        raise ValueError(f"unknown scenario {name!r}; known: {sorted(SCENARIOS)}") from None


def register_envs() -> None:
    """Register every scenario as ``Waremax/<Scenario>-v0`` (idempotent)."""
    for name, kwargs in SCENARIOS.items():
        eid = env_id(name)
        if eid in gym.registry:
            continue
        gym.register(
            id=eid,
            entry_point="waremax_gym.env:WaremaxAllocEnv",
            kwargs={**kwargs, "reward_mode": DEFAULT_REWARD_MODE},
        )
