"""Named benchmark scenarios and their versioned Gymnasium IDs.

Each scenario is a dict of overrides forwarded to the simulator (preset,
horizon, due time, fleet size, order rate, traffic capacity, ...).

**v0** (``Waremax/<Scenario>-v0``, :data:`SCENARIOS`): the four original
benchmark scenarios, used for the committed results under ``python/results/``
(where they appear as ``standard_mod``, ``standard_tight``, ``peak_tight`` and
``congested``), and ``Quick``, a small smoke-test scenario. Their trajectories
are frozen.

**v1** (``Waremax/<Scenario>-v1``, :data:`SCENARIOS_V1`): scenarios selected
for dispatching headroom by ``headroom_sweep.py`` (see ``docs/headroom.md``).
They use the busy-aware ``auction`` and ``workload_balanced`` heuristics
(``consider_busy_robots=True``), and their registered IDs use the v1
observation layout (``observation_version=1``).

A scenario's version is bumped whenever a change would alter trajectories for
a fixed (seed, action sequence): scenario parameters, observation or reward
definitions, or simulator dynamics.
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


# -- v1 -------------------------------------------------------------------------

V1_VERSION = 1

#: Settings shared by every v1 scenario: the ``peak_hours`` layout (15x15 grid,
#: 6 pick stations) with 40 robots alternating between 0.5 and 2.0 m/s, a
#: 12-minute shift, no warm-up, and busy-aware ``auction`` / ``workload_balanced``.
_V1_COMMON = dict(
    warmup_minutes=0.0,
    consider_busy_robots=True,
    preset="peak_hours",
    duration_minutes=12.0,
    n_robots=40,
    robot_speeds=[0.5, 2.0],
)

#: v1 scenarios: simulator overrides (also accepted by :func:`run_baseline`).
#: Each one is a candidate of ``headroom_sweep.py``, named in
#: :data:`SWEEP_CANDIDATES_V1`; the selection is in ``results/headroom_sweep_v1.md``.
SCENARIOS_V1: dict[str, dict] = {
    # 9 orders/min; 30% urgent (due in 1 min, offered first), the rest due in 4 min.
    "MixedFleetUrgent": dict(
        _V1_COMMON,
        order_rate=9.0,
        due_time_minutes=4.0,
        urgent_fraction=0.3,
        urgent_due_minutes=1.0,
        priority_policy="due_time",
    ),
    # 9 orders/min, every order due 1 min after arrival.
    "MixedFleetTight": dict(_V1_COMMON, order_rate=9.0, due_time_minutes=1.0),
    # 12 orders/min, every order due 1 min after arrival.
    "MixedFleetTightPeak": dict(_V1_COMMON, order_rate=12.0, due_time_minutes=1.0),
    # Hard band (stage 3 of the sweep): 9 orders/min, every order due 30 s after arrival.
    "MixedFleetTight30s": dict(_V1_COMMON, order_rate=9.0, due_time_minutes=0.5),
}

#: The ``headroom_sweep.py`` candidate each v1 scenario was selected as
#: (``MixedFleetTight30s`` by the hard-band stage, ``--stage hard``).
SWEEP_CANDIDATES_V1: dict[str, str] = {
    "MixedFleetUrgent": "big-mix-urg-r9",
    "MixedFleetTight": "big-mix-due1-r9",
    "MixedFleetTightPeak": "big-mix-due1-r12",
    "MixedFleetTight30s": "big-mix-due0.5-r9",
}

#: v1 benchmark scenarios, easiest first (by the best heuristic on the selection seeds).
BENCHMARK_SCENARIOS_V1: tuple[str, ...] = tuple(SCENARIOS_V1)

#: Rollout reference policies benchmarked on each v1 scenario (spec format in
#: :mod:`waremax_gym.evaluation`): one-step rollout over the scenario's best
#: heuristic on the selection seeds, 300 s look-ahead, at most 8 candidates per
#: decision, on the true future (``oracle``) or 4 resampled futures (``causal``).
ROLLOUT_POLICIES: dict[str, dict[str, str]] = {
    name: {"oracle": "rollout:auction:0:300:8", "causal": "rollout:auction:4:300:8"}
    for name in SCENARIOS_V1
}

#: Observation layout of the registered v1 IDs.
V1_OBSERVATION_VERSION = 1

_VERSIONS = {**{name: ENV_VERSION for name in SCENARIOS},
             **{name: V1_VERSION for name in SCENARIOS_V1}}


def env_id(name: str, version: int | None = None) -> str:
    """Gymnasium ID for a scenario name, e.g. ``Waremax/StandardTight-v0``.

    The version defaults to the scenario's own (0 for :data:`SCENARIOS`, 1 for
    :data:`SCENARIOS_V1`).
    """
    if version is None:
        version = _VERSIONS.get(LEGACY_NAMES.get(name, name), ENV_VERSION)
    return f"Waremax/{name}-v{version}"


ENV_IDS_V0: tuple[str, ...] = tuple(env_id(name) for name in SCENARIOS)
ENV_IDS_V1: tuple[str, ...] = tuple(env_id(name) for name in SCENARIOS_V1)
#: Every registered ID, v0 then v1.
ENV_IDS: tuple[str, ...] = ENV_IDS_V0 + ENV_IDS_V1


def scenario_kwargs(name: str) -> dict:
    """Simulator overrides for a v0 or v1 scenario (accepts the legacy snake_case names too).

    For a v1 scenario these are the simulator settings only; the registered
    ``-v1`` ID additionally sets ``observation_version=1``.
    """
    name = LEGACY_NAMES.get(name, name)
    if name in SCENARIOS:
        return dict(SCENARIOS[name])
    if name in SCENARIOS_V1:
        return dict(SCENARIOS_V1[name])
    known = sorted([*SCENARIOS, *SCENARIOS_V1])
    raise ValueError(f"unknown scenario {name!r}; known: {known}")


def register_envs() -> None:
    """Register every scenario as ``Waremax/<Scenario>-v<N>`` (idempotent)."""
    entries = [(name, kw) for name, kw in SCENARIOS.items()]
    entries += [(name, {**kw, "observation_version": V1_OBSERVATION_VERSION})
                for name, kw in SCENARIOS_V1.items()]
    for name, kwargs in entries:
        eid = env_id(name)
        if eid in gym.registry:
            continue
        gym.register(
            id=eid,
            entry_point="waremax_gym.env:WaremaxAllocEnv",
            kwargs={**kwargs, "reward_mode": DEFAULT_REWARD_MODE},
        )
