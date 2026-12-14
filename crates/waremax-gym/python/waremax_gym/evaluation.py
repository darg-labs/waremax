"""Run one evaluation episode of a named policy and return its KPIs.

Shared by ``benchmark.py`` (the baseline tables) and ``headroom_sweep.py`` (the
v1 scenario selection), so both measure policies the same way. Policies:

- a built-in heuristic name (``nearest_robot``, ``least_busy``, ``round_robin``,
  ``auction``, ``workload_balanced``): every decision is delegated to it
  (``step_heuristic``), which reproduces the pure heuristic run exactly;
- ``random_masked``: a uniformly random valid action, from
  ``numpy.random.default_rng(seed)``;
- ``rollout:<base>[:<samples>[:<horizon>[:<top>]]]``: :class:`RolloutPolicy`
  over ``<base>``, with the true future (``samples`` = 0, the default) or
  ``samples`` resampled futures, a look-ahead of ``horizon`` simulated seconds
  (``end``, the default, runs to the end of the episode) and at most ``top``
  candidates evaluated per decision (default: all).
"""

from __future__ import annotations

import time

import numpy as np

from waremax_gym._native import HEURISTICS
from waremax_gym.env import WaremaxAllocEnv
from waremax_gym.rollout import RolloutPolicy


def parse_rollout(policy: str) -> RolloutPolicy | None:
    """``rollout:<base>[:<samples>[:<horizon>[:<top>]]]`` -> RolloutPolicy, else None."""
    if not policy.startswith("rollout:"):
        return None
    parts = policy.split(":")[1:] + [""] * 3
    base, samples, horizon, top = parts[:4]
    if base not in HEURISTICS:
        raise ValueError(f"unknown rollout base {base!r}")
    return RolloutPolicy(
        base=base,
        samples=int(samples or 0),
        horizon_s=None if horizon in ("", "end") else float(horizon),
        max_candidates=int(top) if top else None,
    )


def run_episode(scenario_kwargs: dict, policy: str, seed: int, reward_mode: str = "routed") -> dict:
    """One seeded episode of ``policy`` on a scenario given by its simulator kwargs."""
    rollout = parse_rollout(policy)
    if rollout is None and policy != "random_masked" and policy not in HEURISTICS:
        raise ValueError(f"unknown policy {policy!r}")
    env = WaremaxAllocEnv(
        reward_mode=reward_mode, snapshots=rollout is not None, **scenario_kwargs
    )
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    obs, info = env.reset(seed=seed)
    done, ret, decisions, rollouts = False, 0.0, 0, 0
    while not done:
        if rollout is not None:
            if int(obs["action_mask"].sum()) > 1:
                rollouts += 1
            obs, r, done, _, info = rollout.act(env, obs, decisions, seed)
        elif policy == "random_masked":
            action = int(rng.choice(np.flatnonzero(obs["action_mask"])))
            obs, r, done, _, info = env.step(action)
        else:
            obs, r, done, _, info = env.step_heuristic(policy)
        ret += r
        decisions += 1
    wall = time.perf_counter() - t0
    return {
        "policy": policy,
        "seed": seed,
        "decisions": decisions,
        "rollout_decisions": rollouts,
        "wall_s": round(wall, 3),
        "return_routed": round(ret, 6),
        "on_time_pct": round(100.0 * info["on_time_rate"], 6),
        "service_level_pct": round(100.0 * info["service_level"], 6),
        "p95_lateness_s": round(info["p95_lateness_s"], 6),
        "throughput_per_hour": round(info["throughput_per_hour"], 6),
        "orders_completed": info["orders_completed"],
        "orders_late": info["orders_late"],
        "orders_open_overdue": info["orders_open_overdue"],
        "avg_cycle_time_s": round(info["avg_cycle_time_s"], 6),
    }
