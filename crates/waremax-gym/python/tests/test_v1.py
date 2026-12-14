"""The -v1 environments: registration, observation layout, determinism, rollout smoke."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from waremax_gym import HEURISTICS, run_baseline
from waremax_gym.rollout import RolloutPolicy
from waremax_gym.scenarios import (
    BENCHMARK_SCENARIOS_V1,
    ENV_IDS_V1,
    ROLLOUT_POLICIES,
    SCENARIOS_V1,
    SWEEP_CANDIDATES_V1,
    env_id,
    scenario_kwargs,
)

SHORT = dict(duration_minutes=4.0)


def test_v1_ids_are_registered_with_the_v1_observation():
    assert set(ENV_IDS_V1) == {f"Waremax/{name}-v1" for name in SCENARIOS_V1}
    assert set(BENCHMARK_SCENARIOS_V1) == set(SCENARIOS_V1)
    for eid in ENV_IDS_V1:
        env = gym.make(eid)
        assert env.observation_space["robots"].shape == (64, 10)
        assert env.observation_space["task"].shape == (7,)
        env.close()


def test_v1_scenarios_are_the_selected_sweep_candidates():
    # The registered scenarios must be exactly the sweep candidates they were
    # selected as (see results/headroom_sweep_v1.md).
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from headroom_sweep import ALL_CANDIDATES, causal_spec, oracle_spec

    for name, cand in SWEEP_CANDIDATES_V1.items():
        assert scenario_kwargs(name) == ALL_CANDIDATES[cand]
        base = ROLLOUT_POLICIES[name]["causal"].split(":")[1]
        assert base in HEURISTICS
        assert ROLLOUT_POLICIES[name] == {"oracle": oracle_spec(base), "causal": causal_spec(base)}


@pytest.mark.parametrize("eid", ENV_IDS_V1)
def test_check_env_v1(eid):
    env = gym.make(eid, **SHORT)
    check_env(env.unwrapped, skip_render_check=True)
    env.close()


def _trace(env, seed):
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    out, done = [], False
    while not done:
        a = int(rng.choice(np.flatnonzero(obs["action_mask"])))
        obs, r, done, _, info = env.step(a)
        out.append((obs["robots"].tobytes(), obs["task"].tobytes(), r))
    return out, json.dumps(info, sort_keys=True)


@pytest.mark.parametrize("name", BENCHMARK_SCENARIOS_V1)
def test_v1_same_seed_and_actions_reproduce_exactly(name):
    a = _trace(gym.make(env_id(name), **SHORT).unwrapped, 3)
    b = _trace(gym.make(env_id(name), **SHORT).unwrapped, 3)
    assert a == b


@pytest.mark.parametrize("name", BENCHMARK_SCENARIOS_V1)
def test_v1_delegated_heuristics_match_pure_runs(name):
    # Delegating every decision through the v1 env (v1 observations) reproduces
    # the pure-Rust heuristic run: the observation layout does not touch dynamics.
    kw = dict(scenario_kwargs(name), **SHORT)
    for h in ("auction", "workload_balanced"):
        env = gym.make(env_id(name), **SHORT).unwrapped
        env.reset(seed=4)
        done = False
        while not done:
            _, _, done, _, info = env.step_heuristic(h)
        report = json.loads(run_baseline(h, seed=4, **kw))
        assert info["orders_completed"] == report["orders_completed"]
        assert info["on_time_rate"] == pytest.approx(1.0 - report["sla"]["sla_miss_rate"])


def test_v1_observation_features():
    name = next(n for n in BENCHMARK_SCENARIOS_V1 if "robot_speeds" in scenario_kwargs(n))
    speeds = scenario_kwargs(name)["robot_speeds"]
    env = gym.make(env_id(name), **SHORT).unwrapped
    obs, _ = env.reset(seed=1)
    ctx = env.decision_context()
    n = len(ctx["candidates"])
    # Column 8: max speed / 3 m/s; column 9: estimated travel time / 120 s.
    assert set(np.round(obs["robots"][:n, 8] * 3.0, 6)) <= {round(s, 6) for s in speeds}
    eta = np.array([c["est_travel_s"] for c in ctx["candidates"]])
    np.testing.assert_allclose(obs["robots"][:n, 9], np.clip(eta / 120.0, 0, 1), atol=1e-6)
    # Task column 6: minutes until due / 5, clamped to [-1, 1].
    slack = (ctx["due_s"] - ctx["sim_time_s"]) / 300.0
    assert obs["task"][6] == pytest.approx(np.clip(slack, -1, 1), abs=1e-6)
    # The first 8 robot columns and 6 task columns are the v0 layout.
    v0 = gym.make(env_id(name), observation_version=0, **SHORT).unwrapped
    obs0, _ = v0.reset(seed=1)
    np.testing.assert_array_equal(obs["robots"][:, :8], obs0["robots"])
    np.testing.assert_array_equal(obs["task"][:6], obs0["task"])


@pytest.mark.parametrize("name", BENCHMARK_SCENARIOS_V1)
def test_v1_rollout_smoke(name):
    # Tiny horizon, one sampled future, two candidates: the whole rollout path, cheaply.
    env = gym.make(env_id(name), snapshots=True, duration_minutes=2.0).unwrapped
    pol = RolloutPolicy(base="nearest_robot", horizon_s=20.0, samples=1, max_candidates=2)
    obs, _ = env.reset(seed=6)
    done, k = False, 0
    while not done:
        obs, _, done, _, info = pol.act(env, obs, k, 6)
        k += 1
    assert 0.0 <= info["service_level"] <= 1.0
