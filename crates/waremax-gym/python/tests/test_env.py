"""Gymnasium contract tests for the WareMax environments."""

from __future__ import annotations

import json

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import waremax_gym
from waremax_gym import ENV_IDS, SCENARIOS, WaremaxAllocEnv, run_baseline, scenario_kwargs
from waremax_gym.scenarios import ENV_IDS_V0


def run_episode(env, seed, pick=lambda valid, rng: valid[0], rng=None):
    obs, info = env.reset(seed=seed)
    total, steps, term, trunc = 0.0, 0, False, False
    rewards = []
    while not (term or trunc):
        valid = np.flatnonzero(obs["action_mask"])
        assert valid.size > 0, "every non-terminal observation has a valid action"
        obs, r, term, trunc, info = env.step(int(pick(valid, rng)))
        total += r
        rewards.append(r)
        steps += 1
        assert steps < 100_000
    return total, steps, rewards, info


def test_ids_are_registered():
    assert set(ENV_IDS_V0) == {f"Waremax/{name}-v0" for name in SCENARIOS}
    assert set(ENV_IDS_V0) <= set(ENV_IDS)
    for eid in ENV_IDS:
        assert eid in gym.registry


@pytest.mark.parametrize("eid", ENV_IDS_V0)
def test_check_env(eid):
    env = gym.make(eid)
    check_env(env.unwrapped, skip_render_check=True)
    env.close()


def test_masked_episode_terminates_with_final_metrics():
    env = gym.make("Waremax/StandardTight-v0")
    _, steps, _, info = run_episode(env, seed=7)
    assert steps > 0
    assert info["sim_time_s"] == pytest.approx(15 * 60)
    for key in ("on_time_rate", "service_level", "orders_completed", "orders_open_overdue",
                "p95_lateness_s", "throughput_per_hour"):
        assert key in info
    assert 0.0 <= info["on_time_rate"] <= 1.0
    assert 0.0 <= info["service_level"] <= info["on_time_rate"] + 1e-12


def test_sim_time_is_monotone_and_reported_at_reset():
    env = WaremaxAllocEnv(**scenario_kwargs("StandardTight"), reward_mode="routed")
    obs, info = env.reset(seed=3)
    times = [info["sim_time_s"]]
    term = False
    while not term:
        obs, _, term, trunc, info = env.step(int(np.flatnonzero(obs["action_mask"])[0]))
        assert not trunc
        times.append(info["sim_time_s"])
    assert all(b >= a for a, b in zip(times, times[1:]))


def test_same_seed_and_actions_reproduce_exactly():
    env = gym.make("Waremax/PeakTight-v0")
    a = run_episode(env, 11, pick=lambda v, rng: rng.choice(v), rng=np.random.default_rng(0))
    b = run_episode(env, 11, pick=lambda v, rng: rng.choice(v), rng=np.random.default_rng(0))
    assert a[1] == b[1] and a[2] == b[2]
    assert a[3]["orders_completed"] == b[3]["orders_completed"]


def test_unseeded_resets_follow_the_last_explicit_seed():
    env = WaremaxAllocEnv(**scenario_kwargs("Quick"))
    env.reset(seed=5)
    first = [env.reset()[1]["episode_seed"] for _ in range(3)]
    env.reset(seed=5)
    second = [env.reset()[1]["episode_seed"] for _ in range(3)]
    assert first == second


def test_invalid_action_is_flagged_and_allocates_nothing():
    env = WaremaxAllocEnv(**scenario_kwargs("StandardTight"))
    obs, _ = env.reset(seed=1)
    invalid = int(np.flatnonzero(obs["action_mask"] == 0)[0])
    _, _, _, _, info = env.step(invalid)
    assert info["invalid_action"] is True
    assert info["prev_choice"] is None


def test_decision_context_lines_up_with_the_mask():
    env = WaremaxAllocEnv(**scenario_kwargs("StandardTight"))
    obs, info = env.reset(seed=2)
    ctx = env.decision_context()
    assert len(ctx["candidates"]) == int(obs["action_mask"].sum())
    assert ctx["sim_time_s"] == info["sim_time_s"]
    robot = ctx["candidates"][0]["robot_id"]
    _, _, _, _, info = env.step(0)
    assert info["prev_choice"] == robot


def test_delegating_to_a_heuristic_matches_run_baseline():
    kw = scenario_kwargs("StandardTight")
    for policy in waremax_gym.HEURISTICS:
        native = waremax_gym.WaremaxEnv(**kw)
        *_, info = native.reset(1003)
        done = info["done"]
        while not done:
            *_, done, info = native.step_heuristic(policy)
        report = json.loads(run_baseline(policy, seed=1003, **kw))
        assert info["orders_completed"] == report["orders_completed"], policy
        assert json.loads(native.last_report_json())["events_processed"] == report[
            "events_processed"
        ], policy


def test_fleets_larger_than_the_observation_are_rejected():
    with pytest.raises(ValueError, match="at most 64"):
        WaremaxAllocEnv(preset="stress_test")
