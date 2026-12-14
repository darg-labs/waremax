"""Snapshot / restore / fork and rollout through the Python bindings."""

from __future__ import annotations

import numpy as np
import pytest

from waremax_gym import WaremaxAllocEnv, scenario_kwargs
from waremax_gym.evaluation import run_episode
from waremax_gym.rollout import RolloutPolicy

KW = dict(scenario_kwargs("StandardTight"), duration_minutes=8.0)


def make(**extra):
    return WaremaxAllocEnv(reward_mode="routed", snapshots=True, **KW, **extra)


def policy(k, valid):
    """A fixed, state-dependent action rule."""
    return int(valid[k % len(valid)])


def advance(env, seed, k):
    obs, _ = env.reset(seed=seed)
    for i in range(k):
        obs, _, done, _, _ = env.step(policy(i, np.flatnonzero(obs["action_mask"])))
        assert not done
    return obs


def continuation(env, obs, k0):
    trace, k, done = [], k0, False
    while not done:
        obs, r, done, _, info = env.step(policy(k, np.flatnonzero(obs["action_mask"])))
        trace.append((obs["robots"].tobytes(), obs["task"].tobytes(),
                      obs["action_mask"].tobytes(), r, sorted(info.items())))
        k += 1
    return trace


@pytest.mark.parametrize("k", [0, 5, 17])
def test_restore_gives_an_identical_continuation(k):
    env = make()
    obs = advance(env, 123, k)
    snap = env.snapshot()
    assert snap.seed == 123 and snap.num_candidates == int(obs["action_mask"].sum())
    original = continuation(env, obs, k)
    for target in (env, make()):
        obs2, info = target.restore(snap)
        for key in obs:
            np.testing.assert_array_equal(obs2[key], obs[key])
        assert info["episode_seed"] == 123
        assert continuation(target, obs2, k) == original


def test_fork_is_independent():
    env = make()
    obs = advance(env, 9, 6)
    other, obs2, _ = env.fork()
    a = continuation(other, obs2, 6)
    b = continuation(env, obs, 6)
    assert a == b


def test_snapshots_require_opt_in():
    env = WaremaxAllocEnv(reward_mode="routed", **KW)
    env.reset(seed=1)
    with pytest.raises(ValueError, match="disabled"):
        env.snapshot()


def test_oracle_rollout_value_of_delegation_is_exact():
    env = make()
    advance(env, 77, 4)
    values, base_value, base_action = env.rollout(base="round_robin")
    n = int(env.action_masks().sum())
    assert np.all(np.isfinite(values[:n])) and np.all(np.isnan(values[n:]))
    assert base_action is None or 0 <= base_action < n
    other, _, _ = env.fork()
    done = False
    while not done:
        _, _, done, _, info = other.step_heuristic("round_robin")
    assert info["service_level"] == base_value


def test_rollout_policy_smoke():
    # Tiny horizon and short episode: exercises the whole policy path cheaply.
    env = make()
    pol = RolloutPolicy(base="nearest_robot", horizon_s=30.0, samples=1)
    obs, _ = env.reset(seed=5)
    done, k = False, 0
    while not done:
        obs, _, done, _, info = pol.act(env, obs, k, 5)
        k += 1
    assert 0.0 <= info["service_level"] <= 1.0


def test_oracle_rollout_is_never_worse_than_its_base():
    # Rollout to the end of the episode on the true future, breaking ties
    # towards the base heuristic, cannot do worse than the base heuristic.
    for seed in (2, 3):
        base = run_episode(KW, "nearest_robot", seed)
        roll = run_episode(KW, "rollout:nearest_robot", seed)
        assert roll["service_level_pct"] >= base["service_level_pct"]
