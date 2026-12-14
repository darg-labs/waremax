"""Gymnasium environment for WareMax task-allocation dispatching.

One step is one allocation decision: which candidate robot serves the current
pick task. Decisions happen at irregular simulated times (a semi-Markov
decision process); ``info["sim_time_s"]`` carries the simulated time of each
decision. See ``docs/environment.md`` for the full contract.
"""

from __future__ import annotations

import json

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from waremax_gym import _native


class WaremaxAllocEnv(gym.Env):
    """Single-agent task-allocation SMDP over one WareMax scenario.

    Args:
        reward_mode: ``sparse``, ``dense`` (default when ``None``), ``attribution``,
            ``attribution_full`` or ``routed``.
        base_seed: seeds the sequence of per-episode simulator seeds used by
            ``reset()`` calls without an explicit seed.
        snapshots: keep the simulator copies that :meth:`snapshot`, :meth:`restore`,
            :meth:`fork` and :meth:`rollout` need. Off by default; it costs time
            and memory but does not change trajectories.
        **scenario_kwargs: forwarded to the simulator: ``preset``, ``scenario_path``,
            ``duration_minutes``, ``warmup_minutes``, ``due_time_minutes``, ``n_robots``,
            ``order_rate``, ``node_capacity``, ``edge_capacity``, ``congestion_weight``,
            ``smart_bins``, ``inventory_skus``, ``robot_speeds``, ``urgent_fraction``,
            ``urgent_due_minutes``, ``consider_busy_robots``, ``priority_policy``.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        reward_mode: str | None = None,
        base_seed: int = 0,
        snapshots: bool = False,
        **scenario_kwargs,
    ):
        super().__init__()
        self.reward_mode = reward_mode
        self.snapshots = snapshots
        self.scenario_kwargs = dict(scenario_kwargs)
        self._env = _native.WaremaxEnv(
            reward_mode=reward_mode, snapshots=snapshots, **scenario_kwargs
        )
        self.max_robots = self._env.max_robots
        self.robot_feats = self._env.robot_feats
        self.task_feats = self._env.task_feats

        self.observation_space = spaces.Dict(
            {
                "robots": spaces.Box(
                    low=-1.0,
                    high=1.0,
                    shape=(self.max_robots, self.robot_feats),
                    dtype=np.float32,
                ),
                "task": spaces.Box(low=-1.0, high=1.0, shape=(self.task_feats,), dtype=np.float32),
                "action_mask": spaces.Box(low=0, high=1, shape=(self.max_robots,), dtype=np.int8),
            }
        )
        self.action_space = spaces.Discrete(self.max_robots)

        # Per-episode simulator seeds for unseeded resets. An explicit
        # reset(seed=s) restarts this sequence from s, so a run is reproducible
        # from its first seed (Gymnasium seeding semantics).
        self._seed_rng = np.random.default_rng(base_seed)
        self._mask = np.zeros(self.max_robots, dtype=bool)

    def _make_obs(self, robot_feats, mask, task_feats):
        self._mask = np.asarray(mask, dtype=bool)
        return {
            "robots": np.asarray(robot_feats, dtype=np.float32).reshape(
                self.max_robots, self.robot_feats
            ),
            "task": np.asarray(task_feats, dtype=np.float32),
            "action_mask": self._mask.astype(np.int8),
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._seed_rng = np.random.default_rng(seed)
            episode_seed = int(seed)
        else:
            episode_seed = int(self._seed_rng.integers(0, 2**63 - 1))
        rf, mask, tf, info = self._env.reset(episode_seed)
        if info.pop("done"):
            raise RuntimeError(
                f"scenario produced no allocation decisions for seed {episode_seed}; "
                "check the order stream and horizon"
            )
        info["episode_seed"] = episode_seed
        return self._make_obs(rf, mask, tf), info

    def step(self, action):
        action = int(action)
        invalid = not (0 <= action < self.max_robots and bool(self._mask[action]))
        rf, mask, tf, reward, done, info = self._env.step(action)
        info["invalid_action"] = invalid
        obs = self._make_obs(rf, mask, tf)
        # The episode ends when the simulated shift (the scenario horizon) ends.
        # That is part of the task definition, so it is reported as termination;
        # nothing in the env truncates (add a TimeLimit wrapper if you want one).
        return obs, float(reward), bool(done), False, info

    # -- snapshots and rollout ------------------------------------------------

    def snapshot(self) -> _native.Snapshot:
        """Snapshot of the episode at the pending decision (needs ``snapshots=True``).

        Restoring it with :meth:`restore` and applying the same actions reproduces
        the original continuation exactly (observations, rewards, ``info``, report).
        """
        return self._env.snapshot()

    def restore(self, snapshot: _native.Snapshot):
        """Continue from ``snapshot`` instead of the current episode.

        Returns ``(obs, info)`` for the snapshotted decision, like :meth:`reset`.
        A snapshot can be restored many times, into any env with the same reward mode.
        """
        rf, mask, tf, info = self._env.restore(snapshot)
        info.pop("done")
        info["episode_seed"] = snapshot.seed
        return self._make_obs(rf, mask, tf), info

    def fork(self) -> tuple["WaremaxAllocEnv", dict, dict]:
        """An independent copy positioned at the pending decision: ``(env, obs, info)``."""
        snap = self.snapshot()
        other = WaremaxAllocEnv(
            reward_mode=self.reward_mode, snapshots=self.snapshots, **self.scenario_kwargs
        )
        obs, info = other.restore(snap)
        return other, obs, info

    def rollout(
        self,
        base: str = "nearest_robot",
        horizon_s: float | None = None,
        samples: int = 0,
        sample_seed: int = 0,
        candidates: list[int] | None = None,
    ) -> tuple[np.ndarray, float, int | None]:
        """Rollout value of every valid action at the pending decision.

        For each candidate ``i``, the simulator is copied, action ``i`` is applied
        and the ``base`` heuristic plays every later decision. The value is the
        service level ``horizon_s`` simulated seconds later (end of episode if
        ``None``). ``samples=0`` evaluates on the episode's actual future orders
        (clairvoyant); ``samples=k`` averages over ``k`` resampled futures.
        ``candidates`` restricts the evaluation to these action indices (the
        others are ``nan``).

        Returns ``(values, base_value, base_action)``: ``values`` has one entry per
        action (``nan`` where the action is masked); ``base_value`` is the value of
        delegating the decision to ``base`` (:meth:`step_heuristic`), which differs
        from ``values[base_action]`` only for a stateful heuristic such as
        ``round_robin``; ``base_action`` is the candidate ``base`` would choose,
        or ``None``.
        """
        scores, base_value, base_action = self._env.rollout(
            base, horizon_s, samples, sample_seed, candidates
        )
        values = np.full(self.max_robots, np.nan)
        values[: len(scores)] = scores
        return values, base_value, base_action

    def step_heuristic(self, name: str):
        """Let built-in heuristic ``name`` make the pending decision; same return as :meth:`step`.

        The heuristic keeps its own state across delegated decisions, so delegating
        every decision reproduces the pure heuristic run exactly.
        """
        rf, mask, tf, reward, done, info = self._env.step_heuristic(name)
        info["invalid_action"] = False
        obs = self._make_obs(rf, mask, tf)
        return obs, float(reward), bool(done), False, info

    def action_masks(self) -> np.ndarray:
        """Valid-action mask for the current decision (sb3-contrib MaskablePPO)."""
        return self._mask

    def decision_context(self) -> dict | None:
        """Raw context of the pending decision (candidate i is action i), or None."""
        return self._env.context()

    def last_report(self) -> dict | None:
        """Full simulation report of the most recently completed episode."""
        js = self._env.last_report_json()
        return json.loads(js) if js else None


def make_env(**kwargs) -> WaremaxAllocEnv:
    return WaremaxAllocEnv(**kwargs)
