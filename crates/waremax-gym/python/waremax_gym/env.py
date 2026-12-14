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
        **scenario_kwargs: forwarded to the simulator: ``preset``, ``scenario_path``,
            ``duration_minutes``, ``warmup_minutes``, ``due_time_minutes``, ``n_robots``,
            ``order_rate``, ``node_capacity``, ``edge_capacity``, ``congestion_weight``,
            ``smart_bins``, ``inventory_skus``.
    """

    metadata = {"render_modes": []}

    def __init__(self, reward_mode: str | None = None, base_seed: int = 0, **scenario_kwargs):
        super().__init__()
        self.reward_mode = reward_mode
        self.scenario_kwargs = dict(scenario_kwargs)
        self._env = _native.WaremaxEnv(reward_mode=reward_mode, **scenario_kwargs)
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
