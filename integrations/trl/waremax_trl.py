"""WareMax as a TRL ``environment_factory`` environment (experimental).

TRL's ``GRPOTrainer(environment_factory=...)`` creates one instance per rollout,
calls ``reset(**dataset_row)`` (the returned string is appended to the user
prompt), exposes every other public method as a tool, and, because the class
defines ``get_reward``, lets the environment own the reward. See
``grpo_example.py`` for a training script.

Each dataset row selects the episode: ``{"prompt": [...], "seed": 3,
"scenario": "StandardTight"}``.
"""

from __future__ import annotations

from waremax_gym import WarehouseOperator


class WarehouseOperatorEnv:
    """One simulated warehouse shift per rollout, operated through tool calls."""

    def __init__(self, scenario: str = "StandardTight", default_policy: str = "nearest_robot"):
        self._op = WarehouseOperator(scenario, seed=0, default_policy=default_policy)

    def reset(self, seed: int = 0, scenario: str | None = None, **_row) -> str:
        """Start the shift selected by the dataset row; returns the briefing."""
        return self._op.reset(scenario=scenario, seed=int(seed))

    def get_state(self) -> str:
        """Describe the pending dispatch decision: simulated time, the task and its
        deadline, the destination station's queue, and the candidate robots."""
        return self._op.get_state()

    def query_orders(self, limit: int) -> str:
        """List open orders, earliest deadline first.

        Args:
            limit: maximum number of orders to list (1-32).
        """
        return self._op.query_orders(limit)

    def assign_task(self, robot_id: int) -> str:
        """Assign the pending task to a candidate robot and advance to the next decision.

        Args:
            robot_id: id of a candidate robot listed by get_state.
        """
        return self._op.assign_task(robot_id)

    def defer_task(self) -> str:
        """Leave the pending task unassigned; it is offered again at the next dispatch round."""
        return self._op.defer_task()

    def advance_time(self, minutes: float, policy: str) -> str:
        """Let a built-in dispatcher make every decision for a stretch of simulated time.

        Args:
            minutes: simulated minutes to hand over (0.1-60).
            policy: nearest_robot, least_busy, round_robin, auction or workload_balanced.
        """
        return self._op.advance_time(minutes, policy)

    def finish(self, policy: str) -> str:
        """Hand the rest of the shift to a built-in dispatcher and report the final KPIs.

        Args:
            policy: nearest_robot, least_busy, round_robin, auction or workload_balanced.
        """
        return self._op.finish(policy)

    def get_reward(self) -> float:
        """End-of-shift service level in [0, 1] (unfinished shifts are completed first)."""
        return self._op.get_reward()
