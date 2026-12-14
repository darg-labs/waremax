"""WareMax warehouse-operator environment for OpenEnv (experimental).

An :class:`openenv` ``MCPEnvironment`` whose MCP tools drive a
:class:`waremax_gym.WarehouseOperator`: the agent is the dispatch operator for
one simulated shift. The episode ends when the shift ends (``finish`` or the
last decision), or when the tool-call budget runs out, in which case the
remaining decisions are made by the operator's default heuristic. The terminal
observation carries ``done=True`` and ``reward`` = the end-of-shift service
level in [0, 1], computed by the deterministic simulator.
"""

from __future__ import annotations

from typing import Any, Optional
from uuid import uuid4

from fastmcp import FastMCP
from openenv.core.env_server.mcp_environment import MCPEnvironment
from openenv.core.env_server.mcp_types import CallToolAction
from openenv.core.env_server.types import Action, Observation, State

from waremax_gym import SCENARIOS, WarehouseOperator


class WarehouseOpsState(State):
    """Episode state: scenario, seed, decisions so far, and the result once done."""

    scenario: str = ""
    seed: int = 0
    done: bool = False
    decisions: int = 0
    action_log: list = []
    result: Optional[dict] = None


class WarehouseOpsEnvironment(MCPEnvironment):
    """One simulated warehouse shift per episode, operated through MCP tools.

    Args:
        scenario: default scenario name (see ``waremax_gym.SCENARIOS``).
        default_policy: heuristic that makes any decisions left when the episode ends.
        max_tool_calls: tool calls allowed per episode before the shift is finished
            automatically.
    """

    SUPPORTS_CONCURRENT_SESSIONS = True

    def __init__(
        self,
        scenario: str = "StandardTight",
        default_policy: str = "nearest_robot",
        max_tool_calls: int = 200,
    ):
        mcp = FastMCP("waremax_ops")
        self._op = WarehouseOperator(scenario, seed=0, default_policy=default_policy)
        self.max_tool_calls = max_tool_calls
        op = lambda: self._op  # noqa: E731  (tools always see the current episode)

        @mcp.tool
        def get_state() -> str:
            """Describe the pending dispatch decision: simulated time, the task, its
            order's deadline, the destination station's queue, and the candidate robots
            (id, distance to pickup, minimum travel time, queued tasks, battery)."""
            return op().get_state()

        @mcp.tool
        def query_orders(limit: int = 10) -> str:
            """List open orders, earliest deadline first (at most `limit`, 1-32)."""
            return op().query_orders(limit)

        @mcp.tool
        def assign_task(robot_id: int) -> str:
            """Assign the pending task to a candidate robot from get_state, then advance
            the simulation to the next decision."""
            return op().assign_task(robot_id)

        @mcp.tool
        def defer_task() -> str:
            """Leave the pending task unassigned; it is offered again at the next
            dispatch round."""
            return op().defer_task()

        @mcp.tool
        def advance_time(minutes: float, policy: str = "") -> str:
            """Let a built-in dispatcher (nearest_robot, least_busy, round_robin, auction,
            workload_balanced; empty = default) make every decision for the next
            `minutes` of simulated time (0.1-60)."""
            return op().advance_time(minutes, policy)

        @mcp.tool
        def finish(policy: str = "") -> str:
            """Hand the rest of the shift to a built-in dispatcher and end the episode."""
            return op().finish(policy)

        super().__init__(mcp)
        self._state = WarehouseOpsState(episode_id=str(uuid4()), step_count=0)
        self._final: Optional[Observation] = None
        self._next_seed = 0

    # ------------------------------------------------------------------ OpenEnv API

    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        scenario: Optional[str] = None,
        **kwargs: Any,
    ) -> Observation:
        """Start a shift. Without a seed, seeds 0, 1, 2, ... are used in turn."""
        if scenario is not None and scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario {scenario!r}; known: {sorted(SCENARIOS)}")
        if seed is None:
            seed = self._next_seed
            self._next_seed += 1
        briefing = self._op.reset(scenario=scenario, seed=int(seed))
        self._state = WarehouseOpsState(
            episode_id=episode_id or str(uuid4()),
            step_count=0,
            scenario=self._op.scenario,
            seed=self._op.seed,
        )
        self._final = None
        return Observation(
            done=False,
            reward=0.0,
            metadata={"briefing": briefing, "scenario": self._op.scenario, "seed": self._op.seed},
        )

    def _step_impl(self, action: Action, timeout_s: Optional[float] = None, **kwargs: Any):
        return Observation(
            done=False,
            reward=0.0,
            metadata={"error": f"unsupported action {type(action).__name__}; use MCP tools"},
        )

    def _after_tool(self, action: Action, obs: Observation) -> Observation:
        if isinstance(action, CallToolAction):
            self._state.step_count += 1
        if not self._op.done and self._state.step_count >= self.max_tool_calls:
            self._op.finish()
        self._state.decisions = len(self._op.action_log)
        if self._op.done:
            result = self._op.result()
            self._state.done = True
            self._state.result = result
            self._state.action_log = result["action_log"]
            obs.done = True
            obs.reward = result["reward"]
            obs.metadata = {**obs.metadata, "result": result}
            self._final = obs.model_copy(deep=True)
        else:
            obs.reward = 0.0
        return obs

    def step(self, action: Action, timeout_s: Optional[float] = None, **kwargs: Any):
        if self._final is not None:
            return self._final.model_copy(deep=True)
        return self._after_tool(action, super().step(action, timeout_s=timeout_s, **kwargs))

    async def step_async(self, action: Action, timeout_s: Optional[float] = None, **kwargs: Any):
        if self._final is not None:
            return self._final.model_copy(deep=True)
        obs = await super().step_async(action, timeout_s=timeout_s, **kwargs)
        return self._after_tool(action, obs)

    @property
    def state(self) -> WarehouseOpsState:
        return self._state
