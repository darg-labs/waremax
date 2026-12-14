"""A text/tool interface to WareMax for LLM agents (experimental).

:class:`WarehouseOperator` puts an agent in the role of a warehouse operator for
one simulated shift. The simulator stops at every task-allocation decision; the
agent inspects the pending decision and either assigns a robot itself, defers
the task, or hands a stretch of simulated time to a built-in dispatcher. Every
tool returns plain text, so the same object can back MCP tools (OpenEnv), TRL's
``environment_factory`` or a hand-written agent loop.

The episode's reward is a deterministic function of the simulator's end-of-shift
KPIs: the service level, i.e. orders completed on time divided by (orders
completed + orders still open past their due time at the end of the shift), in
[0, 1]. Unlike the plain on-time rate over completed orders, it cannot be raised
by leaving difficult orders unserved. Because the simulator is
deterministic, the whole episode is captured by ``(scenario, seed,
action_log)``: :func:`replay` re-runs an action log from scratch and returns
the same KPIs, so a grader can score a rollout without trusting the process
that produced it.

If the agent stops before the shift ends, the remaining decisions are made by
``default_policy`` when the result is requested, so every rollout gets a score.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from waremax_gym import _native
from waremax_gym.scenarios import scenario_kwargs

_FINAL_KEYS = (
    "service_level",
    "orders_completed",
    "orders_late",
    "orders_open",
    "orders_open_overdue",
    "on_time_rate",
    "p95_lateness_s",
    "avg_cycle_time_s",
    "p95_cycle_time_s",
    "throughput_per_hour",
    "robot_utilization",
)


@dataclass
class _Tally:
    completed: int = 0
    late: int = 0
    decisions: int = 0
    by_agent: int = 0
    deferred: int = 0
    delegated: dict = field(default_factory=dict)


def _fmt_s(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.0f}s"


class WarehouseOperator:
    """One simulated shift driven through text tools.

    Args:
        scenario: a scenario name from :data:`waremax_gym.SCENARIOS` (e.g. ``"StandardTight"``).
        seed: simulator seed; with ``scenario`` it fully determines the order stream.
        default_policy: heuristic that finishes the shift if the agent stops early,
            and the default for :meth:`advance_time`.
        reference_policy: heuristic whose KPIs on the same (scenario, seed) are
            reported for comparison (not used in the reward).
    """

    def __init__(
        self,
        scenario: str = "StandardTight",
        seed: int = 0,
        default_policy: str = "nearest_robot",
        reference_policy: str = "round_robin",
    ):
        for p in (default_policy, reference_policy):
            if p not in _native.HEURISTICS:
                raise ValueError(f"unknown policy {p!r}; choose from {list(_native.HEURISTICS)}")
        self.default_policy = default_policy
        self.reference_policy = reference_policy
        self.scenario = scenario
        self.seed = int(seed)
        self._env = None
        self._final: dict | None = None
        self.action_log: list[list] = []

    # ------------------------------------------------------------------ lifecycle

    def reset(self, scenario: str | None = None, seed: int | None = None) -> str:
        """Start a new shift and return a briefing for the agent."""
        if scenario is not None:
            self.scenario = scenario
        if seed is not None:
            self.seed = int(seed)
        self._kwargs = scenario_kwargs(self.scenario)
        self._horizon_s = 60.0 * float(self._kwargs.get("duration_minutes", 0.0)) or None
        self._env = _native.WaremaxEnv(reward_mode="sparse", **self._kwargs)
        self._tally = _Tally()
        self._final = None
        self.action_log = []
        *_, info = self._env.reset(self.seed)
        self._absorb(info)
        if info["done"]:
            self._final = {k: info.get(k) for k in _FINAL_KEYS}
        return self._briefing()

    @property
    def done(self) -> bool:
        """Whether the shift has ended."""
        return self._final is not None

    def _require_env(self):
        if self._env is None:
            raise RuntimeError("call reset() first")

    def _absorb(self, info: dict) -> None:
        self._tally.completed += int(info.get("completed_delta", 0))
        self._tally.late += int(info.get("late_delta", 0))

    def _step(self, kind: str, arg=None) -> dict:
        """Apply one decision and record it in the action log."""
        if kind == "robot":
            ctx = self._env.context()
            index = next(i for i, c in enumerate(ctx["candidates"]) if c["robot_id"] == arg)
            *_, done, info = self._env.step(index)
            self._tally.by_agent += 1
        elif kind == "defer":
            *_, done, info = self._env.step_noop()
            self._tally.deferred += 1
        else:
            *_, done, info = self._env.step_heuristic(arg)
            self._tally.delegated[arg] = self._tally.delegated.get(arg, 0) + 1
        self.action_log.append([kind, arg] if arg is not None else [kind])
        self._tally.decisions += 1
        self._absorb(info)
        if done:
            self._final = {k: info.get(k) for k in _FINAL_KEYS}
        return info

    # ------------------------------------------------------------------ tools

    def get_state(self) -> str:
        """Describe the pending dispatch decision: simulated time, the task, its order's
        deadline, the destination station's queue, and the candidate robots (id, distance
        to the pickup, minimum travel time, queued tasks, battery). Also shows the
        shift's progress so far."""
        self._require_env()
        if self.done:
            return "The shift has ended.\n" + self._final_summary()
        c = self._env.context()
        t = c["sim_time_s"]
        due = "no deadline" if c["due_s"] is None else f"due in {c['due_s'] - t:+.0f}s"
        lines = [
            f"Time {t:.0f}s of {self._horizon_s:.0f}s." if self._horizon_s else f"Time {t:.0f}s.",
            f"Pending decision: task {c['task_id']} (order {c['order_id']}, {due}, "
            f"qty {c['quantity']}) at node {c['pickup_node']} -> station {c['station']} "
            f"(queue {c['station_queue']}). {c['pending_tasks']} task(s) waiting in total.",
            f"Progress: {self._tally.completed} orders completed, {self._tally.late} of them late; "
            f"{self._tally.decisions} decisions made.",
            "Candidate robots (robot_id | distance m | min travel s | queued tasks | battery %):",
        ]
        for k in c["candidates"]:
            lines.append(
                f"  {k['robot_id']:>3} | {k['distance_m']:6.1f} | {k['est_travel_s']:6.1f} | "
                f"{k['queue_len']:>2} | {100 * k['battery_soc']:5.1f}"
            )
        return "\n".join(lines)

    def query_orders(self, limit: int = 10) -> str:
        """List open (incomplete) orders, earliest deadline first, with arrival time,
        time left until the deadline and tasks done out of total.

        Args:
            limit: maximum number of orders to list (1-32).
        """
        self._require_env()
        if self.done:
            return "The shift has ended; no open orders are tracked."
        c = self._env.context()
        t = c["sim_time_s"]
        limit = max(1, min(int(limit), _native.MAX_OPEN_ORDERS))
        rows = [
            f"{c['open_orders_total']} open order(s) at time {t:.0f}s "
            "(order_id | arrived s | time to deadline s | tasks done/total):"
        ]
        for o in c["open_orders"][:limit]:
            left = "n/a" if o["due_s"] is None else f"{o['due_s'] - t:+.0f}"
            rows.append(
                f"  {o['order_id']:>4} | {o['arrival_s']:6.0f} | {left:>6} | "
                f"{o['tasks_completed']}/{o['tasks_total']}"
            )
        return "\n".join(rows)

    def assign_task(self, robot_id: int) -> str:
        """Assign the pending task to one of the candidate robots listed by get_state,
        then advance the simulation to the next decision.

        Args:
            robot_id: id of a candidate robot from get_state.
        """
        self._require_env()
        if self.done:
            return "The shift has ended; no decision is pending."
        ctx = self._env.context()
        ids = [c["robot_id"] for c in ctx["candidates"]]
        try:
            rid = int(robot_id)
        except (TypeError, ValueError):
            rid = None
        if rid not in ids:
            return f"Robot {robot_id} is not a candidate for task {ctx['task_id']}. Candidates: {ids}."
        task = ctx["task_id"]
        self._step("robot", rid)
        return f"Assigned task {task} to robot {rid}. " + self._next_line()

    def defer_task(self) -> str:
        """Leave the pending task unassigned for now. It stays in the queue and is offered
        again at the next dispatch round (when a robot frees up or new work arrives)."""
        self._require_env()
        if self.done:
            return "The shift has ended; no decision is pending."
        task = self._env.context()["task_id"]
        self._step("defer")
        return f"Deferred task {task}. " + self._next_line()

    def advance_time(self, minutes: float, policy: str = "") -> str:
        """Let a built-in dispatcher make every decision for the next stretch of simulated
        time, then stop at the first decision after it.

        Args:
            minutes: how much simulated time to hand over (0.1-60).
            policy: one of nearest_robot, least_busy, round_robin, auction,
                workload_balanced. Empty means the operator's default policy.
        """
        self._require_env()
        if self.done:
            return "The shift has ended."
        policy = policy or self.default_policy
        if policy not in _native.HEURISTICS:
            return f"Unknown policy {policy!r}. Choose from {list(_native.HEURISTICS)}."
        try:
            minutes = float(minutes)
        except (TypeError, ValueError):
            return "minutes must be a number."
        if not 0.1 <= minutes <= 60.0:
            return "minutes must be between 0.1 and 60."
        start = self._env.context()["sim_time_s"]
        target = start + 60.0 * minutes
        n = 0
        while not self.done and self._env.context()["sim_time_s"] < target:
            self._step("heuristic", policy)
            n += 1
        return f"{policy} made {n} decision(s) from {start:.0f}s. " + self._next_line()

    def finish(self, policy: str = "") -> str:
        """Hand the rest of the shift to a built-in dispatcher and report the final KPIs.

        Args:
            policy: heuristic for the remaining decisions; empty means the default policy.
        """
        self._require_env()
        policy = policy or self.default_policy
        if policy not in _native.HEURISTICS:
            return f"Unknown policy {policy!r}. Choose from {list(_native.HEURISTICS)}."
        while not self.done:
            self._step("heuristic", policy)
        return "The shift has ended.\n" + self._final_summary()

    # ------------------------------------------------------------------ scoring

    def result(self) -> dict:
        """Final KPIs, reward and reference comparison (finishes the shift if needed)."""
        self._require_env()
        if not self.done:
            self.finish()
        ref = replay(self.scenario, self.seed, [], default_policy=self.reference_policy)
        out = dict(self._final)
        out.update(
            scenario=self.scenario,
            seed=self.seed,
            reward=float(out["service_level"]),
            reference_policy=self.reference_policy,
            reference_service_level=float(ref["service_level"]),
            service_level_vs_reference=float(out["service_level"]) - float(ref["service_level"]),
            decisions=self._tally.decisions,
            decisions_by_agent=self._tally.by_agent,
            decisions_deferred=self._tally.deferred,
            decisions_delegated=dict(self._tally.delegated),
            action_log=[list(a) for a in self.action_log],
        )
        return out

    def get_reward(self) -> float:
        """Episode reward: the end-of-shift service level in [0, 1]."""
        return self.result()["reward"]

    # ------------------------------------------------------------------ text helpers

    def _briefing(self) -> str:
        k = self._kwargs
        horizon = f"{k['duration_minutes']:g}-minute" if "duration_minutes" in k else "fixed-length"
        due = (
            f"Every order is due {k['due_time_minutes']:g} minutes after it arrives. "
            if "due_time_minutes" in k
            else ""
        )
        return (
            f"You are the dispatch operator of a robotic warehouse for one {horizon} shift "
            f"(scenario {self.scenario}, seed {self.seed}). Orders arrive over time and are "
            f"split into pick tasks; each task needs a robot to fetch the item and bring it "
            f"to a pick station. {due}Your goal is to maximise the service level: the share "
            f"of orders completed on time, where orders still open after their deadline at "
            f"the end of the shift count as misses.\n"
            f"The simulation pauses whenever a task needs a robot. Use get_state to see it, "
            f"then assign_task(robot_id), defer_task(), or advance_time(minutes, policy) to "
            f"let a built-in dispatcher decide for a while. query_orders lists open orders. "
            f"Call finish() when you are done; any decisions left are made by "
            f"{self.default_policy}.\n\n" + self.get_state()
        )

    def _next_line(self) -> str:
        if self.done:
            return "The shift has ended.\n" + self._final_summary()
        c = self._env.context()
        return (
            f"Next decision at {c['sim_time_s']:.0f}s: task {c['task_id']} with "
            f"{len(c['candidates'])} candidate robot(s)."
        )

    def _final_summary(self) -> str:
        f = self._final
        return (
            f"Final KPIs: service level {100 * f['service_level']:.1f}%, "
            f"{f['orders_completed']} orders completed ({f['orders_late']} late), "
            f"{f['orders_open_overdue']} open past their deadline, "
            f"p95 lateness {_fmt_s(f['p95_lateness_s'])}, "
            f"throughput {f['throughput_per_hour']:.1f} orders/h."
        )


def replay(
    scenario: str, seed: int, action_log: list, default_policy: str = "nearest_robot"
) -> dict:
    """Re-run an operator episode from its action log; returns the final KPIs.

    Entries are ``["robot", robot_id]``, ``["defer"]`` or ``["heuristic", name]``.
    Decisions after the log runs out are made by ``default_policy``, exactly as
    :meth:`WarehouseOperator.result` does. Raises ``ValueError`` if the log does
    not fit the episode (e.g. assigns a robot that is not a candidate).
    """
    env = _native.WaremaxEnv(reward_mode="sparse", **scenario_kwargs(scenario))
    *_, info = env.reset(int(seed))
    done = info["done"]
    for i, entry in enumerate(action_log):
        if done:
            raise ValueError(f"action {i} comes after the end of the shift")
        kind = entry[0]
        if kind == "robot":
            ids = [c["robot_id"] for c in env.context()["candidates"]]
            if entry[1] not in ids:
                raise ValueError(f"action {i}: robot {entry[1]} is not a candidate ({ids})")
            *_, done, info = env.step(ids.index(entry[1]))
        elif kind == "defer":
            *_, done, info = env.step_noop()
        elif kind == "heuristic":
            *_, done, info = env.step_heuristic(entry[1])
        else:
            raise ValueError(f"action {i}: unknown kind {kind!r}")
    while not done:
        *_, done, info = env.step_heuristic(default_policy)
    return {k: info.get(k) for k in _FINAL_KEYS}
