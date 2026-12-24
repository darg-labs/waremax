"""WareMax as an Inspect AI task (experimental).

The model plays the dispatch operator of a robotic warehouse for one simulated
shift per sample, through the same six tools as the OpenEnv server and the TRL
adapter (``get_state``, ``query_orders``, ``assign_task``, ``defer_task``,
``advance_time``, ``finish``). The score is the simulator's end-of-shift service
level, never a model's judgement, and the scorer re-runs the episode from
``(scenario, seed, action_log)`` with :func:`waremax_gym.replay` and refuses to
score if the two disagree.

    inspect eval integrations/inspect/waremax_inspect.py --model <provider/model> \
        -T scenario=StandardTight -T seeds=1000-1029

Each sample gets a fresh :class:`waremax_gym.WarehouseOperator` (samples run
concurrently). If the model stops calling tools, hits the tool-call budget or the
message limit, the rest of the shift is made by ``default_policy``, as
``WarehouseOperator.result()`` does, so every sample gets a score.
"""

from __future__ import annotations

from typing import Any

from inspect_ai import Task, task
from inspect_ai.agent import AgentPrompt, as_solver, react
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import Score, Target, mean, scorer, stderr
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import Tool, tool
from waremax_gym import WarehouseOperator, replay

RESULT_KEY = "waremax_result"
CALLS_KEY = "waremax_tool_calls"

INSTRUCTIONS = (
    "You are operating a simulated robotic warehouse through tools. Read the briefing, "
    "then use the tools to make dispatch decisions. Call finish when you are done; the "
    "episode also ends when you stop calling tools, and any remaining decisions are then "
    "made by the default dispatcher."
)


def parse_seeds(seeds: str | int | list) -> list[int]:
    """``"1000-1029"``, ``"17"``, ``"1,5,9"`` or a list of ints -> a list of seeds."""
    if isinstance(seeds, int):
        return [seeds]
    if isinstance(seeds, (list, tuple)):
        return [int(s) for s in seeds]
    out: list[int] = []
    for part in str(seeds).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = (int(x) for x in part.split("-", 1))
            if hi < lo:
                raise ValueError(f"empty seed range {part!r}")
            out.extend(range(lo, hi + 1))
        else:
            out.append(int(part))
    if not out:
        raise ValueError("no seeds given")
    return out


def _budget(store: Any, max_tool_calls: int) -> str | None:
    n = store.get(CALLS_KEY, 0)
    if n >= max_tool_calls:
        return f"Tool-call budget ({max_tool_calls}) exhausted; stop calling tools to end the shift."
    store.set(CALLS_KEY, n + 1)
    return None


def operator_tools(op: WarehouseOperator, max_tool_calls: int = 200) -> list[Tool]:
    """The six operator tools bound to one sample's operator. They return the
    operator's text unchanged, including its messages for bad arguments."""
    from inspect_ai.util import store

    @tool
    def get_state() -> Tool:
        async def execute() -> str:
            """Describe the pending dispatch decision: simulated time, the task and its
            deadline, the destination station's queue, and the candidate robots.

            Returns:
                The pending decision as text.
            """
            return _budget(store(), max_tool_calls) or op.get_state()

        return execute

    @tool
    def query_orders() -> Tool:
        async def execute(limit: int = 10) -> str:
            """List open orders, earliest deadline first.

            Args:
                limit: maximum number of orders to list (1-32).

            Returns:
                The open orders as text.
            """
            return _budget(store(), max_tool_calls) or op.query_orders(limit)

        return execute

    @tool
    def assign_task() -> Tool:
        async def execute(robot_id: int) -> str:
            """Assign the pending task to a candidate robot and advance to the next decision.

            Args:
                robot_id: id of a candidate robot listed by get_state.

            Returns:
                What happened and the next decision.
            """
            return _budget(store(), max_tool_calls) or op.assign_task(robot_id)

        return execute

    @tool
    def defer_task() -> Tool:
        async def execute() -> str:
            """Leave the pending task unassigned; it is offered again at the next dispatch round.

            Returns:
                What happened and the next decision.
            """
            return _budget(store(), max_tool_calls) or op.defer_task()

        return execute

    @tool
    def advance_time() -> Tool:
        async def execute(minutes: float, policy: str = "") -> str:
            """Let a built-in dispatcher make every decision for a stretch of simulated time.

            Args:
                minutes: simulated minutes to hand over (0.1-60).
                policy: nearest_robot, least_busy, round_robin, auction or workload_balanced; empty for the default.

            Returns:
                How many decisions the dispatcher made and the next decision.
            """
            return _budget(store(), max_tool_calls) or op.advance_time(minutes, policy)

        return execute

    @tool
    def finish() -> Tool:
        async def execute(policy: str = "") -> str:
            """Hand the rest of the shift to a built-in dispatcher and report the final KPIs.

            Args:
                policy: nearest_robot, least_busy, round_robin, auction or workload_balanced; empty for the default.

            Returns:
                The final KPIs.
            """
            return _budget(store(), max_tool_calls) or op.finish(policy)

        return execute

    return [get_state(), query_orders(), assign_task(), defer_task(), advance_time(), finish()]


@solver
def operator_agent(max_tool_calls: int = 200, default_policy: str = "nearest_robot") -> Solver:
    """Run one shift: a fresh operator, a ReAct loop over its tools (no submit tool),
    then ``result()`` stored for the scorer, even if a limit ended the loop."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        md = state.metadata
        op = WarehouseOperator(md["scenario"], seed=md["seed"], default_policy=default_policy)
        op.reset()
        agent = react(prompt=AgentPrompt(instructions=INSTRUCTIONS), tools=operator_tools(op, max_tool_calls), submit=False)
        try:
            return await as_solver(agent)(state, generate)
        finally:
            state.store.set(RESULT_KEY, op.result())

    return solve


@scorer(metrics=[mean(), stderr()])
def service_level(default_policy: str = "nearest_robot"):
    """End-of-shift service level in [0, 1], recomputed by replaying the action log
    from scratch. ``metadata`` carries the KPIs, ``service_level_vs_reference`` and
    the decision counts (by the agent, deferred, delegated per policy)."""

    async def score(state: TaskState, target: Target) -> Score:
        res = state.store.get(RESULT_KEY)
        if res is None:
            raise RuntimeError("no operator result stored for this sample")
        check = replay(res["scenario"], res["seed"], res["action_log"], default_policy=default_policy)
        if check["service_level"] != res["service_level"]:
            raise RuntimeError(
                f"replay disagrees with the live run: {check['service_level']} != {res['service_level']}"
            )
        meta = {k: v for k, v in res.items() if k != "action_log"}
        meta["actions"] = len(res["action_log"])
        return Score(
            value=float(check["service_level"]),
            answer=f"{res['decisions_by_agent']} agent / {res['decisions_deferred']} deferred / "
            f"{sum(res['decisions_delegated'].values())} delegated decisions",
            metadata=meta,
        )

    return score


@task
def waremax(
    scenario: str = "StandardTight",
    seeds: str = "1000-1029",
    max_tool_calls: int = 200,
    default_policy: str = "nearest_robot",
) -> Task:
    """One sample per seed: the operator briefing as input, the six operator tools,
    scored by the replay-checked service level. Seeds 1000-1029 are the held-out
    benchmark seeds used by the heuristic tables (docs/baselines.md)."""
    samples = []
    for seed in parse_seeds(seeds):
        briefing = WarehouseOperator(scenario, seed=seed, default_policy=default_policy).reset()
        samples.append(Sample(id=f"{scenario}-{seed}", input=briefing, metadata={"scenario": scenario, "seed": seed}))
    return Task(
        dataset=MemoryDataset(samples, name=f"waremax-{scenario}"),
        solver=operator_agent(max_tool_calls, default_policy),
        scorer=service_level(default_policy),
        # one assistant message and one tool message per call, plus the system and user messages
        message_limit=2 * max_tool_calls + 4,
        version=1,
    )
