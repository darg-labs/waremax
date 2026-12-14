# WareMax for LLM agents (experimental)

> **Status: experimental.** The tool interface, the prompts and the reward
> definition may change without an environment-version bump while this page
> carries the experimental label. No LLM has been evaluated or trained on it
> yet, so there are **no LLM baseline numbers**. The heuristic reference points
> are in [`baselines.md`](baselines.md).

WareMax can be driven as a **tool-using environment**. The agent plays the
dispatch operator of a robotic warehouse for one simulated shift. It reads the
pending decision as text, then either assigns a robot itself, defers the task,
or hands a stretch of simulated time to a built-in dispatcher. The reward is
computed from the deterministic simulator's end-of-shift KPIs. No LLM judge is
involved.

There are three ways in, all backed by the same object,
[`waremax_gym.WarehouseOperator`](../crates/waremax-gym/python/waremax_gym/operator.py):

| Interface | Where | Tested how |
|---|---|---|
| Plain Python | `waremax_gym.WarehouseOperator` | scripted episodes plus exact replay ([`tests/test_operator.py`](../crates/waremax-gym/python/tests/test_operator.py)) |
| **OpenEnv** server (HTTP/WebSocket plus MCP tools) | [`integrations/openenv/`](../integrations/openenv) | a real uvicorn server and OpenEnv's WebSocket client, driven by a scripted agent; reward checked against replay ([`test_openenv_server.py`](../integrations/openenv/tests/test_openenv_server.py)); `openenv validate --url` runtime checks pass |
| **TRL** `environment_factory` | [`integrations/trl/`](../integrations/trl) | contract test that mirrors TRL 1.20's probing of an environment class, and renders each tool schema with `transformers.utils.get_json_schema`; the GRPO script itself is **not** run in CI |

All of these run in CI (the `llm-integrations` job) without calling any model.

A verifiers (Prime Intellect) taskset is not included yet. See
[What is not done](#what-is-not-done).

## The task

At reset the agent gets a briefing and the first decision:

```
You are the dispatch operator of a robotic warehouse for one 15-minute shift
(scenario StandardTight, seed 17). [...] Every order is due 2 minutes after it
arrives. Your goal is to maximise the service level: [...]

Time 0s of 900s.
Pending decision: task 0 (order 0, due in +120s, qty 1) at node 1 -> station S0 (queue 0). 6 task(s) waiting in total.
Progress: 0 orders completed, 0 of them late; 0 decisions made.
Candidate robots (robot_id | distance m | min travel s | queued tasks | battery %):
    0 |    3.0 |    1.5 |  0 | 100.0
    1 |    0.0 |    0.0 |  0 | 100.0
    2 |    3.0 |    1.5 |  0 | 100.0
  [...7 more rows]
```

(Abridged output of `WarehouseOperator("StandardTight", seed=17).reset()`.)

### Tools

| Tool | Effect |
|---|---|
| `get_state()` | Text view of the pending decision: simulated time, task, order deadline, destination station queue, and candidate robots (id, distance, minimum travel time, queued tasks, battery). |
| `query_orders(limit=10)` | Open orders, earliest deadline first (up to 32). |
| `assign_task(robot_id)` | Assign the pending task to a listed candidate, then run the simulator to the next decision. A robot that is not a candidate is rejected with a message, and nothing changes. |
| `defer_task()` | Leave the task unassigned. It is offered again at the next dispatch round. |
| `advance_time(minutes, policy)` | A built-in dispatcher (`nearest_robot`, `least_busy`, `round_robin`, `auction`, `workload_balanced`) makes every decision for the next `minutes` of simulated time. |
| `finish(policy)` | A built-in dispatcher makes all remaining decisions; the shift ends. |

Tools return plain text. Bad arguments come back as messages rather than
exceptions, so a malformed call costs a turn, not the episode.

### Episode end and horizon

A shift has tens to hundreds of decisions, which is too many to make one by one
in a typical context window. `advance_time` and `finish` let the agent decide
where to spend its attention. The episode ends when the simulated shift ends:
after `finish`, or after a tool call that reaches the last decision.

- In the OpenEnv server it also ends when the per-episode tool-call budget
  (`max_tool_calls`, default 200) is exhausted.
- If an agent stops early, for example when the TRL rollout hits its generation
  limit, the remaining decisions are made by the default policy (`nearest_robot`)
  when the reward is requested. Every rollout therefore gets a well-defined score.

### Reward

**reward = service level** =
on-time completed orders ÷ (completed orders + orders still open past their deadline at the end of the shift),
in [0, 1].

It is computed by the simulator, not by a model. It deliberately differs from
the plain on-time rate over *completed* orders: under the plain rate, an agent
could defer every difficult order and only complete easy ones. Under the service
level, deferring everything scores 0, and a test checks this.

`result()` (and the OpenEnv terminal observation's `metadata["result"]`) also
reports:

- the full KPI set (on-time rate, completions, p95 lateness, throughput);
- the service level of a reference heuristic (`round_robin` by default) on the
  same scenario and seed, and the difference (`service_level_vs_reference`);
- how many decisions the agent made itself, deferred, and delegated.

### Verifiable by replay

Because the simulator is deterministic, an episode is fully described by
`(scenario, seed, action_log)`. `waremax_gym.replay(scenario, seed, action_log)`
re-runs it from scratch and returns the same KPIs bit-for-bit. A grader can
re-score any rollout without trusting the process that produced it. Each
integration's tests assert `reward == replay(...)["service_level"]`.

### Seeds and splits

Seeds select the order stream. The convention used across the repository:

- training uses seeds from 0 upwards;
- evaluation uses held-out seeds from 1000 (the heuristic tables in
  [`baselines.md`](baselines.md) use 1000–1029).

The scenarios are the registered Gymnasium scenarios (`StandardModerate`,
`StandardTight`, `PeakTight`, `Congested`, and the small `Quick` for smoke
tests). See [`environment.md`](environment.md).

## OpenEnv

```bash
pip install ./crates/waremax-gym ./integrations/openenv
python -m waremax_openenv.app           # serves on 127.0.0.1:8000; set HOST/PORT to change
```

```python
from openenv.core.env_server.mcp_types import CallToolAction
from waremax_openenv import WarehouseOpsClient

with WarehouseOpsClient(base_url="http://127.0.0.1:8000").sync() as env:
    env.reset(seed=1000, scenario="StandardTight")
    print(env.call_tool("get_state"))
    env.call_tool("advance_time", minutes=5, policy="round_robin")
    result = env.step(CallToolAction(tool_name="finish", arguments={}))
    print(result.done, result.reward)           # True, service level in [0, 1]
    print(env.state().result["action_log"][:5])
```

- **`WarehouseOpsEnvironment`** is an OpenEnv `MCPEnvironment`, so the tools are
  also reachable over the server's `/mcp` endpoint.
- **Rewards and `done`** are only reported through the step API (`/ws`, or
  `step()` in-process). The terminal observation carries `done=True` and
  `reward = service level`; non-terminal tool calls return `reward=0.0`.
- **`state()`** (via the typed `WarehouseOpsClient`) reports the scenario, seed,
  decision count, action log and, once done, the full result.
- **Configuration** is by environment variables: `WAREMAX_SCENARIO`,
  `WAREMAX_MAX_TOOL_CALLS`, `MAX_CONCURRENT_ENVS`.
- **No container.** [`openenv.yaml`](../integrations/openenv/openenv.yaml) passes
  `openenv validate` (manifest), and the running server passes
  `openenv validate --url` (runtime level), but no Dockerfile or Hugging Face
  Space is published.
- **No authentication.** Bind the server to localhost or a private network.

## TRL

[`integrations/trl/waremax_trl.py`](../integrations/trl/waremax_trl.py) defines
`WarehouseOperatorEnv` for `GRPOTrainer(environment_factory=WarehouseOperatorEnv)`:

- `reset(**row)` reads `seed` and `scenario` from the dataset row and returns the
  briefing;
- the six tools become the model's tools;
- `get_reward()` returns the service level.

[`grpo_example.py`](../integrations/trl/grpo_example.py) is a training script
that has **not** been run; it needs a GPU-backed TRL install and a tool-calling
model. TRL itself marks `environment_factory` as experimental.

## What is not done

- **No LLM results.** Nothing in this repository reports how any model performs
  on this interface.
- **verifiers / Prime Environments Hub.** verifiers' current API (`verifiers.v1`:
  `Taskset`, `Task`, stateful `Toolset` served over MCP) fits this design: the
  toolset would hold the simulator, the action log would live in rollout state,
  and a `@vf.reward` would score it with `replay()`. It is not implemented yet,
  because an end-to-end test needs the verifiers runtime plus a model endpoint
  (or a scripted stand-in for one), which we have not built.
- **Trajectory datasets.** There are no published trajectories yet.
- **Security.** The servers are research tools: no authentication, no sandboxing
  of the agent (none is needed; the agent only calls the tools above).
