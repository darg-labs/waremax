# WareMax for LLM agents (experimental)

> **Status: experimental.** The tool interface, the prompts and the reward
> definition may change without an environment-version bump while this page
> carries the experimental label. The only LLM result so far is a small
> local model on a 10-seed, 10-decision budget, reported as a floor in
> [A first LLM baseline](#a-first-llm-baseline-a-small-local-model-a-floor).
> No model has been trained on it. The heuristic reference points are in
> [`baselines.md`](baselines.md).

WareMax can be driven as a **tool-using environment**. The agent plays the
dispatch operator of a robotic warehouse for one simulated shift. It reads the
pending decision as text, then either assigns a robot itself, defers the task,
or hands a stretch of simulated time to a built-in dispatcher. The reward is
computed from the deterministic simulator's end-of-shift KPIs. No LLM judge is
involved.

There are four ways in, all backed by the same object,
[`waremax_gym.WarehouseOperator`](../crates/waremax-gym/python/waremax_gym/operator.py):

| Interface | Where | Tested how |
|---|---|---|
| Plain Python | `waremax_gym.WarehouseOperator` | scripted episodes plus exact replay ([`tests/test_operator.py`](../crates/waremax-gym/python/tests/test_operator.py)) |
| **OpenEnv** server (HTTP/WebSocket plus MCP tools) | [`integrations/openenv/`](../integrations/openenv) | a real uvicorn server and OpenEnv's WebSocket client, driven by a scripted agent; reward checked against replay ([`test_openenv_server.py`](../integrations/openenv/tests/test_openenv_server.py)); `openenv validate --url` runtime checks pass |
| **Inspect AI** task | [`integrations/inspect/`](../integrations/inspect) | `inspect_ai.eval` with Inspect's offline `mockllm/model` and scripted tool calls; the score is checked against `replay()` inside the scorer ([`test_inspect_task.py`](../integrations/inspect/tests/test_inspect_task.py)) |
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

## Inspect AI

[`integrations/inspect/waremax_inspect.py`](../integrations/inspect/waremax_inspect.py)
is an [Inspect AI](https://inspect.aisi.org.uk/) task, so any model Inspect
supports can be evaluated with `inspect eval` and its logs viewed with
`inspect view`:

```bash
pip install ./crates/waremax-gym ./integrations/inspect   # Python 3.11+
inspect eval integrations/inspect/waremax_inspect.py --model <provider/model> -T seeds=1000-1029
```

- One sample per seed, with the briefing as input; a fresh `WarehouseOperator`
  per sample; Inspect's `react` loop over the six tools, with no submit tool. The
  episode ends when the model stops calling tools or the tool-call budget
  (`max_tool_calls`, default 200) runs out. Remaining decisions are made by the
  default policy.
- The scorer `service_level` recomputes the reward with `replay()` from the
  action log and refuses to score if it disagrees with the live run. The KPIs,
  `service_level_vs_reference` and the decision counts are in the score metadata.
- `inspect_ai` is a dependency of `integrations/inspect/` only, not of
  `waremax-gym`. Details: [`integrations/inspect/README.md`](../integrations/inspect/README.md).

## A first LLM baseline: a small local model (a floor)

[`integrations/llm_baseline/`](../integrations/llm_baseline) drives
`WarehouseOperator` episodes with any OpenAI-compatible chat-completions
endpoint, using native tool calling, temperature 0 and the committed system
prompt [`prompt.md`](../integrations/llm_baseline/prompt.md). Base URL and model
come from `--base-url` / `--model` or `WAREMAX_LLM_BASE_URL` /
`WAREMAX_LLM_MODEL`. It needs only the Python standard library. CI tests it
against scripted agents and a local fake HTTP endpoint; no model is downloaded
or called there.

### Protocol

Shifts are long (about 600–1,400 decisions on these scenarios) and a small
model on a shared CPU takes about two minutes per turn, so the budget is fixed
and small:

- **Scenarios and seeds.** The registered MixedFleetUrgent-v1 and
  MixedFleetTight-v1 scenarios (full 12-minute shift), seeds 1000–1009.
- **What the model controls.** The first 10 decisions of the shift, within at
  most 25 model turns, using `get_state`, `query_orders`, `assign_task` and
  `defer_task`. `advance_time` and `finish` are not offered, so the model
  cannot hand its decisions to a built-in dispatcher. After the cap,
  `auction` (the best heuristic on both scenarios) makes every remaining
  decision, and the score is the end-of-shift service level.
- **Context.** System prompt, the briefing and the latest exchange only
  (`--history 1`). Every tool result ends with the pending decision (the
  `get_state` text). At most 64 generated tokens per turn.
- **Baselines under the same protocol and seeds.** A scripted agent that picks
  a uniformly random candidate for the same 10 decisions (`random prefix`), a
  scripted agent that picks the smallest minimum travel time (`nearest
  prefix`), `auction` for the whole shift, and masked-random for the whole
  shift (from `baselines_v1.csv`).
- **Validity.** A tool call is valid if it names an offered tool, its
  arguments parse as JSON with the required arguments of the right type, and
  the operator accepts it (for example, the robot is a candidate). A turn
  without a tool call counts as one invalid call.
- **Choice quality.** For assignments with more than one candidate, how often
  the chosen robot had the smallest minimum travel time. Early in a shift
  this is also `auction`'s choice: the `nearest prefix` agent reproduces
  `auction` exactly on every seed.

Model and runtime: **Qwen2.5-3B-Instruct**, the `Q4_K_M` GGUF
(`qwen2.5-3b-instruct-q4_k_m.gguf`, 2,104,932,768 bytes) from
`Qwen/Qwen2.5-3B-Instruct-GGUF` at revision
`7dabda4d13d513e3e842b20f0d435c732f172cbe`, sha256
`626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d`, served by
llama.cpp `llama-server` build b13171 (CPU build, `--jinja`, 8 threads,
16k context, one slot), on a shared 24-core machine (Intel i9-12950HX, load
average 50–90 from other jobs). No GPU. Prompt processing ran at about
8–11 tokens/s and generation at about 1.5–2 tokens/s (read from the
`llama-server` log, which is not committed), so a turn took about
two minutes and an episode 17–34 minutes.

The run recorded the sha256 only in shortened form (`626b4a66…5c62d`). The
full value above is the file's LFS sha256 in the Hugging Face API
(`https://huggingface.co/api/models/Qwen/Qwen2.5-3B-Instruct-GGUF?blobs=true`),
which matches both recorded ends; the revision is the repository's commit
there, unchanged since 2024-09-20, so it is the one the run downloaded in
December 2026. The weights are not redistributed here.

```bash
llama-server -m qwen2.5-3b-instruct-q4_k_m.gguf --port 8095 -t 8 -c 16384 -np 1 --jinja
python integrations/llm_baseline/waremax_llm_baseline.py run --agent llm \
    --base-url http://127.0.0.1:8095/v1 --model qwen2.5-3b-instruct-q4_k_m \
    --label "Qwen2.5-3B-Instruct (Q4_K_M)" --scenarios MixedFleetUrgent MixedFleetTight --seeds 1000-1009
python integrations/llm_baseline/waremax_llm_baseline.py run --agent random  # same scenarios and seeds
python integrations/llm_baseline/waremax_llm_baseline.py run --agent nearest
python integrations/llm_baseline/waremax_llm_baseline.py summarize
```

Raw rows: [`llm_v1.csv`](../crates/waremax-gym/python/results/llm_v1.csv); the
agent's decisions per episode, replayable with
`replay(scenario, seed, log, default_policy="auction")`:
[`llm_v1.jsonl`](../crates/waremax-gym/python/results/llm_v1.jsonl); summary:
[`llm_v1.md`](../crates/waremax-gym/python/results/llm_v1.md).

### Results

Same 10 seeds (1000–1009) for every row. Service level %, mean ± 95% CI
(Student t, n = 10). Δ are paired by seed, in points. "Fastest" is the share
of the agent's assignments with more than one candidate that went to the
robot with the smallest minimum travel time.

**MixedFleetUrgent-v1**

| agent | service level % | Δ vs random prefix | Δ vs `auction` throughout | valid tool calls | fastest |
|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct (Q4_K_M), 10 decisions, then `auction` | 92.2 ± 3.3 | +0.2 ± 2.0 | +0.7 ± 3.8 | 99.2% (123/124) | 22% (22/100) |
| random prefix (scripted), then `auction` | 92.0 ± 2.4 | – | +0.5 ± 3.7 | 100% | 6% (6/100) |
| nearest prefix (scripted), then `auction` | 91.5 ± 3.8 | −0.5 ± 3.7 | +0.0 ± 0.0 | 100% | 100% |
| `auction` throughout (best heuristic) | 91.5 ± 3.8 | −0.5 ± 3.7 | – | – | – |
| masked-random throughout | 81.5 ± 4.1 | −10.5 ± 2.9 | −10.0 ± 3.1 | – | – |

**MixedFleetTight-v1**

| agent | service level % | Δ vs random prefix | Δ vs `auction` throughout | valid tool calls | fastest |
|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct (Q4_K_M), 10 decisions, then `auction` | 72.0 ± 13.0 | −5.7 ± 11.9 | −3.2 ± 12.3 | 99.1% (115/116) | 19% (19/100) |
| random prefix (scripted), then `auction` | 77.7 ± 7.4 | – | +2.6 ± 7.1 | 100% | 6% (6/100) |
| nearest prefix (scripted), then `auction` | 75.1 ± 7.2 | −2.6 ± 7.1 | +0.0 ± 0.0 | 100% | 100% |
| `auction` throughout (best heuristic) | 75.1 ± 7.2 | −2.6 ± 7.1 | – | – | – |
| masked-random throughout | 41.1 ± 5.4 | −36.6 ± 6.0 | −34.0 ± 8.5 | – | – |

What this shows, and what it does not:

- **Tool use works; dispatching does not, yet.** Over 20 episodes the model
  made 240 tool calls and 238 were valid (99.2%): one turn without a tool
  call and one call the operator rejected. Every episode reached the
  10-decision cap (never the 25-turn cap); the model never deferred. Its choices, though, were weak: the fastest robot in 41 of 200
  multi-candidate assignments (20.5%), against 6% for the random prefix and
  100% for the nearest prefix (which is also what `auction` picks here). On
  average 22% of the other candidates were faster than the robot it chose
  (random 43%, nearest 0%). It often gave several tasks in a row to the same
  robot (for example robot 26 four times on Tight seed 1000).
- **The end-of-shift score cannot separate these agents.** Ten decisions out
  of about 1,000 per shift move the outcome mostly through chaotic
  divergence, not through their quality: the random prefix scores
  +0.5 ± 3.7 (Urgent) and +2.6 ± 7.1 (Tight) points against `auction`
  throughout, and the nearest prefix reproduces `auction` exactly. In a
  separate check with the scripted agents on Tight, giving the random prefix
  30 decisions gave +4.7 ± 6.9 and 100 decisions −5.0 ± 8.7 against `auction`
  throughout ([`llm_v1_prefix_check.csv`](../crates/waremax-gym/python/results/llm_v1_prefix_check.csv),
  [receipt](../crates/waremax-gym/python/results/reproduction_2026-12-17.md)). None of the LLM's Δ are distinguishable from zero.
- **Is it worse than random?** On the end-of-shift score the model is not
  distinguishable from the random prefix on either scenario (Urgent
  +0.2 ± 2.0, Tight −5.7 ± 11.9). The Tight mean is pulled down by one seed:
  on seed 1000 its 10 decisions were followed by a shift with 5,544 decisions
  (about 1,100–1,400 with the scripted prefixes) and a service level of 24.8%
  (random prefix 76.0%, `auction` throughout 71.0%). Without that seed the
  Tight Δ vs random prefix is −0.7 ± 3.6 (n = 9). On choice quality it is
  better than random and far worse than the one-line nearest-robot rule.
- **Read it as a floor.** A 3B model at 4-bit quantization, one exchange of
  context, 64 output tokens and no reasoning, on 10 seeds and the first 10
  decisions, is a deliberately cheap configuration. It says the tool
  interface is usable by a small open-weights model; it says nothing about
  what larger models, longer horizons or trained agents can do.

Token use: 508,575 prompt and 5,155 completion tokens over the 20 episodes
(about 2,100 prompt tokens per turn). Mean wall-clock time was 23.5 minutes
per episode.

## What is not done

- **No results beyond the floor.** The only model evaluated is
  Qwen2.5-3B-Instruct (Q4_K_M) on the small budget above. No larger model, no
  hosted API and no trained agent has been run, and the 10-decision protocol
  cannot resolve differences in end-of-shift score at this sample size.
- **Known rough edges found by the baseline.** The briefing for
  MixedFleetUrgent-v1 says every order is due 4 minutes after arrival,
  although 30% are due after 1 minute (the per-decision text shows the true
  due times). The OpenEnv server's `reset` accepts only the v0 scenario names,
  so the harness drives `WarehouseOperator` in-process rather than through
  OpenEnv.
- **verifiers / Prime Environments Hub.** verifiers' current API (`verifiers.v1`:
  `Taskset`, `Task`, stateful `Toolset` served over MCP) fits this design: the
  toolset would hold the simulator, the action log would live in rollout state,
  and a `@vf.reward` would score it with `replay()`. It is not implemented yet,
  because an end-to-end test needs the verifiers runtime plus a model endpoint
  (or a scripted stand-in for one), which we have not built.
- **Trajectory datasets.** There are no published trajectories yet.
- **Security.** The servers are research tools: no authentication, no sandboxing
  of the agent (none is needed; the agent only calls the tools above).
