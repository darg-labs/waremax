"""End-to-end tests of the OpenEnv server with a scripted agent (no LLM calls).

The server runs in-process under uvicorn on a free localhost port; the agent
talks to it through OpenEnv's WebSocket client (``MCPToolClient``, via the typed
``WarehouseOpsClient``), and
the reward it receives is checked against an independent replay of the action
log with the simulator.
"""

from __future__ import annotations

import re
import socket
import threading
import time

import pytest
import uvicorn
from openenv.core.env_server.mcp_types import CallToolAction, ListToolsAction

from waremax_gym import replay
from waremax_openenv import WarehouseOpsClient, WarehouseOpsEnvironment
from waremax_openenv.app import build_app

TOOLS = {"get_state", "query_orders", "assign_task", "defer_task", "advance_time", "finish"}


def nearest(state_text: str) -> int:
    rows = re.findall(r"^\s+(\d+) \|\s+([\d.]+) \|", state_text, flags=re.M)
    return int(min(rows, key=lambda r: (float(r[1]), int(r[0])))[0])


@pytest.fixture(scope="module")
def server_url():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    config = uvicorn.Config(build_app(max_tool_calls=60), host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 30
    while not server.started:
        assert time.time() < deadline, "server did not start"
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=10)


def text(step_result) -> str:
    obs = step_result.observation
    result = obs.result
    if hasattr(result, "data"):
        return str(result.data)
    if isinstance(result, dict):
        return str(result.get("data", result))
    return str(result)


def test_scripted_episode_over_websocket(server_url):
    with WarehouseOpsClient(base_url=server_url).sync() as env:
        reset = env.reset(seed=17, scenario="StandardTight")
        assert "dispatch operator" in reset.observation.metadata["briefing"]

        assert {t.name for t in env.list_tools()} == TOOLS

        # A scripted operator: dispatch the nearest robot for 15 decisions, defer one,
        # hand two minutes to round_robin, then finish with the default policy.
        for _ in range(15):
            state = env.call_tool("get_state")
            env.call_tool("assign_task", robot_id=nearest(state))
        env.call_tool("defer_task")
        env.call_tool("advance_time", minutes=2.0, policy="round_robin")
        last = env.step(CallToolAction(tool_name="finish", arguments={}))

        assert last.done is True
        assert 0.0 <= last.reward <= 1.0
        assert "The shift has ended" in text(last)

        st = env.state()
        assert st.done is True and st.scenario == "StandardTight" and st.seed == 17
        result = st.result
        assert result["reward"] == pytest.approx(last.reward)

        # Independent re-scoring of the action log reproduces the reward exactly.
        replayed = replay("StandardTight", 17, result["action_log"])
        assert replayed["service_level"] == result["reward"]

        # After the end, further steps return the terminal observation again.
        again = env.step(CallToolAction(tool_name="get_state", arguments={}))
        assert again.done is True and again.reward == pytest.approx(last.reward)


def test_tool_budget_ends_the_episode(server_url):
    with WarehouseOpsClient(base_url=server_url).sync() as env:
        env.reset(seed=3, scenario="Quick")
        result = None
        for _ in range(60):
            result = env.step(CallToolAction(tool_name="get_state", arguments={}))
            if result.done:
                break
        assert result.done is True
        assert 0.0 <= result.reward <= 1.0


def test_in_process_step_api():
    """The same environment driven directly through OpenEnv's step() interface."""
    env = WarehouseOpsEnvironment(scenario="Quick")
    obs = env.reset(seed=5)
    assert obs.done is False
    tools = env.step(ListToolsAction())
    assert {t.name for t in tools.tools} == TOOLS
    out = env.step(CallToolAction(tool_name="assign_task", arguments={"robot_id": -1}))
    assert out.done is False and "not a candidate" in str(out.result)
    out = env.step(CallToolAction(tool_name="finish", arguments={"policy": "least_busy"}))
    assert out.done is True
    assert out.reward == pytest.approx(
        replay("Quick", 5, env.state.action_log)["service_level"]
    )
    with pytest.raises(ValueError):
        env.reset(scenario="NoSuchScenario")
