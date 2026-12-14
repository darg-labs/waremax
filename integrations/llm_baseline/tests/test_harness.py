"""Tests for the LLM-baseline harness with scripted agents and a fake chat endpoint.

No model is downloaded or called: the "endpoint" is a local HTTP server that
replays scripted OpenAI-style responses.
"""

from __future__ import annotations

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import waremax_llm_baseline as h
from waremax_gym import replay

SCENARIO = "MixedFleetTight"
SHORT = dict(max_decisions=6, max_turns=20, fallback="auction")


def _call(name, args, call_id="c0"):
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": args if isinstance(args, str)
                         else json.dumps(args)}}


def _response(content=None, tool_calls=None):
    msg = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return {"choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10}}


class FakeEndpoint:
    """A local OpenAI-compatible endpoint. ``script(request_body) -> response``."""

    def __init__(self, script):
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append({"path": self.path, "body": body,
                                       "auth": self.headers.get("Authorization")})
                data = json.dumps(script(body)).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()


def _candidates(messages):
    state = h._last_state(messages)
    return [int(r[0]) for r in h._ROW.findall(state.split("Candidate robots", 1)[1])]


def test_scripted_agent_is_deterministic_and_replays():
    a = h.run_episode(h.ScriptedAgent("random", seed=3), SCENARIO, 1000, **SHORT)
    b = h.run_episode(h.ScriptedAgent("random", seed=3), SCENARIO, 1000, **SHORT)
    assert a["action_log"] == b["action_log"]
    assert a["service_level_pct"] == b["service_level_pct"]
    assert a["agent_decisions"] == SHORT["max_decisions"] == a["agent_assigned"]
    assert a["stopped_by"] == "decisions"
    assert a["valid"] == a["calls"] == a["turns"] == SHORT["max_decisions"]
    # The harness's score is the simulator's: replaying the log (then the fallback) agrees.
    kpis = replay(SCENARIO, 1000, a["action_log"], default_policy="auction")
    assert 100 * kpis["service_level"] == pytest.approx(a["service_level_pct"])
    # The agent's prefix alone is enough: the fallback fills in the rest.
    prefix = a["action_log"][: a["agent_decisions"]]
    assert replay(SCENARIO, 1000, prefix, default_policy="auction") == kpis


def test_choice_quality_of_scripted_agents():
    near = h.run_episode(h.ScriptedAgent("nearest"), SCENARIO, 1000, **SHORT)
    assert near["multi_choice_assignments"] > 0
    assert near["fastest_pct"] == 100 and near["eta_rank"] == 0
    rnd = h.run_episode(h.ScriptedAgent("random", seed=1), SCENARIO, 1000, **SHORT)
    assert 0 < rnd["eta_rank"] < 1


def test_nearest_agent_picks_the_smallest_travel_time():
    agent = h.ScriptedAgent("nearest")
    msgs = [{"role": "user", "content": "x\nCandidate robots (robot_id | distance m | min travel s"
             " | queued tasks | battery %):\n    4 |   10.0 |   20.0 |  0 | 100.0\n"
             "    7 |   30.0 |   15.0 |  0 | 100.0\n"}]
    call = agent(msgs, [])["choices"][0]["message"]["tool_calls"][0]
    assert json.loads(call["function"]["arguments"]) == {"robot_id": 7}


def test_http_endpoint_validity_accounting():
    """Drive an episode through the HTTP client with a scripted endpoint that makes
    every kind of mistake once, then plays valid moves."""
    script = iter([
        lambda m: _response(content="I think robot 3 is best."),               # no tool call
        lambda m: _response(tool_calls=[_call("teleport", {})]),              # unknown tool
        lambda m: _response(tool_calls=[_call("assign_task", "{robot_id: 1")]),  # bad JSON
        lambda m: _response(tool_calls=[_call("assign_task", {})]),           # missing arg
        lambda m: _response(tool_calls=[_call("assign_task", {"robot_id": -5})]),  # not a candidate
        lambda m: _response(tool_calls=[_call("finish", {"policy": "auction"})]),  # not offered
        lambda m: _response(tool_calls=[_call("get_state", {})]),             # valid, no decision
        lambda m: _response(tool_calls=[_call("query_orders", {"limit": 3})]),  # valid
        lambda m: _response(tool_calls=[                                       # valid + extra
            _call("assign_task", {"robot_id": _candidates(m)[0]}, "a"),
            _call("defer_task", {}, "b")]),
        lambda m: _response(tool_calls=[_call("defer_task", {})]),            # valid
        lambda m: _response(tool_calls=[_call("assign_task",                  # valid (str int)
                                              {"robot_id": str(_candidates(m)[-1])})]),
    ])

    def respond(body):
        assert body["temperature"] == 0 and body["model"] == "fake-model"
        names = {t["function"]["name"] for t in body["tools"]}
        assert names == set(h.DISPATCH_TOOLS)
        msgs = body["messages"]
        assert msgs[0]["role"] == "system" and msgs[0]["content"] == h.PROMPT_PATH.read_text()
        step = next(script, None)
        if step is None:
            return _response(tool_calls=[_call("assign_task", {"robot_id": _candidates(msgs)[0]})])
        return step(msgs)

    ep = FakeEndpoint(respond)
    try:
        client = h.ChatClient(ep.url, "fake-model", api_key="k")
        r = h.run_episode(client, SCENARIO, 1001, max_decisions=5, max_turns=40)
    finally:
        ep.close()
    assert ep.requests[0]["path"] == "/v1/chat/completions"
    assert ep.requests[0]["auth"] == "Bearer k"
    assert r["no_call"] == 1 and r["bad_name"] == 2 and r["bad_args"] == 2
    assert r["rejected"] == 1 and r["extra"] == 1
    # 2 query tools + assign + defer + assign, then 2 more assigns to reach 5 decisions.
    assert r["agent_decisions"] == 5 and r["agent_deferred"] == 1
    assert r["valid"] == 7
    assert r["calls"] == r["valid"] + 7
    assert r["turns"] == 13
    assert r["prompt_tokens"] == 100 * r["turns"]
    kpis = replay(SCENARIO, 1001, r["action_log"], default_policy="auction")
    assert 100 * kpis["service_level"] == pytest.approx(r["service_level_pct"])


def test_context_window_keeps_system_briefing_and_recent_exchanges():
    seen = []

    def respond(body):
        seen.append(body["messages"])
        return _response(tool_calls=[_call("assign_task",
                                           {"robot_id": _candidates(body["messages"])[0]})])

    ep = FakeEndpoint(respond)
    try:
        h.run_episode(h.ChatClient(ep.url, "fake-model"), SCENARIO, 1002, max_decisions=5,
                      history=2)
    finally:
        ep.close()
    assert "Candidate robots" in seen[0][1]["content"]           # first turn: briefing + state
    assert "Candidate robots" not in seen[1][1]["content"]       # later: briefing only
    assert all(len(m) <= 2 + 2 * 2 for m in seen)
    last = seen[-1]
    assert [m["role"] for m in last] == ["system", "user", "assistant", "tool", "assistant", "tool"]
    assert re.search(r"Pending decision", last[-1]["content"])  # tool result shows the next decision


def test_turn_cap_hands_over_to_the_fallback():
    ep = FakeEndpoint(lambda body: _response(content="thinking..."))
    try:
        r = h.run_episode(h.ChatClient(ep.url, "m"), SCENARIO, 1003, max_decisions=5,
                          max_turns=3)
    finally:
        ep.close()
    assert r["turns"] == 3 and r["valid"] == 0 and r["no_call"] == 3
    assert r["agent_decisions"] == 0 and r["stopped_by"] == "turns"
    # Nothing decided by the agent: the score is the fallback's own run.
    assert r["service_level_pct"] == pytest.approx(r["fallback_full_service_level_pct"])


def test_parse_seeds():
    assert h.parse_seeds("1000-1003,1010") == [1000, 1001, 1002, 1003, 1010]
