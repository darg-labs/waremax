"""Research-v0 through the LLM harness: a scripted agent and a local fake endpoint.

No model is downloaded or called.
"""

from __future__ import annotations

import json

from test_harness import FakeEndpoint, _call, _response

import waremax_llm_baseline as h
import waremax_llm_research as hr
from waremax_gym import ResearchSession
from waremax_gym import research as R

SMALL = dict(budget=8, n_sealed=3)


def test_scripted_agent_submits_and_matches_the_session():
    for episode in (0, 5):  # a search and a comparison question
        row = hr.run_research_episode(hr.ScriptedResearchAgent(n=3), episode, **SMALL)
        assert row["stopped_by"] == "submit"
        assert row["valid"] == row["calls"] == row["turns"] == 3 * 2 + 2
        assert row["experiments_used"] == 6
        # The harness's reward is the session's: replaying the same calls agrees.
        s = ResearchSession(episode, **SMALL)
        q = s.question
        a, b = ("score(travel=1)", q.control) if q.kind == "search" else (q.a, q.b)
        for seed in (2000, 2001, 2002):
            s.run_experiment(a, "", seed)
            s.run_experiment(b, "", seed)
        stats = s.analyze(a, b)
        lo, hi = (float(x) for x in stats.split("95% interval [")[1].split("]")[0].split(","))
        s.submit("better" if lo > 0 else "inconclusive", lo, hi,
                 policy=a if q.kind == "search" else None)
        assert s.result()["reward"] == row["reward"]


def test_http_endpoint_validity_accounting_and_sealed_seeds():
    """Every kind of mistake once, an attempt at a sealed seed, then a submission."""
    sealed = R.SEALED_SEEDS.start
    script = iter([
        lambda m: _response(content="Let me think."),                                 # no call
        lambda m: _response(tool_calls=[_call("peek_sealed", {})]),                   # unknown
        lambda m: _response(tool_calls=[_call("run_experiment", "{policy: auction")]),  # bad JSON
        lambda m: _response(tool_calls=[_call("run_experiment", {"policy": "auction"})]),  # no seed
        lambda m: _response(tool_calls=[_call("run_experiment",                        # rejected
                                              {"policy": "auction", "seed": sealed})]),
        lambda m: _response(tool_calls=[_call("get_question", {})]),                   # valid
        lambda m: _response(tool_calls=[_call("run_experiment",                        # valid,
                                              {"policy": {"travel": 1}, "seed": 2000})]),  # dict
        lambda m: _response(tool_calls=[_call("run_experiment",                        # valid
                                              {"policy": "auction", "seed": "2000"})]),
        lambda m: _response(tool_calls=[_call("submit", {"direction": "better",        # rejected
                                                         "ci_low": -1, "policy": "auction"})]),
        lambda m: _response(tool_calls=[                                               # valid +
            _call("submit", {"direction": "inconclusive", "policy": "score(travel=1)"}, "a"),
            _call("get_results", {}, "b")]),                                           # extra
    ])

    def respond(body):
        assert body["temperature"] == 0 and body["model"] == "fake-model"
        assert {t["function"]["name"] for t in body["tools"]} == set(hr.RESEARCH_TOOLS)
        msgs = body["messages"]
        assert msgs[0]["content"] == hr.PROMPT_PATH.read_text()
        return next(script)(msgs)

    ep = FakeEndpoint(respond)
    try:
        client = h.ChatClient(ep.url, "fake-model", max_tokens=32)
        row = hr.run_research_episode(client, 0, **SMALL)
    finally:
        ep.close()
    assert row["stopped_by"] == "submit" and row["turns"] == 10
    assert (row["no_call"], row["bad_name"], row["bad_args"], row["rejected"],
            row["extra"]) == (1, 1, 2, 2, 1)
    assert row["valid"] == 4 and row["calls"] == 11
    assert row["experiments_used"] == 2 and row["direction"] == "inconclusive"
    sent = json.dumps([r["body"] for r in ep.requests])
    assert "is not a selection seed" in sent


def test_turn_cap_scores_as_no_submission():
    def respond(body):
        return _response(tool_calls=[_call("get_question", {})])

    ep = FakeEndpoint(respond)
    try:
        row = hr.run_research_episode(h.ChatClient(ep.url, "fake-model"), 1, max_turns=3,
                                      **SMALL)
    finally:
        ep.close()
    assert row["stopped_by"] == "turns" and row["direction"] == "none" and row["reward"] == 0.0
