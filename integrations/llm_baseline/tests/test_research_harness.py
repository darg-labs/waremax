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


def test_withheld_evidence_hides_outcomes_but_not_the_episode():
    """The evidence-withheld control: same runs, budget and reward, no KPIs shown."""
    shown_log, hidden_log = [], []
    shown = hr.run_research_episode(hr.ScriptedResearchAgent(n=3), 5, transcript=shown_log,
                                    **SMALL)
    agent = hr.ScriptedResearchAgent(n=3)
    agent_calls = []

    def client(messages, tools):
        # Read nothing from the tool texts: replay the scripted agent's calls, then submit.
        if agent.plan is None or agent.plan:
            resp = agent(messages, tools)
            agent_calls.append(resp)
            return resp
        return h._tool_response("submit", {"direction": "inconclusive"})

    hidden = hr.run_research_episode(client, 5, evidence="withheld", transcript=hidden_log,
                                     **SMALL)
    assert hidden["experiments_used"] == shown["experiments_used"] == 6
    assert hidden["evidence"] == "withheld" and hidden["valid"] == hidden["calls"]
    runs = [c for c in hidden_log if c["tool"] == "run_experiment"]
    assert runs and all("withheld" in c["result"] and "%" not in c["result"] for c in runs)
    stats = next(c for c in hidden_log if c["tool"] == "analyze")["result"]
    assert "withheld" in stats and "interval" not in stats
    assert any("%" in c["result"] for c in shown_log if c["tool"] == "run_experiment")
    s = ResearchSession(5, **SMALL)
    s.run_experiment(s.question.a, "", 2000)
    text = hr._withhold(s, "get_results", {}, s.get_results(), True)
    assert "seeds 2000" in text and "%" not in text and "withheld" in text
    # Rejected calls keep their error text.
    assert hr._withhold(s, "run_experiment", {"policy": "auction", "seed": 7000},
                        "Seed 7000 is not a selection seed.", False).startswith("Seed 7000")


def test_summarize_pairs_llm_rows_with_the_scripted_baselines(tmp_path):
    out = tmp_path / "llm.csv"
    for evidence in hr.EVIDENCE_MODES:
        for e in (0, 5):
            row = hr.run_research_episode(hr.ScriptedResearchAgent(n=2), e, evidence=evidence,
                                          **SMALL)
            row.update(agent=f"scripted-{evidence}", model="")
            new = not out.exists()
            with open(out, "a", newline="") as fh:
                w = hr.csv.DictWriter(fh, fieldnames=hr.FIELDS)
                if new:
                    w.writeheader()
                w.writerow({k: hr._fmt(row[k]) for k in hr.FIELDS})
    text = hr.summarize(out, tmp_path / "missing.csv")
    assert "| scripted-shown |" in text and "| scripted-withheld |" in text
    assert "scripted-shown − agent" in text and "Episodes 0–5 (n = 2)" in text
    assert hr.wilson(0, 10)[0] == 0.0 and 0.0 < hr.wilson(5, 10)[0] < 0.5 < hr.wilson(5, 10)[1]


def test_json_action_client_and_turn_notice():
    """Structured JSON actions: no tools in the request, a schema-constrained reply,
    converted back into one tool call; plus the turn notice."""
    replies = iter([
        {"tool": "run_experiment", "arguments": {"policy": "auction", "seed": 2000}},
        "not json",
        {"tool": "submit", "arguments": {"direction": "inconclusive", "policy": "auction",
                                         "ci_low": -1, "ci_high": 1}},
    ])

    def respond(body):
        assert "tools" not in body and "tool_choice" not in body
        assert body["response_format"]["type"] == "json_schema"
        msgs = body["messages"]
        assert msgs[0]["content"].startswith(hr.PROMPT_PATH.read_text().rstrip())
        assert "Reply with exactly one JSON object" in msgs[0]["content"]
        assert all(m["role"] in ("system", "user", "assistant") and isinstance(m["content"], str)
                   for m in msgs)
        nxt = next(replies)
        return _response(content=nxt if isinstance(nxt, str) else json.dumps(nxt))

    ep = FakeEndpoint(respond)
    log = []
    try:
        row = hr.run_research_episode(hr.JsonActionClient(ep.url, "fake-model"), 0,
                                      max_turns=10, turn_notice=8, transcript=log, **SMALL)
    finally:
        ep.close()
    assert row["stopped_by"] == "submit" and row["turns"] == 3
    assert row["no_call"] == 1 and row["valid"] == 2 and row["experiments_used"] == 1
    last = ep.requests[-1]["body"]["messages"]
    assert any(m["content"].startswith("Result of run_experiment: auction on MixedFleetTight")
               for m in last)
    assert any("(Turn 1 of 10.)" in m["content"] for m in last)
    assert "Only 8 turn(s) left" in hr._notice(2, 10, 8) and hr._notice(1, 10, 0) == ""
    schema = hr._action_schema()
    assert [b["properties"]["tool"]["const"] for b in schema["anyOf"]] == list(hr.RESEARCH_TOOLS)
    sub = schema["anyOf"][hr.RESEARCH_TOOLS.index("submit")]["properties"]["arguments"]
    assert sub["required"] == ["direction", "ci_low", "ci_high", "policy"]
    assert hr.RESEARCH_TOOL_SCHEMAS["submit"]["parameters"]["required"] == ["direction"]
