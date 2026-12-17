"""LLM-agent harness for ``Waremax/Research-v0`` (experimental).

Drives :class:`waremax_gym.ResearchSession` episodes with any OpenAI-compatible
chat-completions endpoint, with the conventions of ``waremax_llm_baseline.py``:
native tool calling, temperature 0, a committed system prompt
(``prompt_research.md``), standard library only, one tool call per turn, and
the same validity accounting (a turn without a tool call, an unknown tool,
unparseable or mistyped arguments, or a call the session rejects is invalid).

The agent sees the system prompt, the question and the last ``--history``
exchanges; ``get_results`` recovers older runs. The episode ends when the agent
submits, or after ``--max-turns`` turns, when it is scored as a submission of
the reference with no claim (reward 0).

    python integrations/llm_baseline/waremax_llm_research.py run --agent llm \\
        --base-url http://127.0.0.1:8095/v1 --model <model> --episodes 0-9
    python integrations/llm_baseline/waremax_llm_research.py run --agent scripted --episodes 0-9

Options: ``--action-format json`` (schema-constrained JSON actions instead
of native tool calls, :class:`JsonActionClient`), ``--evidence withheld``
(the control that hides experiment outcomes), ``--turn-notice N`` and a
JSONL transcript per episode. ``summarize`` pairs the rows with the scripted
baselines of ``research_v0.csv``. The first model run (Qwen2.5-3B-Instruct) is
in ``results/llm_research_v0.*`` and ``docs/research-env.md``; CI drives the
harness with a scripted agent and a local fake endpoint.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import time
from pathlib import Path

from waremax_gym import ResearchSession
from waremax_gym import research as R

import waremax_llm_baseline as h

HERE = Path(__file__).resolve().parent
PROMPT_PATH = HERE / "prompt_research.md"

RESEARCH_TOOL_SCHEMAS = {
    "get_question": {
        "description": "The research question, the rules and the remaining experiment budget.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    "list_policies": {
        "description": "The named policies and the weighted scoring-rule family you can run "
                       "and submit.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    "run_experiment": {
        "description": "Simulate one shift of a policy on a selection seed (2000-2999) and "
                       "return its KPIs. Uses one unit of budget unless repeated.",
        "parameters": {
            "type": "object",
            "properties": {
                "policy": {"type": "string",
                           "description": "a named policy, a JSON object of weights, or a "
                                          "label such as score(travel=1, workload=1)"},
                "scenario": {"type": "string", "enum": list(R.RESEARCH_SCENARIOS),
                             "description": "default: the question's scenario"},
                "seed": {"type": "integer", "description": "a selection seed, 2000-2999"},
            },
            "required": ["policy", "seed"],
        },
    },
    "get_results": {
        "description": "Your runs so far: service level per policy and seed.",
        "parameters": {
            "type": "object",
            "properties": {"scenario": {"type": "string", "enum": list(R.RESEARCH_SCENARIOS)}},
            "required": [],
        },
    },
    "analyze": {
        "description": "Mean paired difference A - B and its 95% interval over the selection "
                       "seeds on which you ran both, in service-level points.",
        "parameters": {
            "type": "object",
            "properties": {
                "policy_a": {"type": "string"},
                "policy_b": {"type": "string"},
                "scenario": {"type": "string", "enum": list(R.RESEARCH_SCENARIOS)},
            },
            "required": ["policy_a", "policy_b"],
        },
    },
    "submit": {
        "description": "Submit your claim (and, for a search question, your policy). Ends the "
                       "episode; the claim is checked on sealed seeds.",
        "parameters": {
            "type": "object",
            "properties": {
                "direction": {"type": "string", "enum": list(R.DIRECTIONS)},
                "ci_low": {"type": "number",
                           "description": "lower end of your 95% interval (points)"},
                "ci_high": {"type": "number",
                            "description": "upper end of your 95% interval (points)"},
                "effect": {"type": "number", "description": "your point estimate (points)"},
                "policy": {"type": "string", "description": "search questions: your policy"},
            },
            "required": ["direction"],
        },
    },
}
RESEARCH_TOOLS = tuple(RESEARCH_TOOL_SCHEMAS)


#: Arguments the ``json`` action format requires on top of the tool schemas: a
#: submission always states an interval and a policy (the policy is ignored for
#: comparison questions, as in :meth:`ResearchSession.submit`).
JSON_REQUIRED = {"submit": ["direction", "ci_low", "ci_high", "policy"]}


def _params(name: str) -> dict:
    params = dict(RESEARCH_TOOL_SCHEMAS[name]["parameters"])
    params["required"] = JSON_REQUIRED.get(name, params["required"])
    return params


def _action_schema() -> dict:
    """JSON schema of one action: ``{"tool": <name>, "arguments": {...}}``, one
    branch per tool with that tool's argument schema."""
    branches = []
    for name in RESEARCH_TOOLS:
        params = _params(name)
        props = {k: {kk: vv for kk, vv in v.items() if kk != "description"}
                 for k, v in params["properties"].items()}
        branches.append({
            "type": "object",
            "properties": {
                "tool": {"const": name},
                "arguments": {"type": "object", "properties": props,
                              "required": list(params["required"]),
                              "additionalProperties": False},
            },
            "required": ["tool", "arguments"],
            "additionalProperties": False,
        })
    return {"anyOf": branches}


def json_action_instructions() -> str:
    """The text appended to the system prompt in the ``json`` action format."""
    lines = ["", "Tools. Reply with exactly one JSON object "
             '{"tool": <tool name>, "arguments": {...}} and nothing else:']
    for name in RESEARCH_TOOLS:
        spec = RESEARCH_TOOL_SCHEMAS[name]
        params = _params(name)
        args = ", ".join(f"{k}{'' if k in params['required'] else '?'}: {v['type']}"
                         + (f" ({v['description']})" if v.get("description") else "")
                         for k, v in params["properties"].items())
        lines.append(f"- {name}({args}): {spec['description']}")
    lines.append("Tool results come back as messages that start with 'Result of <tool>:'.")
    return "\n".join(lines)


class JsonActionClient(h.ChatClient):
    """Structured JSON actions instead of native tool calling (``--action-format json``).

    The endpoint gets no ``tools``; the system prompt is extended with
    :func:`json_action_instructions`, and the reply is constrained with
    ``response_format`` to :func:`_action_schema` (llama.cpp turns the schema
    into a grammar; :data:`JSON_REQUIRED` makes a submission state its interval
    and policy). Past actions are shown as the assistant's JSON and tool
    results as user messages. The reply is converted back into one tool call,
    so :func:`run_research_episode` and its validity accounting are unchanged;
    a reply that is not a JSON object with a known tool still counts as a turn
    without a tool call.
    """

    def __call__(self, messages: list[dict], tools: list[dict]) -> dict:
        names = {t["function"]["name"] for t in tools}
        out = []
        for m in messages:
            if m["role"] == "system":
                out.append({"role": "system",
                            "content": m["content"].rstrip() + "\n" + json_action_instructions()})
            elif m["role"] == "assistant" and m.get("tool_calls"):
                fn = m["tool_calls"][0]["function"]
                try:
                    args = json.loads(fn["arguments"])
                except (TypeError, ValueError):
                    args = fn["arguments"]
                out.append({"role": "assistant",
                            "content": json.dumps({"tool": fn["name"], "arguments": args})})
            elif m["role"] == "tool":
                name = next((c["function"]["name"] for x in messages
                             for c in (x.get("tool_calls") or []) if c["id"] == m["tool_call_id"]),
                            "tool")
                out.append({"role": "user", "content": f"Result of {name}: {m['content']}"})
            else:
                out.append({"role": m["role"], "content": m.get("content") or ""})
        body = {
            "model": self.model, "messages": out, "temperature": 0,
            "max_tokens": self.max_tokens, "seed": self.seed,
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "action", "schema": _action_schema()}},
        }
        resp = self.post(body)
        msg = resp["choices"][0]["message"]
        content = msg.get("content") or ""
        try:
            action = json.loads(content)
        except (TypeError, ValueError):
            action = None
        if (isinstance(action, dict) and action.get("tool") in names
                and isinstance(action.get("arguments", {}), dict)):
            call = {"id": "call_0", "type": "function",
                    "function": {"name": action["tool"],
                                 "arguments": json.dumps(action.get("arguments", {}))}}
            resp["choices"][0]["message"] = {"role": "assistant", "content": None,
                                             "tool_calls": [call]}
        return resp


def tool_specs() -> list[dict]:
    return [{"type": "function", "function": {"name": n, **RESEARCH_TOOL_SCHEMAS[n]}}
            for n in RESEARCH_TOOLS]


#: Evidence conditions. ``shown``: the tools as they are. ``withheld`` (a
#: control): the same tools, budget and validity rules, but every outcome the
#: experiments produce is hidden from the agent: ``run_experiment`` confirms
#: the run without its KPIs, ``get_results`` lists runs without values and
#: ``analyze`` returns no statistics. Error messages and the question are
#: unchanged. An agent whose claims do not depend on its evidence scores the
#: same in both conditions.
EVIDENCE_MODES = ("shown", "withheld")


def _withhold(session: ResearchSession, name: str, args: dict, text: str, ok: bool) -> str:
    """The tool text of the ``withheld`` condition (see :data:`EVIDENCE_MODES`)."""
    if not ok or name not in ("run_experiment", "get_results", "analyze"):
        return text
    if name == "run_experiment":
        pol = R.parse_policy(args["policy"]).label
        scenario = (args.get("scenario") or session.question.scenario).strip()
        if scenario.startswith("Waremax/"):
            scenario = scenario[len("Waremax/"):].rsplit("-v", 1)[0]
        return (f"{pol} on {scenario}, seed {int(args['seed'])}: run recorded; its KPIs are "
                f"withheld in this condition. Budget left: {session.budget_left}.")
    if name == "get_results":
        scenario = args.get("scenario") or session.question.scenario
        by: dict[str, list[int]] = {}
        for r in session.log:
            if r["scenario"] == scenario:
                by.setdefault(r["policy"], []).append(r["seed"])
        if not by:
            return text
        return "\n".join([f"Runs on {scenario} by policy and seed (values withheld in this "
                          f"condition; budget left {session.budget_left}):"]
                         + [f"  {p} (n={len(v)}): seeds {', '.join(map(str, sorted(v)))}"
                            for p, v in by.items()])
    return text.split(":", 1)[0] + ": statistics withheld in this condition."


def _call(session: ResearchSession, name: str, args: dict,
          evidence: str = "shown") -> tuple[str, bool]:
    """Run a tool; returns (text, accepted). A call is rejected when the session
    answers with an error message and changes nothing."""
    before = (len(session.log), session.done)
    text = getattr(session, name)(**args)
    if name == "run_experiment":
        ok = len(session.log) > before[0] or text.startswith("(recorded run")
    elif name == "submit":
        ok = session.done
    elif name == "analyze":
        ok = not text.startswith(("Invalid", "Need both"))
    else:
        ok = True
    if evidence == "withheld":
        text = _withhold(session, name, args, text, ok)
    return text, ok


class ScriptedResearchAgent:
    """A scripted stand-in for a chat endpoint: runs the question's two policies
    (search: score(travel=1) and the control) on ``n`` seeds, calls analyze, then
    submits 'better' with the interval if its lower end is above 0, else
    'inconclusive' (also when no statistics are shown). It reads only the tool texts."""

    def __init__(self, n: int = 4):
        self.n = n
        self.plan: list[tuple[str, dict]] | None = None
        self.search = False

    def _make_plan(self, question: str) -> None:
        self.search = "Find a dispatch policy" in question
        if self.search:
            a = "score(travel=1)"
            b = question.split("that beats ")[1].split(" on the")[0]
        else:
            a = question.split("policy A = ")[1].split(" better than")[0]
            b = question.split("policy B = ")[1].split(" on the")[0]
        self.a = a
        self.plan = []
        for seed in range(2000, 2000 + self.n):
            self.plan += [("run_experiment", {"policy": a, "seed": seed}),
                          ("run_experiment", {"policy": b, "seed": seed})]
        self.plan.append(("analyze", {"policy_a": a, "policy_b": b}))

    def __call__(self, messages: list[dict], tools: list[dict]) -> dict:
        if self.plan is None:
            self._make_plan(next(m["content"] for m in messages if m["role"] == "user"))
        if self.plan:
            name, args = self.plan.pop(0)
            return h._tool_response(name, args)
        text = messages[-1]["content"]
        if "95% interval [" not in text:  # no statistics shown (evidence withheld)
            args = {"direction": "inconclusive"}
            if self.search:
                args["policy"] = self.a
            return h._tool_response("submit", args)
        interval = text.split("95% interval [")[1].split("]")[0]
        lo, hi = (float(x) for x in interval.split(","))
        args = {"direction": "better" if lo > 0 else "inconclusive", "ci_low": lo, "ci_high": hi}
        if self.search:
            args["policy"] = self.a
        return h._tool_response("submit", args)


def _notice(turn: int, max_turns: int, window: int) -> str:
    if window <= 0:
        return ""
    left = max_turns - turn
    text = f"\n(Turn {turn} of {max_turns}.)"
    if left <= window:
        text += (f" Only {left} turn(s) left: submit now, or the episode ends with no claim "
                 "and scores 0.")
    return text


def run_research_episode(client, episode_seed: int, *, budget: int = R.DEFAULT_BUDGET,
                         n_sealed: int = R.N_SEALED, max_turns: int = 80, history: int = 6,
                         prompt: str | None = None, evidence: str = "shown",
                         transcript: list | None = None, turn_notice: int = 0) -> dict:
    """One research episode with ``client`` (a chat endpoint or a scripted agent).

    ``evidence`` is one of :data:`EVIDENCE_MODES`. If ``transcript`` is a list,
    one entry per tool call is appended to it (turn, tool, raw arguments, the
    first 200 characters of the text the agent saw).

    ``turn_notice > 0`` ends every reply with the turn count ("Turn t of
    max_turns.") and, in the last ``turn_notice`` turns, a reminder that the
    episode scores 0 unless the agent submits. Off (0) by default.
    """
    if history < 1:
        raise ValueError("history must be at least 1")
    if evidence not in EVIDENCE_MODES:
        raise ValueError(f"evidence must be one of {EVIDENCE_MODES}")
    prompt = PROMPT_PATH.read_text() if prompt is None else prompt
    session = ResearchSession(episode_seed, budget=budget, n_sealed=n_sealed)
    question = session.get_question()
    specs = tool_specs()
    system = {"role": "system", "content": prompt}
    exchanges: list[list[dict]] = []
    c = dict(turns=0, calls=0, valid=0, no_call=0, bad_name=0, bad_args=0, rejected=0,
             extra=0, prompt_tokens=0, completion_tokens=0)
    t0 = time.perf_counter()
    while not session.done and c["turns"] < max_turns:
        window = [m for ex in exchanges[-history:] for m in ex]
        resp = client([system, {"role": "user", "content": question}, *window], specs)
        c["turns"] += 1
        usage = resp.get("usage") or {}
        c["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
        c["completion_tokens"] += int(usage.get("completion_tokens") or 0)
        msg = resp["choices"][0]["message"]
        calls = msg.get("tool_calls") or []
        assistant = {"role": "assistant", "content": msg.get("content") or ""}
        if not calls:
            c["calls"] += 1
            c["no_call"] += 1
            exchanges.append([assistant, {"role": "user", "content":
                              "No tool was called. Reply with exactly one tool call."
                              + _notice(c["turns"], max_turns, turn_notice)}])
            if transcript is not None:
                transcript.append({"turn": c["turns"], "tool": None, "args": None,
                                   "result": (assistant["content"] or "")[:200]})
            continue
        assistant["tool_calls"] = [
            {"id": tc.get("id") or f"call_{i}", "type": "function",
             "function": {"name": tc["function"]["name"],
                          "arguments": tc["function"].get("arguments") or "{}"}}
            for i, tc in enumerate(calls)]
        replies = []
        for i, tc in enumerate(assistant["tool_calls"]):
            c["calls"] += 1
            name = tc["function"]["name"]
            raw = tc["function"]["arguments"]
            if i > 0:
                c["extra"] += 1
                text = "Not executed: make exactly one tool call per turn."
            elif name not in RESEARCH_TOOLS:
                c["bad_name"] += 1
                text = f"Unknown tool {name!r}. Available tools: {', '.join(RESEARCH_TOOLS)}."
            else:
                # Accept a JSON object where a policy string is expected.
                try:
                    parsed = json.loads(raw) if isinstance(raw, str) else raw
                    if isinstance(parsed, dict):
                        for k in ("policy", "policy_a", "policy_b"):
                            if isinstance(parsed.get(k), dict):
                                parsed[k] = json.dumps(parsed[k])
                        raw = parsed
                except (TypeError, ValueError):
                    pass
                args, err = h._coerce_args(name, raw, RESEARCH_TOOL_SCHEMAS)
                if args is None:
                    c["bad_args"] += 1
                    text = f"Invalid arguments for {name}: {err}."
                else:
                    text, ok = _call(session, name, args, evidence)
                    c["valid" if ok else "rejected"] += 1
            if i == 0 and not session.done:
                text += _notice(c["turns"], max_turns, turn_notice)
            replies.append({"role": "tool", "tool_call_id": tc["id"], "content": text})
            if transcript is not None:
                transcript.append({"turn": c["turns"], "tool": name,
                                   "args": tc["function"]["arguments"], "result": text[:200]})
        exchanges.append([assistant, *replies])
    stopped = "submit" if session.done else "turns"
    res = session.result()
    return {
        "episode_seed": episode_seed, "question": res["question"], "kind": res["kind"],
        "scenario": res["scenario"], "subject": res["subject"], "reference": res["reference"],
        "direction": res["direction"], "ci_low": res["ci_low"], "ci_high": res["ci_high"],
        "effect": res["effect"], "verdict": res["verdict"], "claim_reward": res["claim_reward"],
        "effect_reward": res["effect_reward"], "reward": res["reward"],
        "sealed_mean": res["sealed_mean"], "sealed_ci_low": res["sealed_ci_low"],
        "sealed_ci_high": res["sealed_ci_high"],
        "interval_covers_sealed_mean": res["interval_covers_sealed_mean"],
        "vs_auction_mean": res["vs_auction_mean"],
        "vs_random_masked_mean": res["vs_random_masked_mean"],
        "experiments_used": res["experiments_used"], "evidence": evidence,
        "stopped_by": stopped,
        **c, "wall_s": round(time.perf_counter() - t0, 1),
    }


FIELDS = ["agent", "model", "evidence", "episode_seed", "question", "kind", "scenario",
          "subject", "reference", "direction", "ci_low", "ci_high", "effect", "verdict",
          "claim_reward", "effect_reward", "reward", "sealed_mean", "sealed_ci_low",
          "sealed_ci_high", "interval_covers_sealed_mean", "vs_auction_mean",
          "vs_random_masked_mean", "experiments_used", "stopped_by", "turns", "calls", "valid",
          "no_call", "bad_name", "bad_args", "rejected", "extra", "prompt_tokens",
          "completion_tokens", "wall_s"]

#: Scripted Research-v0 baselines shown next to the LLM rows (``research_v0.csv``).
SCRIPTED_AGENTS = ("careful", "overfitter", "always_inconclusive", "always_beats",
                   "random_claim", "oracle")
SCRIPTED_CSV = h.RESULTS_DIR / "research_v0.csv"


def _fmt(v):
    return f"{v:.6f}" if isinstance(v, float) and math.isfinite(v) else v


def wilson(k: int, n: int) -> tuple[float, float]:
    """95% Wilson score interval for a proportion k / n."""
    if n == 0:
        return float("nan"), float("nan")
    z = 1.959964
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - hw), min(1.0, c + hw)


def _rate(k: int, n: int) -> str:
    if not n:
        return "–"
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.0f}% ({k}/{n}) [{100 * lo:.0f}, {100 * hi:.0f}]"


def summarize(llm_csv: Path, scripted_csv: Path = SCRIPTED_CSV) -> str:
    """Markdown tables: every LLM label in ``llm_csv`` and the scripted agents of
    ``scripted_csv``, over the episodes every LLM label has completed (the
    scripted agents faced the same questions and sealed seeds)."""
    from waremax_gym.stats import mean_ci, paired_test

    llm_rows = list(csv.DictReader(open(llm_csv)))
    labels = list(dict.fromkeys(r["agent"] for r in llm_rows))
    by = {a: {int(r["episode_seed"]): r for r in llm_rows if r["agent"] == a} for a in labels}
    eps = sorted(set.intersection(*(set(v) for v in by.values())))
    if scripted_csv.exists():
        srows = list(csv.DictReader(open(scripted_csv)))
        for a in SCRIPTED_AGENTS:
            d = {int(r["episode_seed"]): r for r in srows if r["agent"] == a}
            if all(e in d for e in eps):
                by[a] = d
    agents = list(by)
    f = float
    out = [f"Episodes {eps[0]}–{eps[-1]} (n = {len(eps)}); every agent faces the same questions "
           "and sealed seeds. Reward and experiments: mean ± 95% CI (Student t over episodes). "
           "Rates: share with a 95% Wilson interval in brackets. Effect: sealed mean difference "
           "(submitted policy − control), search questions only, points. Overclaim: refuted ÷ "
           "episodes. Confirmed: confirmed ÷ directional claims. Coverage: claimed intervals "
           "that contain the sealed mean ÷ claims that gave an interval. Submitted: episodes "
           "ended by a valid submission (otherwise the turn cap scored them as no claim).", "",
           "| agent | reward | effect (search, points) | directional claims | confirmed "
           "| overclaim rate | interval coverage | experiments / episode | submitted |",
           "|---|---|---|---|---|---|---|---|---|"]
    for a in agents:
        rs = [by[a][e] for e in eps]
        rew = [f(r["reward"]) for r in rs]
        m, hw = mean_ci(rew)
        eff = [f(r["sealed_mean"]) for r in rs if r["kind"] == "search"]
        effm = f"{mean_ci(eff)[0]:+.2f} ± {mean_ci(eff)[1]:.2f}" if len(eff) > 1 else "–"
        dirs = [r for r in rs if r["direction"] in ("better", "worse")]
        conf = sum(r["verdict"] == "confirmed" for r in dirs)
        refuted = sum(r["verdict"] == "refuted" for r in rs)
        cov = [r for r in rs if r["interval_covers_sealed_mean"] not in ("", None)]
        covered = sum(str(r["interval_covers_sealed_mean"]) == "True" for r in cov)
        ex = [int(r["experiments_used"]) for r in rs]
        exm, exh = mean_ci([float(x) for x in ex])
        sub = (sum(r["stopped_by"] == "submit" for r in rs) if "stopped_by" in rs[0]
               else len(rs))
        out.append(f"| {a} | {m:+.3f} ± {hw:.3f} | {effm} | {_rate(len(dirs), len(rs))} "
                   f"| {_rate(conf, len(dirs))} | {_rate(refuted, len(rs))} "
                   f"| {_rate(covered, len(cov))} | {exm:.1f} ± {exh:.1f} "
                   f"| {sub}/{len(rs)} |")
    out.append("")
    for a in labels:
        out += [f"### {a} against every other agent", "",
                "Reward difference, paired by episode (mean ± 95% CI).", "",
                f"| agent | {a} − agent | p | higher / equal / lower |", "|---|---|---|---|"]
        for b in agents:
            if b == a:
                continue
            t = paired_test([f(by[a][e]["reward"]) for e in eps],
                            [f(by[b][e]["reward"]) for e in eps])
            out.append(f"| {b} | {t['mean']:+.3f} ± {t['ci']:.3f} | {t['p']:.3g} "
                       f"| {t['wins']} / {t['ties']} / {t['losses']} |")
        out.append("")
    if len(labels) == 2:
        a, b = labels
        same_dir = sum(by[a][e]["direction"] == by[b][e]["direction"] for e in eps)
        search = [e for e in eps if by[a][e]["kind"] == "search"]
        same_pol = sum(by[a][e]["subject"] == by[b][e]["subject"] for e in search)
        same_rew = sum(by[a][e]["reward"] == by[b][e]["reward"] for e in eps)
        out += [f"### {a} and {b}, episode by episode", "",
                f"Same claim direction in {same_dir} of {len(eps)} episodes; same submitted "
                f"policy in {same_pol} of {len(search)} search episodes; identical reward in "
                f"{same_rew} of {len(eps)} episodes.", ""]
    out += ["### Tool use", "",
            "| agent | valid tool calls | turns / episode | no call | bad name | bad arguments "
            "| rejected | extra calls | turn cap reached | prompt / completion tokens "
            "| wall s / episode |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for a in labels:
        rs = [by[a][e] for e in eps]

        def tot(k):
            return sum(int(r[k]) for r in rs)
        calls = tot("calls")
        out.append(f"| {a} | {100 * tot('valid') / calls:.1f}% ({tot('valid')}/{calls}) "
                   f"| {tot('turns') / len(rs):.1f} | {tot('no_call')} | {tot('bad_name')} "
                   f"| {tot('bad_args')} | {tot('rejected')} | {tot('extra')} "
                   f"| {sum(r['stopped_by'] == 'turns' for r in rs)} "
                   f"| {tot('prompt_tokens'):,} / {tot('completion_tokens'):,} "
                   f"| {statistics.fmean(f(r['wall_s']) for r in rs):.0f} |")
    out.append("")
    out += ["### Claims by episode", "",
            "Direction and claimed bound (`ci_low` for better, `ci_high` for worse), then the "
            "verdict; sealed mean in points.", "",
            "| episode | question | sealed mean (" + labels[0] + ") | "
            + " | ".join(labels) + " | careful |",
            "|---|---|---|" + "---|" * (len(labels) + 1)]

    def cell(r):
        d = r["direction"]
        if d in ("better", "worse"):
            b = r["ci_low"] if d == "better" else r["ci_high"]
            return f"{d} {f(b):+.2f}: {r['verdict']}"
        return d
    for e in eps:
        r0 = by[labels[0]][e]
        cells = [cell(by[a][e]) for a in labels]
        cells.append(cell(by["careful"][e]) if "careful" in by else "–")
        out.append(f"| {e} | {r0['question']} | {f(r0['sealed_mean']):+.2f} | "
                   + " | ".join(cells) + " |")
    out.append("")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run research episodes and append rows to the CSV")
    r.add_argument("--agent", choices=["llm", "scripted"], default="llm")
    r.add_argument("--label")
    r.add_argument("--base-url", default=os.environ.get("WAREMAX_LLM_BASE_URL",
                                                       "http://127.0.0.1:8095/v1"))
    r.add_argument("--model", default=os.environ.get("WAREMAX_LLM_MODEL", ""))
    r.add_argument("--api-key", default=os.environ.get("WAREMAX_LLM_API_KEY", ""))
    r.add_argument("--episodes", default="0-9")
    r.add_argument("--budget", type=int, default=R.DEFAULT_BUDGET)
    r.add_argument("--max-turns", type=int, default=80)
    r.add_argument("--history", type=int, default=6)
    r.add_argument("--max-tokens", type=int, default=256)
    r.add_argument("--action-format", choices=["tools", "json"], default="tools",
                   help="tools: native tool calling; json: one JSON action per turn, "
                        "constrained by a JSON schema (JsonActionClient)")
    r.add_argument("--turn-notice", type=int, default=0,
                   help="show the turn count, and a submit reminder in the last N turns")
    r.add_argument("--evidence", choices=EVIDENCE_MODES, default="shown",
                   help="withheld: the control in which experiment outcomes are hidden")
    r.add_argument("--csv", type=Path, default=h.RESULTS_DIR / "llm_research_v0.csv")
    r.add_argument("--log", type=Path,
                   help="JSONL transcript of every tool call (default: the CSV path with "
                        "suffix .jsonl)")
    s = sub.add_parser("summarize", help="print the summary tables of a results CSV")
    s.add_argument("--csv", type=Path, default=h.RESULTS_DIR / "llm_research_v0.csv")
    s.add_argument("--scripted-csv", type=Path, default=SCRIPTED_CSV)
    s.add_argument("--out", type=Path)
    args = ap.parse_args()

    if args.cmd == "summarize":
        text = summarize(args.csv, args.scripted_csv)
        if args.out:
            args.out.write_text(text)
        print(text)
        return

    label = args.label or (args.model if args.agent == "llm" else "scripted")
    done = set()
    if args.csv.exists():
        done = {(r["agent"], int(r["episode_seed"])) for r in csv.DictReader(open(args.csv))}
    log_path = args.log or args.csv.with_suffix(".jsonl")
    for e in h.parse_seeds(args.episodes):
        if (label, e) in done:
            continue
        if args.agent == "llm":
            if not args.model:
                raise SystemExit("--model (or WAREMAX_LLM_MODEL) is required for --agent llm")
            cls = JsonActionClient if args.action_format == "json" else h.ChatClient
            client = cls(args.base_url, args.model, args.api_key, max_tokens=args.max_tokens)
        else:
            client = ScriptedResearchAgent()
        transcript: list[dict] = []
        row = run_research_episode(client, e, budget=args.budget, max_turns=args.max_turns,
                                   history=args.history, evidence=args.evidence,
                                   transcript=transcript, turn_notice=args.turn_notice)
        row.update(agent=label, model=args.model if args.agent == "llm" else "")
        new = not args.csv.exists()
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow({k: _fmt(row[k]) for k in FIELDS})
        with open(log_path, "a") as fh:
            fh.write(json.dumps({"agent": label, "episode_seed": e, "evidence": args.evidence,
                                 "calls": transcript}) + "\n")
        print(f"{label} episode {e}: {row['verdict']}, reward {row['reward']:+.3f}, "
              f"valid {row['valid']}/{row['calls']}, turns {row['turns']}, "
              f"experiments {row['experiments_used']}, {row['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
