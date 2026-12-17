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

No LLM result has been produced with it yet; CI drives it with a scripted
agent and a local fake endpoint.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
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


def tool_specs() -> list[dict]:
    return [{"type": "function", "function": {"name": n, **RESEARCH_TOOL_SCHEMAS[n]}}
            for n in RESEARCH_TOOLS]


def _call(session: ResearchSession, name: str, args: dict) -> tuple[str, bool]:
    """Run a tool; returns (text, accepted). A call is rejected when the session
    answers with an error message and changes nothing."""
    before = (len(session.log), session.done)
    text = getattr(session, name)(**args)
    if name == "run_experiment":
        return text, len(session.log) > before[0] or text.startswith("(recorded run")
    if name == "submit":
        return text, session.done
    if name == "analyze":
        return text, not text.startswith(("Invalid", "Need both"))
    return text, True


class ScriptedResearchAgent:
    """A scripted stand-in for a chat endpoint: runs the question's two policies
    (search: score(travel=1) and the control) on ``n`` seeds, calls analyze, then
    submits 'better' with the interval if its lower end is above 0, else
    'inconclusive'. It reads only the tool texts."""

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
        interval = messages[-1]["content"].split("95% interval [")[1].split("]")[0]
        lo, hi = (float(x) for x in interval.split(","))
        args = {"direction": "better" if lo > 0 else "inconclusive", "ci_low": lo, "ci_high": hi}
        if self.search:
            args["policy"] = self.a
        return h._tool_response("submit", args)


def run_research_episode(client, episode_seed: int, *, budget: int = R.DEFAULT_BUDGET,
                         n_sealed: int = R.N_SEALED, max_turns: int = 80, history: int = 6,
                         prompt: str | None = None) -> dict:
    """One research episode with ``client`` (a chat endpoint or a scripted agent)."""
    if history < 1:
        raise ValueError("history must be at least 1")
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
                              "No tool was called. Reply with exactly one tool call."}])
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
                    text, ok = _call(session, name, args)
                    c["valid" if ok else "rejected"] += 1
            replies.append({"role": "tool", "tool_call_id": tc["id"], "content": text})
        exchanges.append([assistant, *replies])
    stopped = "submit" if session.done else "turns"
    res = session.result()
    return {
        "episode_seed": episode_seed, "question": res["question"], "kind": res["kind"],
        "scenario": res["scenario"], "subject": res["subject"], "reference": res["reference"],
        "direction": res["direction"], "ci_low": res["ci_low"], "ci_high": res["ci_high"],
        "verdict": res["verdict"], "claim_reward": res["claim_reward"],
        "effect_reward": res["effect_reward"], "reward": res["reward"],
        "sealed_mean": res["sealed_mean"], "experiments_used": res["experiments_used"],
        "stopped_by": stopped,
        **c, "wall_s": round(time.perf_counter() - t0, 1),
    }


FIELDS = ["agent", "model", "episode_seed", "question", "kind", "scenario", "subject",
          "reference", "direction", "ci_low", "ci_high", "verdict", "claim_reward",
          "effect_reward", "reward", "sealed_mean", "experiments_used", "stopped_by", "turns",
          "calls", "valid", "no_call", "bad_name", "bad_args", "rejected", "extra",
          "prompt_tokens", "completion_tokens", "wall_s"]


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
    r.add_argument("--csv", type=Path, default=h.RESULTS_DIR / "llm_research_v0.csv")
    args = ap.parse_args()

    label = args.label or (args.model if args.agent == "llm" else "scripted")
    for e in h.parse_seeds(args.episodes):
        if args.agent == "llm":
            if not args.model:
                raise SystemExit("--model (or WAREMAX_LLM_MODEL) is required for --agent llm")
            client = h.ChatClient(args.base_url, args.model, args.api_key,
                                  max_tokens=args.max_tokens)
        else:
            client = ScriptedResearchAgent()
        row = run_research_episode(client, e, budget=args.budget, max_turns=args.max_turns,
                                   history=args.history)
        row.update(agent=label, model=args.model if args.agent == "llm" else "")
        new = not args.csv.exists()
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow({k: row[k] for k in FIELDS})
        print(f"{label} episode {e}: {row['verdict']}, reward {row['reward']:+.3f}, "
              f"valid {row['valid']}/{row['calls']}, turns {row['turns']}", flush=True)


if __name__ == "__main__":
    main()
