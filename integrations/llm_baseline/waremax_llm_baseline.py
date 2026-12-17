"""LLM-agent baseline for WareMax through the text tool interface (experimental).

Drives :class:`waremax_gym.WarehouseOperator` episodes with any OpenAI-compatible
chat-completions endpoint (llama.cpp ``llama-server``, vLLM, ...), using native
tool calling, temperature 0 and the committed system prompt in ``prompt.md``.
It uses only the Python standard library, so it needs no client package.

Protocol (see ``docs/llm-agents.md``):

- The agent sees the briefing and the pending decision, and gets the dispatch
  tools ``get_state``, ``query_orders``, ``assign_task`` and ``defer_task``
  (``--tools all`` adds ``advance_time`` and ``finish``).
- It is responsible for the first ``--max-decisions`` simulator decisions of
  the shift, within ``--max-turns`` model turns. Then the harness hands the
  rest of the shift to ``--fallback`` (default ``auction``, the best heuristic
  on the v1 scenarios) and scores the whole shift.
- Every tool result other than ``get_state`` ends with the pending decision
  (the ``get_state`` text). The context is the system prompt, the briefing and
  the last ``--history`` exchanges (default 1), so the agent always sees the
  current decision but little of its own past.
- A tool call is *valid* if it names an offered tool, its arguments parse as
  JSON with the required arguments of the right type, and the operator accepts
  it (e.g. the robot is a candidate). A turn without a tool call counts as one
  invalid call; extra calls in one turn are not executed and count as invalid.

The same loop runs scripted agents (``--agent random`` picks a uniformly
random candidate from the text; ``--agent nearest`` the smallest minimum
travel time), which give the baselines under the identical protocol.

    python integrations/llm_baseline/waremax_llm_baseline.py run --agent llm \\
        --base-url http://127.0.0.1:8095/v1 --model qwen2.5-3b-instruct \\
        --scenarios MixedFleetUrgent MixedFleetTight --seeds 1000-1009
    python integrations/llm_baseline/waremax_llm_baseline.py summarize

``--base-url``, ``--model`` and ``--api-key`` default to the environment
variables ``WAREMAX_LLM_BASE_URL``, ``WAREMAX_LLM_MODEL`` and
``WAREMAX_LLM_API_KEY``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path

from waremax_gym import HEURISTICS, WarehouseOperator

HERE = Path(__file__).resolve().parent
PROMPT_PATH = HERE / "prompt.md"
RESULTS_DIR = HERE.parents[1] / "crates" / "waremax-gym" / "python" / "results"

_POLICY_ENUM = list(HEURISTICS)

TOOL_SCHEMAS = {
    "get_state": {
        "description": "Describe the pending dispatch decision: simulated time, the task, its "
                       "order's deadline, the destination station's queue, and the candidate "
                       "robots (id, distance to the pickup, minimum travel time, queued tasks, "
                       "battery).",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    "query_orders": {
        "description": "List open orders, earliest deadline first.",
        "parameters": {
            "type": "object",
            "properties": {"limit": {"type": "integer",
                                     "description": "maximum number of orders to list (1-32)"}},
            "required": [],
        },
    },
    "assign_task": {
        "description": "Assign the pending task to one of the candidate robots listed in the "
                       "current state, then advance the simulation to the next decision.",
        "parameters": {
            "type": "object",
            "properties": {"robot_id": {"type": "integer",
                                        "description": "id of a candidate robot"}},
            "required": ["robot_id"],
        },
    },
    "defer_task": {
        "description": "Leave the pending task unassigned; it is offered again at the next "
                       "dispatch round.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    "advance_time": {
        "description": "Let a built-in dispatcher make every decision for the next stretch of "
                       "simulated time.",
        "parameters": {
            "type": "object",
            "properties": {
                "minutes": {"type": "number", "description": "simulated minutes (0.1-60)"},
                "policy": {"type": "string", "enum": _POLICY_ENUM},
            },
            "required": ["minutes", "policy"],
        },
    },
    "finish": {
        "description": "Hand the rest of the shift to a built-in dispatcher and end it.",
        "parameters": {
            "type": "object",
            "properties": {"policy": {"type": "string", "enum": _POLICY_ENUM}},
            "required": ["policy"],
        },
    },
}
DISPATCH_TOOLS = ("get_state", "query_orders", "assign_task", "defer_task")
ALL_TOOLS = DISPATCH_TOOLS + ("advance_time", "finish")
_ACTIONS = ("assign_task", "defer_task", "advance_time", "finish")


def tool_specs(names) -> list[dict]:
    return [{"type": "function", "function": {"name": n, **TOOL_SCHEMAS[n]}} for n in names]


# -- chat clients ----------------------------------------------------------------


class ChatClient:
    """Minimal OpenAI-compatible ``/chat/completions`` client (standard library only)."""

    def __init__(self, base_url: str, model: str, api_key: str = "", timeout: float = 900.0,
                 max_tokens: int = 64, seed: int = 0, retries: int = 3):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.seed = seed
        self.retries = retries

    def __call__(self, messages: list[dict], tools: list[dict]) -> dict:
        body = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
        }
        return self.post(body)

    def post(self, body: dict) -> dict:
        """POST a chat-completions request body, with retries; returns the JSON reply."""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers=headers)
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read())
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt == self.retries:
                    raise RuntimeError(f"chat endpoint {self.url} failed: {e}") from e
                time.sleep(2.0 * (attempt + 1))
        raise AssertionError("unreachable")


_ROW = re.compile(r"^\s+(\d+) \|\s+([\d.]+) \|\s+([\d.]+) \|", flags=re.M)


def _last_state(messages: list[dict]) -> str:
    for m in reversed(messages):
        if "Candidate robots" in (m.get("content") or ""):
            return m["content"]
    raise ValueError("no state in the context")


def _tool_response(name: str, args: dict, call_id: str = "call_0") -> dict:
    msg = {"role": "assistant", "content": None,
           "tool_calls": [{"id": call_id, "type": "function",
                           "function": {"name": name, "arguments": json.dumps(args)}}]}
    return {"choices": [{"message": msg, "finish_reason": "tool_calls"}], "usage": {}}


class ScriptedAgent:
    """A scripted stand-in for a chat endpoint: reads the candidate table from the
    latest state text in the context and answers with an ``assign_task`` call.

    ``rule="random"``: a uniformly random candidate (``random.Random(seed)``);
    ``rule="nearest"``: the smallest minimum travel time (ties: lowest id).
    """

    def __init__(self, rule: str = "random", seed: int = 0):
        if rule not in ("random", "nearest"):
            raise ValueError(rule)
        self.rule = rule
        self.rng = random.Random(seed)

    def __call__(self, messages: list[dict], tools: list[dict]) -> dict:
        rows = _ROW.findall(_last_state(messages).split("Candidate robots", 1)[1])
        if self.rule == "random":
            rid = int(self.rng.choice(rows)[0])
        else:
            rid = int(min(rows, key=lambda r: (float(r[2]), int(r[0])))[0])
        return _tool_response("assign_task", {"robot_id": rid})


# -- one episode -------------------------------------------------------------------


def _coerce_args(name: str, raw, schemas: dict | None = None) -> tuple[dict | None, str]:
    """Parse and type-check tool arguments against ``schemas`` (default: the
    operator tools). Returns (kwargs, error)."""
    schemas = TOOL_SCHEMAS if schemas is None else schemas
    if raw is None or raw == "":
        args = {}
    elif isinstance(raw, dict):
        args = raw
    else:
        try:
            args = json.loads(raw)
        except (TypeError, ValueError):
            return None, "arguments are not valid JSON"
    if not isinstance(args, dict):
        return None, "arguments must be a JSON object"
    props = schemas[name]["parameters"]["properties"]
    out = {}
    for key in schemas[name]["parameters"]["required"]:
        if key not in args:
            return None, f"missing required argument {key!r}"
    for key, spec in props.items():
        if key not in args:
            continue
        v = args[key]
        if spec["type"] == "integer":
            if isinstance(v, bool) or not (isinstance(v, int) or
                                           (isinstance(v, str) and v.strip().lstrip("-").isdigit())):
                return None, f"{key} must be an integer"
            out[key] = int(v)
        elif spec["type"] == "number":
            try:
                out[key] = float(v)
            except (TypeError, ValueError):
                return None, f"{key} must be a number"
            if not math.isfinite(out[key]):
                return None, f"{key} must be finite"
        else:
            if not isinstance(v, str):
                return None, f"{key} must be a string"
            out[key] = v
    return out, ""


def _candidate_table(op: WarehouseOperator) -> dict[int, float]:
    """Candidate robot id -> minimum travel time, read from the get_state text."""
    text = op.get_state().split("Candidate robots", 1)[-1]
    return {int(r[0]): float(r[2]) for r in _ROW.findall(text)}


def _split_briefing(op: WarehouseOperator, briefing: str) -> str:
    state = op.get_state()
    return briefing[: len(briefing) - len(state)].rstrip() if briefing.endswith(state) else briefing


def run_episode(client, scenario: str, seed: int, *, max_decisions: int = 10,
                max_turns: int = 25, fallback: str = "auction", history: int = 1,
                tools=DISPATCH_TOOLS, prompt: str | None = None) -> dict:
    """Run one shift with ``client`` (a chat endpoint or a scripted agent).

    Returns a dict with the KPIs, the operator result (including the action log
    for :func:`waremax_gym.replay`) and tool-call validity counts.
    """
    if history < 1:
        raise ValueError("history must be at least 1 (the latest exchange holds the state)")
    prompt = PROMPT_PATH.read_text() if prompt is None else prompt
    op = WarehouseOperator(scenario, seed=seed, default_policy=fallback,
                           reference_policy=fallback)
    briefing = op.reset()
    intro = _split_briefing(op, briefing)
    specs = tool_specs(tools)
    system = {"role": "system", "content": prompt}
    exchanges: list[list[dict]] = []
    c = dict(turns=0, calls=0, valid=0, no_call=0, bad_name=0, bad_args=0, rejected=0,
             extra=0, prompt_tokens=0, completion_tokens=0, choices=0, fastest=0)
    ranks: list[float] = []
    t0 = time.perf_counter()
    while not op.done and len(op.action_log) < max_decisions and c["turns"] < max_turns:
        first = {"role": "user", "content": briefing if not exchanges else intro}
        window = [m for ex in exchanges[-history:] for m in ex]
        resp = client([system, first, *window], specs)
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
            exchanges.append([assistant, {
                "role": "user",
                "content": "No tool was called. Reply with exactly one tool call.\n\n"
                           + op.get_state()}])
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
            if i > 0:
                c["extra"] += 1
                text = "Not executed: make exactly one tool call per turn."
            elif name not in tools:
                c["bad_name"] += 1
                text = f"Unknown tool {name!r}. Available tools: {', '.join(tools)}."
            else:
                args, err = _coerce_args(name, tc["function"]["arguments"])
                if args is None:
                    c["bad_args"] += 1
                    text = f"Invalid arguments for {name}: {err}."
                else:
                    before = len(op.action_log)
                    table = _candidate_table(op) if name == "assign_task" else {}
                    text = getattr(op, name)(**args)
                    if name == "assign_task" and len(op.action_log) > before and len(table) > 1:
                        # Choice quality: rank of the chosen robot's minimum travel time
                        # among the candidates (0 = fastest, 1 = slowest).
                        eta = table[args["robot_id"]]
                        c["choices"] += 1
                        c["fastest"] += eta == min(table.values())
                        ranks.append(sum(v < eta for v in table.values()) / (len(table) - 1))
                    if name in _ACTIONS and len(op.action_log) == before and name != "finish":
                        c["rejected"] += 1
                    else:
                        c["valid"] += 1
                if i == 0 and name != "get_state" and not op.done:
                    # Every result ends with the pending decision, so the latest
                    # exchange always holds the current state.
                    text += "\n\n" + op.get_state()
            replies.append({"role": "tool", "tool_call_id": tc["id"], "content": text})
        exchanges.append([assistant, *replies])
    agent_decisions = len(op.action_log)
    capped = "decisions" if agent_decisions >= max_decisions else (
        "turns" if c["turns"] >= max_turns and not op.done else "")
    if not op.done:
        op.finish(fallback)
    res = op.result()
    return {
        "scenario": scenario, "seed": seed, "fallback": fallback,
        "max_decisions": max_decisions, "max_turns": max_turns,
        "service_level_pct": round(100 * res["service_level"], 6),
        "on_time_pct": round(100 * res["on_time_rate"], 6),
        "orders_completed": res["orders_completed"],
        "orders_open_overdue": res["orders_open_overdue"],
        "fallback_full_service_level_pct": round(100 * res["reference_service_level"], 6),
        "agent_decisions": agent_decisions,
        "agent_assigned": res["decisions_by_agent"],
        "agent_deferred": res["decisions_deferred"],
        "total_decisions": res["decisions"],
        "stopped_by": capped or "shift_end",
        **{k: c[k] for k in ("turns", "calls", "valid", "no_call", "bad_name", "bad_args",
                             "rejected", "extra", "prompt_tokens", "completion_tokens")},
        "multi_choice_assignments": c["choices"],
        "fastest_pct": round(100 * c["fastest"] / c["choices"], 3) if c["choices"] else "",
        "eta_rank": round(statistics.fmean(ranks), 4) if ranks else "",
        "wall_s": round(time.perf_counter() - t0, 1),
        "action_log": res["action_log"],
    }


# -- batch runs and summary ----------------------------------------------------------

FIELDS = ["agent", "model", "scenario", "seed", "fallback", "max_decisions", "max_turns",
          "service_level_pct", "on_time_pct", "orders_completed", "orders_open_overdue",
          "fallback_full_service_level_pct", "agent_decisions", "agent_assigned",
          "agent_deferred", "total_decisions", "stopped_by", "turns", "calls", "valid",
          "no_call", "bad_name", "bad_args", "rejected", "extra", "prompt_tokens",
          "completion_tokens", "multi_choice_assignments", "fastest_pct", "eta_rank", "wall_s"]


def parse_seeds(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def _mean_ci(xs):
    from waremax_gym.stats import mean_ci
    return mean_ci(xs)


def summarize(csv_path: Path, full_csv: Path = RESULTS_DIR / "baselines_v1.csv") -> str:
    """Markdown tables per scenario over the seeds every agent has completed.

    Rows: each agent under the protocol; the fallback heuristic for the whole
    shift (from the harness's own reference replay); and masked-random for the
    whole shift, read from ``full_csv`` (the committed v1 baselines) if present.
    """
    from waremax_gym.stats import paired_test

    rows = list(csv.DictReader(open(csv_path)))
    full_rows = list(csv.DictReader(open(full_csv))) if full_csv.exists() else []
    agents = list(dict.fromkeys(r["agent"] for r in rows))
    ref = next((a for a in agents if a.startswith("random")), None)
    out = []
    for sc in dict.fromkeys(r["scenario"] for r in rows):
        sel = [r for r in rows if r["scenario"] == sc]
        by = {a: {int(r["seed"]): r for r in sel if r["agent"] == a} for a in agents}
        seeds = sorted(set.intersection(*(set(v) for v in by.values() if v)))
        if len(seeds) < 2:
            continue
        fb = sel[0]["fallback"]
        first = next(a for a in agents if by[a])
        table = {a: [float(by[a][s]["service_level_pct"]) for s in seeds] for a in agents if by[a]}
        table[f"`{fb}` throughout"] = [float(by[first][s]["fallback_full_service_level_pct"])
                                       for s in seeds]
        rnd_full = {int(r["seed"]): float(r["service_level_pct"]) for r in full_rows
                    if r["scenario"] == sc and r["policy"] == "random_masked"}
        if all(s in rnd_full for s in seeds):
            table["masked-random throughout"] = [rnd_full[s] for s in seeds]
        out += [f"### {sc}", "",
                f"Seeds {seeds[0]}–{seeds[-1]} (n = {len(seeds)}). The agent makes the first "
                f"{sel[0]['max_decisions']} decisions (at most {sel[0]['max_turns']} model turns), "
                f"then `{fb}` finishes the shift. Service level %, mean ± 95% CI; Δ are paired by "
                "seed, in points. Fastest = share of the agent's assignments with more than one "
                "candidate that went to the robot with the smallest minimum travel time.", "",
                f"| agent | service level % | Δ vs random prefix | Δ vs `{fb}` throughout "
                "| valid tool calls | fastest | turns / episode |",
                "|---|---|---|---|---|---|---|"]
        fb_key = f"`{fb}` throughout"

        def gap(a, b):
            if a == b or b not in table:
                return "–"
            t = paired_test(table[a], table[b])
            return f"{t['mean']:+.1f} ± {t['ci']:.1f}"

        for a, sl in table.items():
            m, ci = _mean_ci(sl)
            valid = fastest = turns = "–"
            if a in by:
                rs = [by[a][s] for s in seeds]
                calls = sum(int(r["calls"]) for r in rs)
                ok = sum(int(r["valid"]) for r in rs)
                valid = f"{100 * ok / calls:.1f}% ({ok}/{calls})" if calls else "–"
                n = sum(int(r["multi_choice_assignments"]) for r in rs)
                fast = sum(round(float(r["fastest_pct"]) * int(r["multi_choice_assignments"]) / 100)
                           for r in rs if r["fastest_pct"] != "")
                fastest = f"{100 * fast / n:.0f}% ({fast}/{n})" if n else "–"
                turns = f"{statistics.fmean(int(r['turns']) for r in rs):.1f}"
            out.append(f"| {a} | {m:.1f} ± {ci:.1f} | {gap(a, ref)} | {gap(a, fb_key)} "
                       f"| {valid} | {fastest} | {turns} |")
        out.append("")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run episodes and append rows to the CSV")
    r.add_argument("--agent", choices=["llm", "random", "nearest"], default="llm")
    r.add_argument("--label", help="agent name in the CSV (default: the model, or the rule)")
    r.add_argument("--base-url", default=os.environ.get("WAREMAX_LLM_BASE_URL",
                                                       "http://127.0.0.1:8095/v1"))
    r.add_argument("--model", default=os.environ.get("WAREMAX_LLM_MODEL", ""))
    r.add_argument("--api-key", default=os.environ.get("WAREMAX_LLM_API_KEY", ""))
    r.add_argument("--scenarios", nargs="+", default=["MixedFleetUrgent", "MixedFleetTight"])
    r.add_argument("--seeds", default="1000-1009")
    r.add_argument("--max-decisions", type=int, default=10)
    r.add_argument("--max-turns", type=int, default=25)
    r.add_argument("--fallback", default="auction", choices=list(HEURISTICS))
    r.add_argument("--history", type=int, default=1)
    r.add_argument("--tools", choices=["dispatch", "all"], default="dispatch")
    r.add_argument("--max-tokens", type=int, default=64)
    r.add_argument("--csv", type=Path, default=RESULTS_DIR / "llm_v1.csv")
    s = sub.add_parser("summarize", help="print the summary table of a results CSV")
    s.add_argument("--csv", type=Path, default=RESULTS_DIR / "llm_v1.csv")
    s.add_argument("--out", type=Path)
    args = ap.parse_args()

    if args.cmd == "summarize":
        text = summarize(args.csv)
        if args.out:
            args.out.write_text(text)
        print(text)
        return

    tools = DISPATCH_TOOLS if args.tools == "dispatch" else ALL_TOOLS
    label = args.label or (args.model if args.agent == "llm" else f"{args.agent} (scripted)")
    done = set()
    if args.csv.exists():
        done = {(r["agent"], r["scenario"], int(r["seed"])) for r in csv.DictReader(open(args.csv))}
    log_path = args.csv.with_suffix(".jsonl")
    # Seed-major order: an interrupted run still covers every scenario.
    for seed in parse_seeds(args.seeds):
        for sc in args.scenarios:
            if (label, sc, seed) in done:
                continue
            if args.agent == "llm":
                if not args.model:
                    raise SystemExit("--model (or WAREMAX_LLM_MODEL) is required for --agent llm")
                client = ChatClient(args.base_url, args.model, args.api_key,
                                    max_tokens=args.max_tokens)
            else:
                client = ScriptedAgent(args.agent, seed=seed)
            row = run_episode(client, sc, seed, max_decisions=args.max_decisions,
                              max_turns=args.max_turns, fallback=args.fallback,
                              history=args.history, tools=tools)
            # The agent's own decisions; replay(scenario, seed, log,
            # default_policy=fallback) reproduces the whole shift.
            log = row.pop("action_log")[: row["agent_decisions"]]
            row.update(agent=label, model=args.model if args.agent == "llm" else "")
            new = not args.csv.exists()
            args.csv.parent.mkdir(parents=True, exist_ok=True)
            with open(args.csv, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                if new:
                    w.writeheader()
                w.writerow({k: row[k] for k in FIELDS})
            with open(log_path, "a") as f:
                f.write(json.dumps({"agent": label, "scenario": sc, "seed": seed,
                                    "fallback": args.fallback, "action_log": log}) + "\n")
            print(f"{label} {sc} seed {seed}: service level {row['service_level_pct']:.1f}% "
                  f"(fallback throughout {row['fallback_full_service_level_pct']:.1f}%), "
                  f"valid {row['valid']}/{row['calls']}, turns {row['turns']}, "
                  f"{row['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
