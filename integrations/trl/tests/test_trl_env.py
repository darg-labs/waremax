"""Contract test for the TRL environment_factory adapter (no TRL training, no LLM).

Mirrors how TRL 1.20's GRPOTrainer probes an environment class: public
functions other than ``reset`` and ``get_reward`` become tools, ``reset`` is
called with the dataset row, and ``get_reward`` scores the rollout.
"""

from __future__ import annotations

import inspect
import re

import pytest

from waremax_gym import replay
from waremax_trl import WarehouseOperatorEnv

EXPECTED_TOOLS = {"get_state", "query_orders", "assign_task", "defer_task", "advance_time", "finish"}


def tool_methods(env):
    names = [
        name
        for name, _ in inspect.getmembers(type(env), predicate=inspect.isfunction)
        if name not in ("reset", "get_reward") and not name.startswith("_")
    ]
    return {name: getattr(env, name) for name in names}


def test_tools_match_what_trl_would_expose():
    env = WarehouseOperatorEnv()
    assert set(tool_methods(env)) == EXPECTED_TOOLS


def test_tool_schemas_render_with_transformers():
    utils = pytest.importorskip("transformers.utils")
    for name, fn in tool_methods(WarehouseOperatorEnv()).items():
        schema = utils.get_json_schema(fn)
        assert schema["function"]["name"] == name
        assert schema["function"]["description"]


def test_rollout_with_a_scripted_policy():
    env = WarehouseOperatorEnv()
    row = {"prompt": [{"role": "user", "content": "Run this shift."}], "seed": 9, "scenario": "PeakTight"}
    briefing = env.reset(**row)
    assert "dispatch operator" in briefing
    for _ in range(8):
        rows = re.findall(r"^\s+(\d+) \|\s+([\d.]+) \|", env.get_state(), flags=re.M)
        env.assign_task(int(min(rows, key=lambda r: float(r[1]))[0]))
    env.advance_time(1.5, "least_busy")
    env.finish("round_robin")
    reward = env.get_reward()
    log = env._op.action_log
    assert reward == replay("PeakTight", 9, log)["service_level"]
