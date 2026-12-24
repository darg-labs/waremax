"""The Inspect AI task, run end to end with Inspect's offline mockllm model (no API key)."""

from __future__ import annotations

import re

import pytest

pytest.importorskip("inspect_ai")

from inspect_ai import eval as inspect_eval  # noqa: E402
from inspect_ai.model import ModelOutput, get_model  # noqa: E402
from waremax_gym import WarehouseOperator, replay  # noqa: E402
from waremax_inspect import parse_seeds, waremax  # noqa: E402

M = "mockllm/model"


def call(name, **args):
    return ModelOutput.for_tool_call(M, name, args)


def first_candidate(scenario, seed):
    op = WarehouseOperator(scenario, seed=seed)
    op.reset()
    return int(re.findall(r"^\s+(\d+) \|", op.get_state(), flags=re.M)[0])


def run(task, outputs, tmp_path):
    model = get_model(M, custom_outputs=outputs)
    (log,) = inspect_eval(task, model=model, log_dir=str(tmp_path), display="none", max_samples=1)
    assert log.status == "success", log.error
    return log


def tool_replies(sample, name):
    return [m.text for m in sample.messages if m.role == "tool" and m.function == name]


def test_scripted_episode_scores_its_replay(tmp_path):
    rid = first_candidate("Quick", 17)
    outputs = [
        call("get_state"),
        call("assign_task", robot_id=rid),
        call("assign_task", robot_id=999),
        call("finish", policy="least_busy"),
        ModelOutput.from_content(M, "Done."),
    ]
    log = run(waremax(scenario="Quick", seeds="17"), outputs, tmp_path)
    (sample,) = log.samples
    assert "Candidate robots" in tool_replies(sample, "get_state")[0]
    assigned = tool_replies(sample, "assign_task")
    assert assigned[0].startswith(f"Assigned task") and "not a candidate" in assigned[1]
    assert "Final KPIs" in tool_replies(sample, "finish")[0]
    s = sample.scores["service_level"]
    expected = replay("Quick", 17, [["robot", rid]] + [["heuristic", "least_busy"]] * (s.metadata["actions"] - 1))
    assert s.value == expected["service_level"]
    assert s.metadata["decisions_by_agent"] == 1
    assert set(s.metadata["decisions_delegated"]) == {"least_busy"}
    assert "service_level_vs_reference" in s.metadata


def test_no_tool_calls_gives_the_default_policy_result(tmp_path):
    log = run(waremax(scenario="Quick", seeds="17"), [ModelOutput.from_content(M, "I will not call tools.")], tmp_path)
    (sample,) = log.samples
    op = WarehouseOperator("Quick", seed=17)
    op.reset()
    assert sample.scores["service_level"].value == op.result()["service_level"]
    assert sample.scores["service_level"].metadata["decisions_by_agent"] == 0


def test_samples_do_not_share_simulator_state(tmp_path):
    rid = first_candidate("Quick", 17)
    outputs = [
        call("assign_task", robot_id=rid),
        call("finish", policy="round_robin"),
        ModelOutput.from_content(M, "Done."),
        ModelOutput.from_content(M, "Nothing to do."),
    ]
    log = run(waremax(scenario="Quick", seeds="17,18"), outputs, tmp_path)
    by_id = {s.id: s for s in log.samples}
    first, second = by_id["Quick-17"].scores["service_level"], by_id["Quick-18"].scores["service_level"]
    assert first.metadata["decisions_by_agent"] == 1
    assert second.metadata["decisions_by_agent"] == 0 and second.metadata["seed"] == 18
    assert second.value == replay("Quick", 18, [])["service_level"]


def test_tool_call_budget(tmp_path):
    outputs = [call("get_state"), call("get_state"), ModelOutput.from_content(M, "ok")]
    log = run(waremax(scenario="Quick", seeds="17", max_tool_calls=1), outputs, tmp_path)
    replies = tool_replies(log.samples[0], "get_state")
    assert "budget" in replies[1]


def test_parse_seeds():
    assert parse_seeds("1000-1002") == [1000, 1001, 1002]
    assert parse_seeds("1, 5,9") == [1, 5, 9]
    assert parse_seeds(7) == [7]
    with pytest.raises(ValueError):
        parse_seeds("5-3")
