"""Tests for the text/tool operator interface (scripted policies, no LLM)."""

from __future__ import annotations

import json
import re

import pytest

from waremax_gym import WarehouseOperator, replay, run_baseline, scenario_kwargs


def nearest_by_text(op: WarehouseOperator) -> int:
    """A scripted 'agent' that only reads get_state's text: pick the closest robot."""
    rows = re.findall(r"^\s+(\d+) \|\s+([\d.]+) \|", op.get_state(), flags=re.M)
    return int(min(rows, key=lambda r: (float(r[1]), int(r[0])))[0])


def test_briefing_and_tools_read_as_text():
    op = WarehouseOperator("StandardTight", seed=4)
    brief = op.reset()
    assert "dispatch operator" in brief and "Candidate robots" in brief
    assert "open order" in op.query_orders(5)
    assert "not a candidate" in op.assign_task(-1)
    assert op.action_log == []  # a rejected call changes nothing


def test_scripted_episode_scores_and_replays_exactly():
    op = WarehouseOperator("StandardTight", seed=21)
    op.reset()
    for _ in range(10):
        op.assign_task(nearest_by_text(op))
    op.defer_task()
    op.advance_time(2.0, "round_robin")
    for _ in range(5):
        if op.done:
            break
        op.assign_task(nearest_by_text(op))
    res = op.result()
    assert op.done
    assert 0.0 <= res["reward"] <= 1.0
    assert res["decisions"] == len(res["action_log"])
    assert res["decisions_by_agent"] >= 10 and res["decisions_deferred"] == 1
    # The grader's view: re-run (scenario, seed, action log) from scratch.
    replayed = replay("StandardTight", 21, res["action_log"])
    assert replayed["service_level"] == res["service_level"] == res["reward"]
    assert replayed["on_time_rate"] == res["on_time_rate"]
    assert replayed["orders_completed"] == res["orders_completed"]


def test_finishing_with_a_heuristic_equals_the_pure_heuristic_run():
    op = WarehouseOperator("PeakTight", seed=1001, default_policy="round_robin")
    op.reset()
    op.finish()
    res = op.result()
    report = json.loads(run_baseline("round_robin", seed=1001, **scenario_kwargs("PeakTight")))
    assert res["orders_completed"] == report["orders_completed"]
    assert res["service_level_vs_reference"] == pytest.approx(0.0)


def test_advance_time_stops_after_the_requested_window():
    op = WarehouseOperator("StandardTight", seed=8)
    op.reset()
    msg = op.advance_time(1.0)
    assert "nearest_robot made" in msg
    t = float(re.search(r"Time (\d+)s", op.get_state()).group(1))
    assert t >= 60.0


def test_bad_inputs_are_reported_not_raised():
    op = WarehouseOperator("Quick", seed=0)
    op.reset()
    assert "Unknown policy" in op.advance_time(1.0, "teleport")
    assert "between" in op.advance_time(0)
    with pytest.raises(ValueError):
        WarehouseOperator(default_policy="teleport")
    with pytest.raises(ValueError):
        replay("Quick", 0, [["robot", 10_000]])


def test_deferring_everything_scores_zero():
    """Leaving work unserved cannot game the reward (orders past due count as misses)."""
    op = WarehouseOperator("StandardTight", seed=6)
    op.reset()
    while not op.done:
        op.defer_task()
    res = op.result()
    assert res["orders_completed"] == 0 and res["orders_open_overdue"] > 0
    assert res["reward"] == 0.0


def test_get_reward_finishes_the_shift():
    op = WarehouseOperator("Quick", seed=3)
    op.reset()
    r = op.get_reward()
    assert op.done and 0.0 <= r <= 1.0
    assert "The shift has ended" in op.get_state()
