"""The v0/v1 seed split: selection and training code never reads the benchmark seeds.

The split (documented in docs/baselines.md#seed-split):

- benchmark seeds 1000-1029: every reported v0/v1 number is measured on them
  (or on a prefix of them), and nothing is chosen, tuned or selected on them;
- selection seeds 2000-2009: the headroom sweep that chose the -v1 scenarios
  (headroom_sweep.py), and the stage-3 sweep that chose MixedFleetTight30s-v1;
- seed 3000: the single stage-3 feasibility probe (outside both sets);
- training: PPO runs seed the environment with their training seed (0-7) and
  then draw every later episode seed from ``numpy.random.default_rng(training
  seed)`` over [0, 2**63 - 1).

Research-v0 has its own split (selection 2000-2999, sealed 7000-7999), checked
in test_research.py.

These tests fail if the selection code schedules, or the committed selection
runs contain, a benchmark seed; if a selection module mentions one; if a
training script uses a benchmark seed for anything but evaluation; or if the
training episode-seed stream ever reaches a benchmark or selection seed.
"""

from __future__ import annotations

import ast
import csv
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

import waremax_gym  # noqa: F401  (registers the IDs)

PY = Path(__file__).resolve().parents[1]
RESULTS = PY / "results"

BENCHMARK_SEEDS = range(1000, 1030)
SELECTION_SEEDS = range(2000, 2010)
FEASIBILITY_SEED = 3000
TRAIN_BASE_SEEDS = range(0, 8)  # 0-2 everywhere; 0-7 for two Congested cells

# Modules that choose scenarios or policies. They must not mention a benchmark seed.
SELECTION_MODULES = ["headroom_sweep.py", "waremax_gym/scenarios.py"]
# Training scripts. A benchmark seed may appear only where it defines the
# evaluation seeds.
TRAINING_SCRIPTS = ["train_ppo.py", "train_ppo_v1.py", "experiments.py", "learning_curves.py"]


def _sweep():
    sys.path.insert(0, str(PY))
    import headroom_sweep

    return headroom_sweep


def test_selection_and_benchmark_seeds_are_disjoint():
    hs = _sweep()
    assert list(hs.SEEDS) == list(SELECTION_SEEDS)
    assert not set(hs.SEEDS) & set(BENCHMARK_SEEDS)
    assert FEASIBILITY_SEED not in BENCHMARK_SEEDS and FEASIBILITY_SEED not in SELECTION_SEEDS


@pytest.mark.parametrize("stage", ["v1", "hard"])
@pytest.mark.parametrize("phase", ["screen", "rollout"])
def test_sweep_schedules_only_selection_seeds(monkeypatch, stage, phase):
    """Run the sweep's job planner (no episode is simulated) and check every seed."""
    hs = _sweep()
    scheduled = []
    monkeypatch.setattr(hs, "run_jobs", lambda jobs, *a, **k: scheduled.extend(jobs))
    monkeypatch.setattr(sys, "argv", ["headroom_sweep.py", phase, "--stage", stage])
    hs.main()
    if phase == "screen":
        assert scheduled
    seeds = {seed for _cand, _policy, seed in scheduled}
    assert seeds <= set(SELECTION_SEEDS), seeds - set(SELECTION_SEEDS)


@pytest.mark.parametrize("name", ["headroom_sweep_v1.csv", "headroom_sweep_hard.csv"])
def test_committed_selection_runs_used_only_selection_seeds(name):
    with open(RESULTS / name, newline="") as f:
        seeds = {int(row["seed"]) for row in csv.DictReader(f)}
    assert seeds == set(SELECTION_SEEDS)


def _int_literals(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            yield node


@pytest.mark.parametrize("module", SELECTION_MODULES)
def test_selection_modules_never_mention_a_benchmark_seed(module):
    tree = ast.parse((PY / module).read_text())
    hits = [(n.lineno, n.value) for n in _int_literals(tree) if n.value in BENCHMARK_SEEDS]
    assert not hits, f"{module} mentions benchmark seeds at {hits}"


def _defines_eval_seeds(stmt) -> bool:
    """``eval_seeds = ...`` or ``add_argument("--first-eval-seed", ...)``."""
    if isinstance(stmt, ast.Assign):
        return all(isinstance(t, ast.Name) and t.id == "eval_seeds" for t in stmt.targets)
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        args = stmt.value.args
        return bool(args) and isinstance(args[0], ast.Constant) and args[0].value == "--first-eval-seed"
    return False


@pytest.mark.parametrize("script", TRAINING_SCRIPTS)
def test_training_scripts_use_benchmark_seeds_only_for_evaluation(script):
    tree = ast.parse((PY / script).read_text())
    parent = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    bad = []
    for n in _int_literals(tree):
        if n.value not in BENCHMARK_SEEDS:
            continue
        stmt = n
        while not isinstance(stmt, ast.stmt):
            stmt = parent[stmt]
        if not _defines_eval_seeds(stmt):
            bad.append((n.lineno, n.value))
    assert not bad, f"{script} uses benchmark seeds outside the evaluation seeds at {bad}"


def test_training_seed_stream_never_reaches_benchmark_or_selection_seeds():
    """PPO resets the env with its training seed, then resets it unseeded: the
    episode seeds are the training seed followed by draws from
    ``default_rng(training seed)``. Check that on a real env, then check the
    first 100,000 draws of every training seed's stream."""
    forbidden = set(BENCHMARK_SEEDS) | set(SELECTION_SEEDS) | {FEASIBILITY_SEED}
    for base in TRAIN_BASE_SEEDS:
        env = gym.make("Waremax/Quick-v0", base_seed=base).unwrapped
        _, info = env.reset(seed=base)
        got = [info["episode_seed"]] + [env.reset()[1]["episode_seed"] for _ in range(3)]
        env.close()
        stream = np.random.default_rng(base).integers(0, 2**63 - 1, size=100_000)
        assert got == [base, *(int(s) for s in stream[:3])]
        assert base not in forbidden
        assert not forbidden & {int(s) for s in stream}
