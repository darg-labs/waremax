"""Tests for Waremax/Research-v0: the contract, the reward table and the sealed seed split."""

from __future__ import annotations

import ast
import inspect
import json
import math
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import waremax_gym
from waremax_gym import research as R
from waremax_gym import research_env as RE

SMALL = dict(budget=6, n_sealed=3)


@pytest.fixture
def audit(monkeypatch):
    """Record every simulated (policy, scenario, seed) and every sealed-seed draw."""
    log = {"sim": [], "sealed_draws": 0}
    real_sim, real_sealed = R._simulate, R.sealed_seeds

    def sim(policy, scenario, seed):
        log["sim"].append((policy.label, scenario, int(seed)))
        return real_sim(policy, scenario, seed)

    def sealed(*a, **k):
        log["sealed_draws"] += 1
        return real_sealed(*a, **k)

    monkeypatch.setattr(R, "_simulate", sim)
    monkeypatch.setattr(R, "sealed_seeds", sealed)
    return log


# -- seed split --------------------------------------------------------------------------


def test_seed_ranges_are_disjoint():
    sel, sealed, bench = set(R.SELECTION_SEEDS), set(R.SEALED_SEEDS), set(range(1000, 1030))
    assert not sel & sealed and not sel & bench and not sealed & bench
    s = R.sealed_seeds(5)
    assert len(s) == len(set(s)) == R.N_SEALED and set(s) <= sealed
    assert R.sealed_seeds(5) == s and R.sealed_seeds(6) != s


def test_experiments_never_touch_sealed_seeds(audit):
    s = R.ResearchSession(3, **SMALL)
    for seed in (R.SEALED_SEEDS.start, R.SEALED_SEEDS.stop - 1, 1000, 1999, 3000, -1, "7001",
                 2000.5, True, None):
        text = s.run_experiment("auction", "", seed)
        assert "Budget left" not in text, text
    assert audit["sim"] == [] and s.used == 0
    for seed in (2000, 2001, 2999):
        s.run_experiment("score(travel=1)", "", seed)
        s.run_experiment("auction", "MixedFleetUrgent", seed)
    s.get_results()
    s.analyze("score(travel=1)", "auction")
    assert audit["sealed_draws"] == 0
    assert audit["sim"] and all(seed in R.SELECTION_SEEDS for _, _, seed in audit["sim"])
    before = len(audit["sim"])
    s.submit("inconclusive", policy="score(travel=1)")
    assert audit["sealed_draws"] == 1
    after = {seed for _, _, seed in audit["sim"][before:]}
    assert after == set(R.sealed_seeds(3, SMALL["n_sealed"]))
    assert s.run_experiment("auction", "", 2002).startswith("The episode is over")


def test_gym_actions_only_reach_selection_seeds(audit):
    env = RE.ResearchEnv(**SMALL)
    env.reset(seed=1)
    env.action_space.seed(0)
    for _ in range(SMALL["budget"] + 2):
        a = env.action_space.sample()
        a["op"] = 0
        env.step(a)
    assert audit["sealed_draws"] == 0
    assert all(seed in R.SELECTION_SEEDS for _, _, seed in audit["sim"])


def test_only_the_verifier_draws_sealed_seeds():
    """Static check: SEALED_SEEDS is read only by sealed_seeds(), and sealed_seeds()
    is called only by ResearchSession._verify. The Gymnasium wrapper uses neither."""
    tree = ast.parse(inspect.getsource(R))
    readers, callers = set(), set()
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for node in ast.walk(fn):
            if isinstance(node, ast.Name) and node.id == "SEALED_SEEDS":
                readers.add(fn.name)
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == "sealed_seeds"):
                callers.add(fn.name)
    assert readers == {"sealed_seeds"}
    assert callers == {"_verify"}
    env_src = inspect.getsource(RE)
    assert "SEALED_SEEDS" not in env_src and "sealed_seeds" not in env_src


# -- held-out split ------------------------------------------------------------------------


def test_heldout_seeds_and_variants_are_separate():
    sel, sealed, held = set(R.SELECTION_SEEDS), set(R.SEALED_SEEDS), set(R.HELDOUT_SEEDS)
    assert not held & sel and not held & sealed and not held & set(range(1000, 1030))
    s = R.heldout_seeds(5)
    assert len(s) == len(set(s)) == R.N_SEALED and set(s) <= held
    assert set(R.HELDOUT_SCENARIOS) == set(R.RESEARCH_SCENARIOS)
    variants = set(R.HELDOUT_SCENARIOS.values())
    assert variants == set(R._HELDOUT_KWARGS)
    # Not a research scenario, not a registered scenario, not a Gymnasium ID.
    assert not variants & set(R.RESEARCH_SCENARIOS)
    assert not variants & set(waremax_gym.SCENARIOS) and not variants & set(waremax_gym.SCENARIOS_V1)
    assert not any(v in eid for v in variants for eid in gym.registry)
    # A different layout and demand regime from every scenario an experiment can run.
    for kw in R._HELDOUT_KWARGS.values():
        for name in R.RESEARCH_SCENARIOS:
            base = waremax_gym.scenario_kwargs(name)
            assert kw["preset"] != base["preset"] and kw["order_rate"] != base["order_rate"]


def test_experiments_never_touch_the_heldout_family(audit):
    s = R.ResearchSession(0, split="heldout", **SMALL)
    assert "Held-out check" in s.get_question()
    for scenario in (*R.HELDOUT_SCENARIOS.values(), "Waremax/HeldoutTight-v1"):
        assert s.run_experiment("auction", scenario, 2000).startswith("Unknown scenario")
    for seed in (R.HELDOUT_SEEDS.start, R.HELDOUT_SEEDS.stop - 1):
        assert "Budget left" not in s.run_experiment("auction", "", seed)
    assert audit["sim"] == [] and s.used == 0
    for scenario in R.RESEARCH_SCENARIOS:
        s.run_experiment("auction", scenario, 2000)
    s.run_experiment("score(travel=1)", "", 2000)
    s.run_experiment("score(travel=1)", "", 2001)
    s.run_experiment("auction", "", 2001)
    s.analyze("score(travel=1)", "auction")
    assert all(sc in R.RESEARCH_SCENARIOS and seed in R.SELECTION_SEEDS
               for _, sc, seed in audit["sim"])
    before = len(audit["sim"])
    s.submit("inconclusive", policy="score(travel=1)")
    verified = audit["sim"][before:]
    assert {sc for _, sc, _ in verified} == {R.HELDOUT_SCENARIOS[s.question.scenario]}
    assert {seed for _, _, seed in verified} == set(R.heldout_seeds(0, SMALL["n_sealed"]))
    assert audit["sealed_draws"] == 0
    res = s.result()
    assert res["split"] == "heldout" and res["verified_on"] == "HeldoutTight"
    assert "Held-out (HeldoutTight) verification" in s._verdict_text()


def test_default_split_never_touches_the_heldout_family(audit):
    s = R.ResearchSession(0, **SMALL)
    assert "Held-out" not in s.get_question()
    s.submit("inconclusive", policy="score(travel=1)")
    assert all(sc == "MixedFleetTight" and seed in R.SEALED_SEEDS for _, sc, seed in audit["sim"])
    assert s.result()["split"] == "sealed" and s.result()["verified_on"] == "MixedFleetTight"


def test_only_the_verifier_reads_the_heldout_family():
    """Static check: the held-out variants, their settings and seeds are read by one
    accessor each, the accessors are called only by ResearchSession._verify, and no
    selection code (the Gymnasium wrapper, the scenario sweep, the LLM harness, or
    any non-oracle scripted agent) refers to them."""
    tree = ast.parse(inspect.getsource(R))
    readers = {"HELDOUT_SCENARIOS": set(), "HELDOUT_SEEDS": set(), "_HELDOUT_KWARGS": set()}
    callers = {"heldout_seeds": set(), "heldout_scenario": set()}
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for node in ast.walk(fn):
            if isinstance(node, ast.Name) and node.id in readers:
                readers[node.id].add(fn.name)
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id in callers):
                callers[node.func.id].add(fn.name)
    assert readers == {"HELDOUT_SCENARIOS": {"heldout_scenario"},
                       "HELDOUT_SEEDS": {"heldout_seeds"},
                       "_HELDOUT_KWARGS": {"_simulate_cached"}}
    assert callers == {"heldout_seeds": {"_verify"}, "heldout_scenario": {"_verify"}}
    tokens = ("HELDOUT_SCENARIOS", "HELDOUT_SEEDS", "_HELDOUT_KWARGS", "heldout_seeds",
              "heldout_scenario", *R.HELDOUT_SCENARIOS.values())
    env_src = inspect.getsource(RE)
    assert not any(t in env_src for t in tokens)
    py = Path(R.__file__).resolve().parents[1]
    selection = [py / "headroom_sweep.py", py / "waremax_gym" / "scenarios.py"]
    harness = py.parents[2] / "integrations" / "llm_baseline" / "waremax_llm_research.py"
    if harness.exists():  # a source checkout
        selection.append(harness)
    for path in selection:
        src = path.read_text()
        assert not any(t in src for t in tokens), path
    # In the scripted baselines only the privileged oracle reads the held-out family.
    bl = ast.parse((py / "research_baselines.py").read_text())
    users = set()
    for fn in ast.walk(bl):
        if isinstance(fn, ast.FunctionDef):
            for node in ast.walk(fn):
                if isinstance(node, ast.Attribute) and node.attr.startswith(
                        ("heldout_", "HELDOUT", "_HELDOUT")):
                    users.add(fn.name)
    assert users == {"agent_oracle", "main"}


def test_heldout_gym_id():
    assert RE.RESEARCH_HELDOUT_ENV_ID == "Waremax/ResearchHeldout-v0" in gym.registry
    env = gym.make("Waremax/ResearchHeldout-v0", **SMALL)
    obs, _ = env.reset(seed=2)
    assert env.unwrapped.session.split == "heldout" and "Held-out check" in obs["text"]
    with pytest.raises(ValueError):
        R.ResearchSession(0, split="test")


# -- policies ------------------------------------------------------------------------------


def test_policy_forms_agree():
    a = R.parse_policy("score(travel=1, workload=1)")
    b = R.parse_policy({"travel": 1, "workload": 1.0})
    c = R.parse_policy(json.dumps({"workload": 1, "travel": 1, "speed": -0.0}))
    assert a == b == c and a.label == "score(travel=1, workload=1)"
    assert R.parse_policy(a.label) == a and R.parse_policy(a.as_dict()) == a
    assert R.parse_policy("auction") == R.parse_policy({"heuristic": "auction"})
    for bad in ("teleport", {"heuristic": "x"}, {"travel": "fast"}, {"tavel": 1},
                {"travel": math.inf}, {"travel": 1e9}, "score(travel)", 7):
        with pytest.raises(ValueError):
            R.parse_policy(bad)


def test_score_rule_is_deterministic_and_named_policies_match_the_benchmark():
    p = R.parse_policy("score(travel=1, urgency=5)")
    a = R._simulate_cached.__wrapped__(p, "MixedFleetTight", 2000)
    b = R._simulate_cached.__wrapped__(p, "MixedFleetTight", 2000)
    assert a == b
    auction = dict(R._simulate_cached.__wrapped__(R.parse_policy("auction"),
                                                  "MixedFleetTight", 2000))
    report = json.loads(waremax_gym.run_baseline(
        "auction", seed=2000, **waremax_gym.scenario_kwargs("MixedFleetTight")))
    assert auction["orders_completed"] == report["orders_completed"]


def test_candidate_queue_length_is_always_zero():
    """Why queue length is not a weight: candidates are idle, so their queue is empty."""
    for scenario in R.RESEARCH_SCENARIOS:
        env = waremax_gym.WaremaxAllocEnv(reward_mode="sparse", observation_version=1,
                                          **waremax_gym.scenario_kwargs(scenario))
        obs, _ = env.reset(seed=2000)
        done, n = False, 0
        while not done:
            cands = env.decision_context()["candidates"]
            assert all(c["queue_len"] == 0 for c in cands)
            obs, _, done, _, _ = env.step(R._score_action(env, obs, (1.0, 0, 0, 0, 0)))
            n += 1
        assert n > 100


# -- claims and the reward table --------------------------------------------------------------


def _diffs(mean, spread=0.1, n=30):
    return [mean + spread * (1 if i % 2 else -1) for i in range(n)]


@pytest.mark.parametrize("kind", ["search", "compare"])
def test_reward_table(kind):
    d = _diffs(3.0)  # mean 3, 95% interval about [2.96, 3.04]
    judge = lambda *c: R.judge(R.make_claim(*c), d, kind)  # noqa: E731
    assert judge("better", 2.0, 5.0)["verdict"] == "confirmed"
    assert judge("better", 2.0, 5.0)["claim_reward"] == R.BONUS
    assert judge("better", 4.0, 6.0)["verdict"] == "refuted"
    assert judge("better", 4.0, 6.0)["claim_reward"] == -R.PENALTY
    assert judge("better", 2.99, 4.0)["verdict"] == "unconfirmed"  # m >= b > L
    assert judge("better", 2.99, 4.0)["claim_reward"] == 0.0
    assert judge("worse", -5.0, 0.0)["verdict"] == "refuted"
    assert judge("inconclusive")["verdict"] == "inconclusive"
    assert judge("inconclusive")["claim_reward"] == 0.0
    neg = [-x for x in d]
    w = R.judge(R.make_claim("worse", -6.0, -2.0), neg, kind)
    assert w["verdict"] == "confirmed"
    # A confirmed 'worse' claim about one's own submission earns nothing.
    assert w["claim_reward"] == (R.BONUS if kind == "compare" else 0.0)
    assert R.PENALTY > R.BONUS


def test_identical_policies_cannot_be_claimed_better():
    zeros = [0.0] * 10
    assert R.judge(R.make_claim("better", 0.0), zeros, "search")["verdict"] == "unconfirmed"
    assert R.judge(R.make_claim("better", 0.5), zeros, "search")["verdict"] == "refuted"


def test_effect_term_is_clipped():
    assert R.effect_reward(3.0) == pytest.approx(0.3)
    assert R.effect_reward(-40.0) == -1.0 and R.effect_reward(40.0) == 1.0


def test_malformed_claims_are_rejected_without_ending_the_episode():
    for args in (("maybe",), ("better", -1.0, 2.0), ("worse", -2.0, 1.0), ("better", 3.0, 1.0),
                 ("better", 1.0, 2.0, 5.0), ("better", "x")):
        with pytest.raises(ValueError):
            R.make_claim(*args)
    s = R.ResearchSession(0, **SMALL)
    assert s.submit("better", -1, 2, policy="auction").startswith("Invalid claim")
    assert s.submit("better", 1, 2).startswith("Invalid submission")
    assert not s.done


def test_budget_and_free_repeats():
    s = R.ResearchSession(0, budget=2, n_sealed=3)
    s.run_experiment("auction", "", 2000)
    assert "no budget used" in s.run_experiment("auction", "", 2000)
    s.run_experiment("score(travel=1)", "", 2000)
    assert s.budget_left == 0
    assert "used up" in s.run_experiment("auction", "", 2001)
    assert len(s.log) == 2


def test_no_submission_scores_as_the_reference_with_no_claim():
    s = R.ResearchSession(0, **SMALL)
    res = s.result()
    assert res["direction"] == "none" and res["reward"] == 0.0 and res["sealed_mean"] == 0.0


def test_session_end_to_end_text():
    s = R.ResearchSession(5, **SMALL)  # question 5: a comparison
    assert s.question.kind == "compare"
    assert "Is policy A" in s.get_question() and "Scoring rule" in s.list_policies()
    s.run_experiment(s.question.a, "", 2000)
    s.run_experiment(s.question.b, "", 2000)
    s.run_experiment(s.question.a, "", 2001)
    s.run_experiment(s.question.b, "", 2001)
    assert "n=2 paired" in s.analyze(s.question.a, s.question.b)
    text = s.submit("inconclusive")
    assert "Sealed verification (3 seeds)" in text and s.done
    res = s.result()
    assert res["reward"] == res["claim_reward"] + res["effect_reward"] == 0.0


# -- Gymnasium -------------------------------------------------------------------------------


def test_registered():
    assert RE.RESEARCH_ENV_ID == "Waremax/Research-v0" in gym.registry
    env = gym.make("Waremax/Research-v0")
    assert env.unwrapped.budget == R.DEFAULT_BUDGET and env.unwrapped.n_sealed == R.N_SEALED


def test_check_env():
    env = gym.make("Waremax/Research-v0", **SMALL)
    check_env(env.unwrapped, skip_render_check=True)


def _episode(env, seed, actions):
    obs, info = env.reset(seed=seed)
    trace = [(obs["text"], obs["kpis"].tolist(), int(obs["budget_left"][0]))]
    for a in actions:
        obs, r, term, trunc, info = env.step(a)
        trace.append((obs["text"], obs["kpis"].tolist(), r, term, trunc))
        if term or trunc:
            break
    return trace, info


def _actions(seed, n):
    space = RE.ResearchEnv(**SMALL).action_space
    space.seed(seed)
    acts = []
    for i in range(n):
        a = space.sample()
        a["op"] = 0
        acts.append(a)
    sub = space.sample()
    sub.update(op=1, direction=1, interval=np.array([0.0, 5.0], dtype=np.float32),
               policy_kind=1 + R.NAMED_POLICIES.index("auction"))
    return acts + [sub]


def test_gym_determinism():
    acts = _actions(11, 4)
    t1, i1 = _episode(RE.ResearchEnv(**SMALL), 7, acts)
    t2, i2 = _episode(RE.ResearchEnv(**SMALL), 7, acts)
    assert t1 == t2 and i1["result"] == i2["result"]
    assert t1[-1][3] is True  # the submission terminated the episode
    # Question 7 is a comparison: a 'better by >= 0' claim is judged on A - B.
    assert i1["result"]["question"] == 7


def test_gym_truncates_without_a_submission():
    env = RE.ResearchEnv(budget=1, n_sealed=3)
    env.reset(seed=0)
    a = env.action_space.sample()
    a.update(op=1, direction=1, interval=np.array([-3.0, 2.0], dtype=np.float32))
    for i in range(env.max_steps):
        obs, r, term, trunc, info = env.step(a)  # malformed claim: never accepted
        if trunc:
            break
    assert trunc and not term and r == 0.0 and info["result"]["direction"] == "none"
    assert i == env.max_steps - 1
