"""Derived numbers in the README and docs, recomputed from the committed result files.

The tables in docs/ are copied from generated summaries (results/*.md). The
numbers below are not in any generated table: they were computed from the raw
CSVs when the docs were written. Each test recomputes one group and is named
in CLAIMS.md. No simulation is run.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path

import pytest

from waremax_gym.stats import mean_ci, t_two_sided_p

RESULTS = Path(__file__).resolve().parents[1] / "results"


def rows(name):
    with open(RESULTS / name, newline="") as f:
        return list(csv.DictReader(f))


def per_seed(rs, column, **match):
    return {int(r["seed"]): float(r[column]) for r in rs if all(r[k] == v for k, v in match.items())}


def fmt(m, h):
    return f"{m:+.1f} ± {h:.1f}"


def paired(a: dict, b: dict):
    d = [a[s] - b[s] for s in sorted(a)]
    return mean_ci(d)


# -- v0 (baselines_v0.csv) ---------------------------------------------------------------


@pytest.mark.parametrize("scenario,expected", [
    ("StandardModerate", "+0.5 ± 1.0"),
    ("StandardTight", "+0.3 ± 1.4"),
    ("PeakTight", "+0.1 ± 0.2"),
    ("Congested", "-0.1 ± 4.8"),
])
def test_v0_masked_random_minus_round_robin(scenario, expected):
    v0 = rows("baselines_v0.csv")
    got = paired(per_seed(v0, "service_level_pct", scenario=scenario, policy="random_masked"),
                 per_seed(v0, "service_level_pct", scenario=scenario, policy="round_robin"))
    assert fmt(*got) == expected


def test_v0_details():
    v0 = rows("baselines_v0.csv")
    # On StandardTight, masked-random completes the same orders, late and overdue as
    # round-robin on 25 of 30 seeds.
    cols = ["orders_completed", "orders_late", "orders_open_overdue"]
    rnd = {r["seed"]: r for r in v0 if r["scenario"] == "StandardTight" and r["policy"] == "random_masked"}
    rr = {r["seed"]: r for r in v0 if r["scenario"] == "StandardTight" and r["policy"] == "round_robin"}
    assert sum(all(rnd[s][c] == rr[s][c] for c in cols) for s in rnd) == 25
    # nearest-robot is worse than round-robin on PeakTight: -3.0 ± 1.4.
    got = paired(per_seed(v0, "service_level_pct", scenario="PeakTight", policy="nearest_robot"),
                 per_seed(v0, "service_level_pct", scenario="PeakTight", policy="round_robin"))
    assert fmt(*got) == "-3.0 ± 1.4"
    # Episode sizes (headroom.md): about 16 orders and 61-70 decisions on StandardModerate and
    # StandardTight (round-robin and masked-random); about 3,400-3,600 on Congested.
    def mean(col, **m):
        return statistics.fmean(float(r[col]) for r in v0 if all(r[k] == v for k, v in m.items()))
    for sc in ("StandardModerate", "StandardTight"):
        assert round(mean("decisions", scenario=sc, policy="round_robin")) == 61
        assert round(mean("decisions", scenario=sc, policy="random_masked")) == 70
        orders = statistics.fmean(float(r["orders_completed"]) + float(r["orders_open_overdue"])
                                  for r in v0 if r["scenario"] == sc and r["policy"] == "round_robin")
        assert round(orders) == 16
    for p in ("round_robin", "random_masked"):
        assert 3400 <= mean("decisions", scenario="Congested", policy=p) <= 3600


@pytest.mark.parametrize("scenario,expected", [
    ("StandardModerate", "100.0 ± 0.0"),
    ("StandardTight", "97.4 ± 3.6"),
    ("PeakTight", "100.0 ± 0.0"),
    ("Congested", "67.7 ± 23.6"),
])
def test_v0_masked_random_on_the_ppo_eval_seeds(scenario, expected):
    xs = per_seed(rows("baselines_v0.csv"), "on_time_pct", scenario=scenario, policy="random_masked")
    m, h = mean_ci([xs[s] for s in range(1000, 1008)])
    assert f"{m:.1f} ± {h:.1f}" == expected


def test_v0_ppo_controllability_welch():
    """Congested: attribution 56.0% vs attribution_full 51.6%, Welch t = 1.45, p ≈ 0.17."""
    runs = rows("runs.csv")

    def cell(mode):
        return [float(r["on_time_pct_mean"]) for r in runs
                if r["scenario"] == "congested" and r["reward_mode"] == mode and r["arch"] == "candidate"]

    a, b = cell("attribution"), cell("attribution_full")
    assert len(a) == len(b) == 8
    va, vb = statistics.variance(a) / len(a), statistics.variance(b) / len(b)
    t = (statistics.fmean(a) - statistics.fmean(b)) / math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    assert (round(statistics.fmean(a), 1), round(statistics.fmean(b), 1)) == (56.0, 51.6)
    assert round(t, 2) == 1.45
    assert round(t_two_sided_p(t, df), 2) == 0.17


def test_v0_rollout_choice_on_congested():
    """Under the rollout policies about 100 of 3,000-3,300 decisions (3%) had a choice."""
    hs = [r for r in rows("headroom_sweep_v1.csv")
          if r["candidate"] == "v0-Congested" and r["policy"].startswith("rollout:")]
    for p in {r["policy"] for r in hs}:
        rd = statistics.fmean(float(r["rollout_decisions"]) for r in hs if r["policy"] == p)
        dec = statistics.fmean(float(r["decisions"]) for r in hs if r["policy"] == p)
        assert 90 <= rd <= 110 and 0.025 <= rd / dec <= 0.04


# -- v1 (baselines_v1*.csv, headroom_sweep_v1.csv) ---------------------------------------


def test_v1_episode_cost_and_size():
    v1 = rows("baselines_v1.csv")

    def mean(col, **m):
        return statistics.fmean(float(r[col]) for r in v1 if all(r[k] == v for k, v in m.items()))

    # An auction episode takes 4-11 s on average (shared, loaded machine).
    walls = [mean("wall_s", scenario=sc, policy="auction")
             for sc in ("MixedFleetUrgent", "MixedFleetTight", "MixedFleetTightPeak")]
    assert round(min(walls)) == 4 and round(max(walls)) == 11
    # The slowest causal-rollout MixedFleetTightPeak episode took 4,172 s.
    slow = max(float(r["wall_s"]) for r in v1
               if r["scenario"] == "MixedFleetTightPeak" and r["policy"] == "rollout:auction:4:300:8")
    assert round(slow) == 4172
    # 50,000 steps are roughly 50 MixedFleetTight episodes; near-random MixedFleetTightPeak
    # episodes have about 9,000 decisions.
    assert 750 <= mean("decisions", scenario="MixedFleetTight", policy="random_masked") <= 1150
    assert 750 <= mean("decisions", scenario="MixedFleetTight", policy="auction") <= 1150
    assert 8500 <= mean("decisions", scenario="MixedFleetTightPeak", policy="random_masked") <= 9500
    # The rollout rows of both v1 CSVs took 12.5 hours of single-process wall time.
    rollout_s = sum(float(r["wall_s"]) for name in ("baselines_v1.csv", "baselines_v1_hard.csv")
                    for r in rows(name) if r["policy"].startswith("rollout:"))
    assert round(rollout_s / 3600, 1) == 12.5


def test_v1_hard_shares_tight_trajectories():
    """MixedFleetTight30s-v1: heuristics and masked-random produce the same trajectories as on
    MixedFleetTight-v1 (same decisions, completions and cycle times); only the scores differ."""
    tight = {(r["policy"], r["seed"]): r for r in rows("baselines_v1.csv") if r["scenario"] == "MixedFleetTight"}
    hard = [r for r in rows("baselines_v1_hard.csv") if not r["policy"].startswith("rollout")]
    assert len(hard) == 6 * 30
    for r in hard:
        t = tight[(r["policy"], r["seed"])]
        for c in ("decisions", "orders_completed", "avg_cycle_time_s", "throughput_per_hour"):
            assert r[c] == t[c], (r["policy"], r["seed"], c)


def test_sweep_abandoned_overloaded_screen():
    """22 screened episodes of the abandoned high-load candidates, 3,000-43,000 decisions each."""
    ab = [r for r in rows("headroom_sweep_v1.csv") if r["candidate"].endswith(("-r15", "-r18"))]
    dec = [float(r["decisions"]) for r in ab]
    assert len(ab) == 22 and 3000 <= min(dec) and max(dec) <= 43000


# -- LLM floor (llm_v1.*) ----------------------------------------------------------------


def test_llm_floor_numbers():
    llm_rows = rows("llm_v1.csv")
    q = [r for r in llm_rows if r["agent"] == "Qwen2.5-3B-Instruct (Q4_K_M)"]
    assert len(q) == 20
    assert sum(int(r["calls"]) for r in q) == 240 and sum(int(r["valid"]) for r in q) == 238
    assert sum(int(r["no_call"]) for r in q) == 1 and sum(int(r["rejected"]) for r in q) == 1
    assert all(r["stopped_by"] == "decisions" for r in q) and sum(int(r["agent_deferred"]) for r in q) == 0
    multi = sum(int(r["multi_choice_assignments"]) for r in q)
    fastest = sum(round(float(r["fastest_pct"]) / 100 * int(r["multi_choice_assignments"])) for r in q)
    assert (fastest, multi) == (41, 200)
    rank = {a: statistics.fmean(float(r["eta_rank"]) for r in llm_rows if r["agent"] == a)
            for a in {r["agent"] for r in llm_rows}}
    assert round(rank["Qwen2.5-3B-Instruct (Q4_K_M)"], 2) == 0.22
    assert round(rank["random (scripted)"], 2) == 0.43 and rank["nearest (scripted)"] == 0.0
    assert sum(int(r["prompt_tokens"]) for r in q) == 508_575
    assert sum(int(r["completion_tokens"]) for r in q) == 5_155
    assert round(statistics.fmean(float(r["wall_s"]) for r in q) / 60, 1) == 23.5
    # Tight seed 1000: 5,544 decisions and 24.8%; without it, Δ vs random prefix -0.7 ± 3.6.
    t1000 = next(r for r in q if r["scenario"] == "MixedFleetTight" and r["seed"] == "1000")
    assert t1000["total_decisions"] == "5544" and round(float(t1000["service_level_pct"]), 1) == 24.8
    llm_sl = per_seed(q, "service_level_pct", scenario="MixedFleetTight")
    rnd_sl = per_seed(llm_rows, "service_level_pct", scenario="MixedFleetTight", agent="random (scripted)")
    del llm_sl[1000]
    assert fmt(*paired(llm_sl, rnd_sl)) == "-0.7 ± 3.6"
    # It gave robot 26 four tasks in a row on Tight seed 1000.
    with open(RESULTS / "llm_v1.jsonl") as f:
        logs = [json.loads(line) for line in f]
    log = next(e for e in logs if e["agent"].startswith("Qwen") and e["scenario"] == "MixedFleetTight"
               and e["seed"] == 1000)["action_log"]
    robots = [a[1] for a in log if a[0] == "robot"]
    assert any(robots[i:i + 4] == [26] * 4 for i in range(len(robots) - 3))


@pytest.mark.parametrize("label,expected", [
    ("random prefix, 30 decisions", "+4.7 ± 6.9"),
    ("random prefix, 100 decisions", "-5.0 ± 8.7"),
])
def test_llm_longer_random_prefix(label, expected):
    rs = [r for r in rows("llm_v1_prefix_check.csv") if r["agent"] == label]
    assert len(rs) == 10
    d = [float(r["service_level_pct"]) - float(r["fallback_full_service_level_pct"]) for r in rs]
    assert fmt(*mean_ci(d)) == expected


# -- Research-v0, held-out split (research_v0_heldout.csv vs research_v0.csv) -------------


def _research(name, agent):
    return {int(r["episode_seed"]): r for r in rows(name) if r["agent"] == agent}


def test_research_heldout_vs_sealed():
    from waremax_gym.stats import paired_test

    def rew(name, agent):
        d = _research(name, agent)
        return [float(d[e]["reward"]) for e in sorted(d)]
    # The careful scientist's paired drop from the sealed to the held-out split.
    t = paired_test(rew("research_v0.csv", "careful"), rew("research_v0_heldout.csv", "careful"))
    assert (f"{t['mean']:+.3f} ± {t['ci']:.3f}", round(t["p"], 2)) == ("+0.128 ± 0.235", 0.28)
    assert (t["wins"], t["ties"], t["losses"]) == (9, 16, 5)
    sealed, held = _research("research_v0.csv", "careful"), _research("research_v0_heldout.csv",
                                                                       "careful")
    # least_busy - round_robin (question 9): -36 to -39 sealed, -31 to -36 held-out.
    q9 = [e for e in sealed if sealed[e]["question"] == "9"]
    assert sorted(round(float(sealed[e]["sealed_mean"])) for e in q9) == [-39, -38, -36]
    assert sorted(round(float(held[e]["sealed_mean"])) for e in q9) == [-36, -33, -31]
    assert round(-float(sealed[9]["ci_high"]), 2) == 34.36 and held[9]["verdict"] == "refuted"
    # Questions 5 and 8 change sign, all within 1.1 points.
    small = [e for e in sealed if sealed[e]["question"] in ("5", "8")]
    flips = [e for e in small
             if float(sealed[e]["sealed_mean"]) * float(held[e]["sealed_mean"]) < 0]
    assert len(flips) == 5 and all(abs(float(r[e]["sealed_mean"])) < 1.1
                                   for e in flips for r in (sealed, held))


# -- Research-v0, the LLM agent (llm_research_v0.csv / .jsonl) ------------------------------


def test_llm_research_details():
    rs = rows("llm_research_v0.csv")
    shown = [r for r in rs if r["evidence"] == "shown"]
    hidden = [r for r in rs if r["evidence"] == "withheld"]
    assert len(shown) == len(hidden) == 30
    better = [r for r in shown if r["direction"] == "better"]
    assert len(better) == 20 and sum(float(r["ci_low"]) == 0 for r in better) == 18
    assert sum(r["verdict"] == "refuted" for r in better) == 19
    assert sum(r["direction"] == "inconclusive" for r in shown) == 8
    assert sum(r["direction"] == "inconclusive" for r in hidden) == 3
    assert sum(r["direction"] == "better" for r in hidden) == 27
    subjects = [r["subject"] for r in shown if r["kind"] == "search"]
    assert (len(subjects), subjects.count("least_busy"), subjects.count("nearest_robot")) == (15, 7, 6)
    assert sum(int(r["rejected"]) for r in shown) == 136
    rejected_analyze = 0
    with open(RESULTS / "llm_research_v0.jsonl") as f:
        for line in f:
            ep = json.loads(line)
            if ep["evidence"] == "shown":
                rejected_analyze += sum(c["tool"] == "analyze" and c["result"].startswith("Need both")
                                        for c in ep["calls"])
    assert rejected_analyze == 129
    assert 155 < statistics.fmean(float(r["wall_s"]) for r in rs) < 165  # "about 160 s"


def test_v1_ppo_retrain_against_committed():
    """A18, B6b: the re-trained v1 PPO rows against the committed ones."""
    from waremax_gym.stats import paired_test

    key = ("scenario", "train_seed", "eval_seed")
    old = {tuple(r[k] for k in key): r for r in rows("ppo_v1.csv")}
    new = {tuple(r[k] for k in key): r for r in rows("ppo_v1_retrain.csv")}
    assert old.keys() == new.keys() and len(old) == 180
    cols = [c for c in rows("ppo_v1.csv")[0] if c != "train_wall_s"]
    differ = {k[:2] for k in old if any(old[k][c] != new[k][c] for c in cols)}
    assert differ == {("MixedFleetTightPeak", "0")}
    assert sum(k[:2] in differ for k in old) == 30

    def sl(table, sc, ts):
        return [float(table[(sc, ts, str(s))]["service_level_pct"]) for s in range(1000, 1030)]

    a, b = sl(old, "MixedFleetTightPeak", "0"), sl(new, "MixedFleetTightPeak", "0")
    assert f"{mean_ci(a)[0]:.1f} ± {mean_ci(a)[1]:.1f}" == "32.8 ± 7.8"
    assert f"{mean_ci(b)[0]:.1f} ± {mean_ci(b)[1]:.1f}" == "30.3 ± 7.9"
    t = paired_test(b, a)
    assert (f"{t['mean']:+.1f} ± {t['ci']:.1f}", f"{t['p']:.2f}") == ("-2.5 ± 4.9", "0.32")
    assert (t["wins"], t["losses"]) == (10, 20)
    seed_mean = [statistics.fmean(v) for v in zip(*(sl(new, "MixedFleetTightPeak", ts)
                                                     for ts in "012"))]
    assert f"{mean_ci(seed_mean)[0]:.1f} ± {mean_ci(seed_mean)[1]:.1f}" == "33.9 ± 7.1"


def test_v1_rerun_matches_committed():
    """A19 and X2: the 2026-12-22 re-run of both v1 commands, rollouts included."""
    rollout_wall = {}
    ms_per_decision = {}
    longest = {}
    for name in ("baselines_v1.csv", "baselines_v1_hard.csv"):
        old, new = rows(name), rows(f"reproduction_2026-12-22/{name}")
        assert len(old) == len(new) > 0

        def strip(r):
            return {k: v for k, v in r.items() if k != "wall_s"}

        assert [strip(r) for r in old] == [strip(r) for r in new]
        for tag, table in (("committed", old), ("rerun", new)):
            ro = [r for r in table if r["policy"].startswith("rollout")]
            rollout_wall[tag] = rollout_wall.get(tag, 0.0) + sum(float(r["wall_s"]) for r in ro)
            longest[tag] = max(longest.get(tag, 0.0), *(float(r["wall_s"]) for r in ro))
            for key in {(r["scenario"], r["policy"]) for r in ro}:
                sel = [r for r in ro if (r["scenario"], r["policy"]) == key]
                ms = 1000 * sum(float(r["wall_s"]) for r in sel) / sum(
                    int(r["rollout_decisions"]) for r in sel)
                ms_per_decision.setdefault(tag, []).append(round(ms))
    assert len(rows("reproduction_2026-12-22/baselines_v1.csv")) + len(
        rows("reproduction_2026-12-22/baselines_v1_hard.csv")) == 960
    assert round(rollout_wall["committed"]) == 45014 and round(rollout_wall["committed"] / 3600, 1) == 12.5
    assert round(rollout_wall["rerun"]) == 17535 and round(rollout_wall["rerun"] / 3600, 1) == 4.9
    assert (min(ms_per_decision["committed"]), max(ms_per_decision["committed"])) == (63, 813)
    assert (min(ms_per_decision["rerun"]), max(ms_per_decision["rerun"])) == (23, 296)
    assert round(longest["rerun"]) == 1632 and round(longest["committed"]) == 4172
