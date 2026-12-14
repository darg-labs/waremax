"""Baseline benchmark for the registered WareMax scenarios.

Runs every built-in heuristic dispatcher and a masked-random policy on each
benchmark scenario over a fixed set of held-out seeds, writes one CSV row per
(scenario, policy, seed) and a Markdown summary with mean +/- 95% CI
(Student t over seeds).

``--version 1`` benchmarks the ``-v1`` scenarios instead and adds the rollout
reference policies (clairvoyant and causal; see ``docs/headroom.md``), paired
t-tests of every policy against masked-random, and a headroom table. It writes
``baselines_v1.csv`` / ``baselines_v1.md``:

    PYTHONPATH=crates/waremax-gym/python python crates/waremax-gym/python/benchmark.py --version 1 --seeds 30 --jobs 16

``--scenarios`` restricts a v1 run to some scenarios and ``--out-name`` sets the
output file stem (the hard scenario is in ``baselines_v1_hard.{csv,md}``).

Every policy is driven through the RL environment (heuristics via
``step_heuristic``), so each row also records the episode return under the
registered default reward (``routed``). Delegating every decision to a
heuristic reproduces the pure-Rust heuristic run exactly; the script checks
this against ``run_baseline`` for the first seed of every (scenario, heuristic).

    PYTHONPATH=crates/waremax-gym/python python crates/waremax-gym/python/benchmark.py
    # options: --seeds 30 --first-seed 1000 --jobs 8 --out-dir crates/waremax-gym/python/results

``--check-committed`` additionally re-runs the heuristics on the eight seeds
(1000-1007) behind the committed PPO results in ``results/runs.csv`` and
compares the means, to show those numbers come from the same environment.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import statistics
import subprocess
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import waremax_gym
from waremax_gym import BENCHMARK_SCENARIOS, DEFAULT_REWARD_MODE, HEURISTICS, env_id
from waremax_gym import run_baseline, scenario_kwargs
from waremax_gym.evaluation import run_episode
from waremax_gym.scenarios import BENCHMARK_SCENARIOS_V1, ROLLOUT_POLICIES
from waremax_gym.stats import mean_ci as mean_ci_t
from waremax_gym.stats import paired_test

RESULTS_DIR = Path(__file__).parent / "results"
POLICIES = list(HEURISTICS) + ["random_masked"]
FIELDS = [
    "scenario", "env_id", "policy", "seed", "decisions", "return_routed",
    "on_time_pct", "service_level_pct", "p95_lateness_s", "throughput_per_hour", "orders_completed",
    "orders_late", "orders_open_overdue", "avg_cycle_time_s",
]
METRICS = ["on_time_pct", "service_level_pct", "p95_lateness_s", "throughput_per_hour", "return_routed"]

# Two-sided 95% Student-t critical values by degrees of freedom.
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
        9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
        16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074,
        23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045,
        30: 2.042, 40: 2.021, 60: 2.000, 120: 1.980}


def t95(df: int) -> float:
    if df in _T95:
        return _T95[df]
    return _T95[min((k for k in _T95 if k >= df), default=120)] if df < 120 else 1.96


def mean_ci(values: list[float]) -> tuple[float, float]:
    n = len(values)
    m = statistics.fmean(values)
    if n < 2:
        return m, 0.0
    return m, t95(n - 1) * statistics.stdev(values) / math.sqrt(n)


def run_one(scenario: str, policy: str, seed: int) -> dict:
    kw = scenario_kwargs(scenario)
    env = waremax_gym.WaremaxEnv(reward_mode=DEFAULT_REWARD_MODE, **kw)
    rng = np.random.default_rng(seed)
    *_, mask, _tf, info = env.reset(seed)
    done, ret, decisions = info["done"], 0.0, 0
    while not done:
        if policy == "random_masked":
            action = int(rng.choice(np.flatnonzero(mask)))
            *_, mask, _tf, r, done, info = env.step(action)
        else:
            *_, mask, _tf, r, done, info = env.step_heuristic(policy)
        ret += r
        decisions += 1
    return {
        "scenario": scenario,
        "env_id": env_id(scenario),
        "policy": policy,
        "seed": seed,
        "decisions": decisions,
        "return_routed": round(ret, 6),
        "on_time_pct": round(100.0 * info["on_time_rate"], 6),
        "service_level_pct": round(100.0 * info["service_level"], 6),
        "p95_lateness_s": round(info["p95_lateness_s"], 6),
        "throughput_per_hour": round(info["throughput_per_hour"], 6),
        "orders_completed": info["orders_completed"],
        "orders_late": info["orders_late"],
        "orders_open_overdue": info["orders_open_overdue"],
        "avg_cycle_time_s": round(info["avg_cycle_time_s"], 6),
    }


def run_cell(scenario: str, policy: str, seeds: list[int]) -> list[dict]:
    """All seeds of one (scenario, policy) cell; checks the first heuristic seed."""
    rows = []
    for i, seed in enumerate(seeds):
        row = run_one(scenario, policy, seed)
        if i == 0 and policy != "random_masked":
            check_against_run_baseline(scenario, policy, seed, row)
        rows.append(row)
    return rows


def committed_cell(scenario: str, policy: str, seeds: list[int]) -> float:
    vals = []
    for s in seeds:
        rep = json.loads(run_baseline(policy, seed=s, **scenario_kwargs(scenario)))
        vals.append(100.0 * (1.0 - rep["sla"]["sla_miss_rate"]))
    return statistics.fmean(vals)


def check_against_run_baseline(scenario: str, policy: str, seed: int, row: dict) -> None:
    report = json.loads(run_baseline(policy, seed=seed, **scenario_kwargs(scenario)))
    if report["orders_completed"] != row["orders_completed"]:
        raise SystemExit(
            f"{scenario}/{policy}/seed {seed}: env path completed {row['orders_completed']} "
            f"orders but run_baseline completed {report['orders_completed']}"
        )


def summarize(rows: list[dict], seeds: list[int]) -> str:
    out = []
    for scenario in BENCHMARK_SCENARIOS:
        out.append(f"\n### {env_id(scenario)}\n")
        out.append(
            "| policy | on-time % (completed) | service level % | p95 lateness (s) "
            "| throughput (orders/h) | return (routed) |"
        )
        out.append("|---|---|---|---|---|---|")
        for policy in POLICIES:
            sel = [r for r in rows if r["scenario"] == scenario and r["policy"] == policy]
            cells = []
            for m in METRICS:
                mu, ci = mean_ci([float(r[m]) for r in sel])
                cells.append(f"{mu:.1f} ± {ci:.1f}")
            out.append(f"| {policy} | " + " | ".join(cells) + " |")
    header = (
        f"Mean ± 95% CI (Student t) over n = {len(seeds)} seeds "
        f"({seeds[0]}–{seeds[-1]}) per cell."
    )
    return header + "\n" + "\n".join(out) + "\n"


def check_committed(pool, seeds=tuple(range(1000, 1008))) -> str:
    """Compare heuristic means on the committed eval seeds with results/runs.csv."""
    runs = RESULTS_DIR / "runs.csv"
    committed = {
        (r["scenario"], r["policy"]): r
        for r in csv.DictReader(open(runs))
        if r["policy"] != "ppo"
    }
    legacy = {v: k for k, v in waremax_gym.scenarios.LEGACY_NAMES.items()}
    lines = ["| scenario | heuristic | committed on-time % | re-run on-time % | match |",
             "|---|---|---|---|---|"]
    cells = [(scenario, policy) for scenario in BENCHMARK_SCENARIOS
             for policy in ("nearest_robot", "least_busy", "round_robin", "auction")]
    futures = [pool.submit(committed_cell, sc, po, list(seeds)) for sc, po in cells]
    for (scenario, policy), fut in zip(cells, futures):
        now = fut.result()
        old = float(committed[(legacy[scenario], policy)]["on_time_pct_mean"])
        lines.append(
            f"| {legacy[scenario]} | {policy} | {old:.2f} | {now:.2f} | "
            f"{'yes' if abs(now - old) < 0.01 else 'NO'} |"
        )
    return "\n".join(lines) + "\n"


# -- v1 ----------------------------------------------------------------------

FIELDS_V1 = [
    "scenario", "env_id", "policy", "seed", "decisions", "rollout_decisions", "wall_s",
    "return_routed", "on_time_pct", "service_level_pct", "p95_lateness_s",
    "throughput_per_hour", "orders_completed", "orders_late", "orders_open_overdue",
    "avg_cycle_time_s",
]
METRICS_V1 = ["service_level_pct", "on_time_pct", "p95_lateness_s", "throughput_per_hour"]


def policies_v1(scenario: str) -> list[str]:
    return ["random_masked", *HEURISTICS, *ROLLOUT_POLICIES[scenario].values()]


def label_v1(scenario: str, policy: str) -> str:
    for kind, spec in ROLLOUT_POLICIES[scenario].items():
        if policy == spec:
            return f"rollout ({kind}) `{spec}`"
    return policy


def run_cell_v1(scenario: str, policy: str, seeds: list[int]) -> list[dict]:
    kw = scenario_kwargs(scenario)
    rows = []
    for seed in seeds:
        row = run_episode(kw, policy, seed, reward_mode=DEFAULT_REWARD_MODE)
        rows.append({"scenario": scenario, "env_id": env_id(scenario), **row})
    return rows


def _sl(rows, scenario, policy):
    sel = sorted((r for r in rows if r["scenario"] == scenario and r["policy"] == policy),
                 key=lambda r: int(r["seed"]))
    return [float(r["service_level_pct"]) for r in sel]


def _pm(m, ci):
    return f"{m:.1f} ± {ci:.1f}"


def summarize_v1(rows: list[dict], seeds: list[int],
                 scenarios: tuple[str, ...] = BENCHMARK_SCENARIOS_V1) -> str:
    out = [
        f"Service level and other KPIs: mean ± 95% CI (Student t) over n = {len(seeds)} seeds "
        f"({seeds[0]}–{seeds[-1]}). Paired tests: per-seed difference in service level "
        "(percentage points) against masked-random on the same seeds; two-sided paired t-test. "
        "W/T/L = seeds where the policy is above / equal to / below masked-random.",
        "",
        "## Headroom",
        "",
        "Best heuristic = highest mean service level on these seeds. Gaps are paired "
        "differences in points (mean ± 95% CI).",
        "",
        "| scenario | masked-random | best heuristic | rollout (causal) | rollout (oracle) "
        "| best heuristic − random | causal − random | causal − best heuristic "
        "| oracle − best heuristic |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for sc in scenarios:
        rnd = _sl(rows, sc, "random_masked")
        best = max(HEURISTICS, key=lambda h: statistics.fmean(_sl(rows, sc, h)))
        bh = _sl(rows, sc, best)
        causal = _sl(rows, sc, ROLLOUT_POLICIES[sc]["causal"])
        oracle = _sl(rows, sc, ROLLOUT_POLICIES[sc]["oracle"])

        def gap(a, b):
            t = paired_test(a, b)
            return f"{t['mean']:+.1f} ± {t['ci']:.1f}"

        out.append(
            f"| {env_id(sc)} | {_pm(*mean_ci_t(rnd))} | {_pm(*mean_ci_t(bh))} ({best}) "
            f"| {_pm(*mean_ci_t(causal))} | {_pm(*mean_ci_t(oracle))} | {gap(bh, rnd)} "
            f"| {gap(causal, rnd)} | {gap(causal, bh)} | {gap(oracle, bh)} |"
        )
    for sc in scenarios:
        out += [
            "",
            f"## {env_id(sc)}",
            "",
            "| policy | service level % | on-time % (completed) | p95 lateness (s) "
            "| throughput (orders/h) | Δ service level vs random | p | W/T/L |",
            "|---|---|---|---|---|---|---|---|",
        ]
        rnd = _sl(rows, sc, "random_masked")
        for pol in policies_v1(sc):
            sel = [r for r in rows if r["scenario"] == sc and r["policy"] == pol]
            cells = [_pm(*mean_ci_t([float(r[m]) for r in sel])) for m in METRICS_V1]
            if pol == "random_masked":
                test = "| – | – | – |"
            else:
                t = paired_test(_sl(rows, sc, pol), rnd)
                p = "< 0.001" if t["p"] < 0.001 else f"{t['p']:.3f}"
                test = (f"| {t['mean']:+.1f} ± {t['ci']:.1f} | {p} "
                        f"| {t['wins']}/{t['ties']}/{t['losses']} |")
            out.append(f"| {label_v1(sc, pol)} | " + " | ".join(cells) + " " + test)
    out += ["", "## Cost of the rollout policies", "",
            "Wall-clock seconds per episode and rollout decisions (decisions with more than one "
            "valid action) per episode, mean over seeds. Measured on a shared machine under "
            "heavy load from other jobs, so read them as rough upper bounds.", "",
            "| scenario | policy | decisions | rollout decisions | wall s / episode "
            "| ms / rollout decision |", "|---|---|---|---|---|---|"]
    for sc in scenarios:
        for kind, spec in ROLLOUT_POLICIES[sc].items():
            sel = [r for r in rows if r["scenario"] == sc and r["policy"] == spec]
            dec = statistics.fmean(int(r["decisions"]) for r in sel)
            rd = statistics.fmean(int(r["rollout_decisions"]) for r in sel)
            wall = statistics.fmean(float(r["wall_s"]) for r in sel)
            tot_rd = sum(int(r["rollout_decisions"]) for r in sel)
            ms = 1000 * sum(float(r["wall_s"]) for r in sel) / max(tot_rd, 1)
            out.append(f"| {env_id(sc)} | {kind} `{spec}` | {dec:.0f} | {rd:.0f} | {wall:.1f} "
                       f"| {ms:.0f} |")
    return "\n".join(out) + "\n"


def main_v1(args, seeds, only):
    scenarios = tuple(args.scenarios or BENCHMARK_SCENARIOS_V1)
    cells = [(sc, p) for sc in scenarios for p in (only or policies_v1(sc))]
    rows = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        # One task per (cell, seed) so slow rollout cells spread over workers.
        futs = [(sc, p, pool.submit(run_cell_v1, sc, p, [s])) for sc, p in cells for s in seeds]
        for i, (sc, p, fut) in enumerate(futs):
            rows.extend(fut.result())
            if (i + 1) % 50 == 0 or i + 1 == len(futs):
                print(f"[{i + 1}/{len(futs)}]", flush=True)
    order = {(sc, p): i for i, (sc, p) in enumerate(cells)}
    rows.sort(key=lambda r: (order[r["scenario"], r["policy"]], int(r["seed"])))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / f"{args.out_name}.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS_V1)
        w.writeheader()
        w.writerows(rows)
    md_path = args.out_dir / f"{args.out_name}.md"
    if only:
        print(f"wrote {csv_path} (partial policy set: no summary)")
        return
    summary = _meta() + summarize_v1(rows, seeds, scenarios)
    md_path.write_text(summary)
    print(summary)
    print(f"wrote {csv_path} and {md_path}")


def _meta() -> str:
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, cwd=Path(__file__).parent).stdout.strip()
    except OSError:
        commit = "unknown"
    return (
        f"Generated {datetime.now(timezone.utc):%Y-%m-%d} by `benchmark.py` at commit "
        f"`{commit or 'unknown'}` (waremax-gym {waremax_gym.__version__}, Python "
        f"{platform.python_version()}, {platform.system()} {platform.machine()}).\n\n"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--first-seed", type=int, default=1000)
    ap.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument("--check-committed", action="store_true")
    ap.add_argument("--jobs", type=int, default=1,
                    help="worker processes, one (scenario, policy) cell each; results do not depend on it")
    ap.add_argument("--version", type=int, choices=(0, 1), default=0,
                    help="0: the -v0 scenarios and heuristics (default); 1: the -v1 scenarios, "
                         "including the rollout reference policies")
    ap.add_argument("--policies", help="v1 only: comma-separated policies to run instead of the "
                                       "full set, e.g. random_masked,rollout:nearest_robot:1:60:2 "
                                       "(writes the CSV but no summary)")
    ap.add_argument("--scenarios", nargs="+", choices=list(BENCHMARK_SCENARIOS_V1),
                    help="v1 only: benchmark these scenarios instead of all of them")
    ap.add_argument("--out-name", default="baselines_v1",
                    help="v1 only: output file stem in --out-dir (default baselines_v1)")
    args = ap.parse_args()

    seeds = list(range(args.first_seed, args.first_seed + args.seeds))
    if args.version == 1:
        only = args.policies.split(",") if args.policies else None
        return main_v1(args, seeds, only)
    cells = [(scenario, policy) for scenario in BENCHMARK_SCENARIOS for policy in POLICIES]
    rows = []
    pool = ProcessPoolExecutor(max_workers=args.jobs)
    futures = [pool.submit(run_cell, scenario, policy, seeds) for scenario, policy in cells]
    for (scenario, policy), fut in zip(cells, futures):
        rows.extend(fut.result())
        print(f"[done] {scenario} {policy}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "baselines_v0.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, cwd=Path(__file__).parent).stdout.strip()
    except OSError:
        commit = "unknown"
    meta = (
        f"Generated {datetime.now(timezone.utc):%Y-%m-%d} by `benchmark.py` at commit "
        f"`{commit or 'unknown'}` (waremax-gym {waremax_gym.__version__}, Python "
        f"{platform.python_version()}, {platform.system()} {platform.machine()}).\n\n"
    )
    summary = meta + summarize(rows, seeds)
    if args.check_committed:
        summary += "\n#### Heuristics on the committed PPO eval seeds (1000–1007)\n\n"
        summary += check_committed(pool)
    pool.shutdown()
    md_path = args.out_dir / "baselines_v0.md"
    md_path.write_text(summary)
    print(summary)
    print(f"wrote {csv_path} and {md_path}")


if __name__ == "__main__":
    main()
