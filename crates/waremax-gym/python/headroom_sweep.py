"""Sweep candidate scenarios for dispatching headroom and select the v1 set.

Every candidate is a set of simulator overrides. The sweep runs, on the
*selection seeds* (2000-2009 by default, disjoint from the benchmark seeds
1000-1029):

1. ``screen``: masked-random and every built-in heuristic (with the v1
   ``consider_busy_robots=True`` semantics of ``auction`` and
   ``workload_balanced``);
2. ``rollout``: one-step rollout over the candidate's best heuristic (highest
   mean service level in the screen) with a 300 s look-ahead and at most 8
   candidates per decision, on the true future (oracle) and averaged over 4
   resampled futures (causal).

``select`` then applies the selection rule (documented in ``docs/headroom.md``
and printed with the results) and writes a Markdown report. Every row of
every phase is kept in the CSV, so the selection can be audited.

    PYTHONPATH=crates/waremax-gym/python python crates/waremax-gym/python/headroom_sweep.py screen --jobs 16
    PYTHONPATH=crates/waremax-gym/python python crates/waremax-gym/python/headroom_sweep.py rollout --jobs 16
    PYTHONPATH=crates/waremax-gym/python python crates/waremax-gym/python/headroom_sweep.py select

``--stage hard`` runs the same phases on the stage-3 candidates (:data:`HARD`),
which target the hard band the v1 sweep left empty, and writes
``headroom_sweep_hard.{csv,md}``.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from waremax_gym import BENCHMARK_SCENARIOS, HEURISTICS, scenario_kwargs
from waremax_gym.evaluation import run_episode
from waremax_gym.stats import mean_ci

RESULTS_DIR = Path(__file__).parent / "results"
CSV_PATH = RESULTS_DIR / "headroom_sweep_v1.csv"
MD_PATH = RESULTS_DIR / "headroom_sweep_v1.md"
# The hard-band stage (``--stage hard``) keeps its own files, so the v1 sweep
# and its selection are untouched by it.
HARD_CSV_PATH = RESULTS_DIR / "headroom_sweep_hard.csv"
HARD_MD_PATH = RESULTS_DIR / "headroom_sweep_hard.md"
SEEDS = list(range(2000, 2010))
SCREEN_POLICIES = ["random_masked", *HEURISTICS]
# Rollout reference policies (see waremax_gym.evaluation for the spec format):
# a 300 s look-ahead, at most 8 candidates per decision (shortest estimated
# travel time first), on the true future (oracle) or 4 resampled futures (causal).
HORIZON_S = 300
TOP = 8
FUTURES = 4


def oracle_spec(base: str) -> str:
    return f"rollout:{base}:0:{HORIZON_S}:{TOP}"


def causal_spec(base: str) -> str:
    return f"rollout:{base}:{FUTURES}:{HORIZON_S}:{TOP}"

# -- candidate scenarios -----------------------------------------------------
#
# A full factorial over the levers below, on two layouts and two load levels.
# Fleet sizes stay within the 64-robot observation.
#
#   layout   std:  `standard` preset, 10x10 grid, 10 robots, 4 pick stations, 15 min
#            peak: `peak_hours` preset, 15x15 grid, 20 robots, 6 stations, 12 min
#            big:  `peak_hours` layout with 40 robots, 12 min
#   speeds   uniform (every robot 2.0 m/s) or mixed (alternating 0.5 and 2.0 m/s)
#   orders   all due 2 min after arrival, or 30% urgent (due 1 min) and the
#            rest due 4 min, with earliest-due-first task ordering
#   load     two arrival rates per layout (orders per minute)
#   congest  std layout only: 12 robots, node capacity 1, edge capacity 2

LAYOUTS = {
    "std": (dict(preset="standard", duration_minutes=15.0), (2.5, 3.5)),
    "peak": (dict(preset="peak_hours", duration_minutes=12.0), (5.0, 7.0)),
    "big": (dict(preset="peak_hours", duration_minutes=12.0, n_robots=40), (9.0, 12.0)),
    "jam": (
        dict(preset="standard", duration_minutes=15.0, n_robots=12, node_capacity=1,
             edge_capacity=2),
        (2.5, 3.5),
    ),
}
SPEEDS = {"uni": {}, "mix": dict(robot_speeds=[0.5, 2.0])}
ORDERS = {
    "due2": dict(due_time_minutes=2.0),
    "urg": dict(due_time_minutes=4.0, urgent_fraction=0.3, urgent_due_minutes=1.0,
                priority_policy="due_time"),
}


def candidates(layouts=LAYOUTS, speeds=SPEEDS, orders=ORDERS) -> dict[str, dict]:
    out = {}
    for lname, (lkw, rates) in layouts.items():
        for sname, skw in speeds.items():
            for oname, okw in orders.items():
                for rate in rates:
                    name = f"{lname}-{sname}-{oname}-r{rate:g}"
                    out[name] = dict(warmup_minutes=0.0, consider_busy_robots=True,
                                     order_rate=rate, **lkw, **skw, **okw)
    return out


CANDIDATES = candidates()

# Stage 2. In the first pass, the best heuristic beat masked-random
# significantly (criterion 1 below) only with the large mixed fleet (and one
# congested candidate), and every such candidate fell in the easy band.
#
# First attempt (abandoned): the `big` layout at higher loads, 15 and 18
# orders/min. Those runs are overloaded: pending tasks pile up and every
# dispatch round re-offers each of them, so the 22 episodes screened (all of
# big-uni-due2-r15) had 3,000-43,000 decisions each, too many for rollout.
# The screen was stopped there; its rows stay in the CSV and the report lists
# these candidates as abandoned.
#
# Second attempt: the `big` layout at the same loads with tighter due times
# (all orders due 1.5 or 1 minute after arrival), which lowers service levels
# without overloading the fleet. From stage 2 on, the rollout phase ran with
# --require-separation, which skips candidates that already fail criterion
# (1) on the screen (rollout cannot make them qualify).
ABANDONED = candidates(
    {"big": (LAYOUTS["big"][0], (15.0, 18.0))}, SPEEDS, ORDERS)
ABANDONED_REASON = ("overloaded: thousands to tens of thousands of decisions per episode, "
                    "too many for rollout; screen stopped after 22 episodes")
STAGE2 = candidates(
    {"big": LAYOUTS["big"]}, SPEEDS,
    {"due1.5": dict(due_time_minutes=1.5), "due1": dict(due_time_minutes=1.0)})
CANDIDATES.update(STAGE2)

# The v0 benchmark scenarios, run through the same phases for reference
# ("v0-<Name>"). They are reported separately and never selected.
REFERENCE = {f"v0-{name}": scenario_kwargs(name) for name in BENCHMARK_SCENARIOS}
CANDIDATES.update(REFERENCE)

# -- hard band (stage 3) --------------------------------------------------------
#
# The v1 sweep left the hard band (best heuristic < 50%) empty: no candidate
# there met criteria (1)-(4). Stage 3 is a separate sweep that tries to fill it
# under the same rule. The candidate grid, the feasibility limit and the
# selection below were fixed before its screen was run; the only earlier run
# was one `auction` episode of the `xl` layout at 12 orders/min, due in 1 min,
# on seed 3000 (outside the selection and benchmark seeds), to check that the
# layout builds and is not overloaded (1,974 decisions).
#
#   big  the v1 layout (peak_hours grid, 40 robots) with mixed speeds and
#        tighter due times than v1: every order due 0.75 or 0.5 min after
#        arrival, at 9 or 12 orders/min
#   xl   a larger layout: the `high_load` preset (20x20 grid, 10 pick stations),
#        64 robots (the observation's limit) alternating 0.5 / 2.0 m/s, 12 min,
#        every order due 1 or 0.75 min after arrival, at 12 or 15 orders/min
XL_LAYOUT = dict(preset="high_load", duration_minutes=12.0, n_robots=64)
HARD = {
    **candidates({"big": LAYOUTS["big"]}, {"mix": SPEEDS["mix"]},
                 {"due0.75": dict(due_time_minutes=0.75), "due0.5": dict(due_time_minutes=0.5)}),
    **candidates({"xl": (XL_LAYOUT, (12.0, 15.0))}, {"mix": SPEEDS["mix"]},
                 {"due1": dict(due_time_minutes=1.0), "due0.75": dict(due_time_minutes=0.75)}),
}
#: Rollout is skipped for a stage-3 candidate whose best heuristic averages more
#: than this many decisions per episode on the screen (too costly to roll out;
#: MixedFleetTightPeak-v1, the most expensive v1 scenario, averages about 4,500).
HARD_MAX_DECISIONS = 6000
#: Stage 3 selects at most this many scenarios, all from the hard band.
HARD_MAX_SELECTED = 3

#: Every candidate of every stage, by name (names are unique across stages).
ALL_CANDIDATES = {**CANDIDATES, **HARD}

FIELDS = ["candidate", "policy", "seed", "decisions", "rollout_decisions", "wall_s",
          "return_routed", "on_time_pct", "service_level_pct", "p95_lateness_s",
          "throughput_per_hour", "orders_completed", "orders_late", "orders_open_overdue",
          "avg_cycle_time_s"]

# -- statistics ----------------------------------------------------------------


def paired(rows, cand, a, b) -> tuple[float, float, int]:
    """Paired difference a - b of service level over common seeds: mean, CI, n."""
    sa = {r["seed"]: float(r["service_level_pct"]) for r in rows
          if r["candidate"] == cand and r["policy"] == a}
    sb = {r["seed"]: float(r["service_level_pct"]) for r in rows
          if r["candidate"] == cand and r["policy"] == b}
    common = sorted(set(sa) & set(sb))
    d = [sa[s] - sb[s] for s in common]
    if not d:
        return float("nan"), float("nan"), 0
    m, ci = mean_ci(d)
    return m, ci, len(d)


# -- phases --------------------------------------------------------------------


def load_rows(path: Path = CSV_PATH) -> list[dict]:
    if not path.exists():
        return []
    return list(csv.DictReader(open(path)))


def _job(cand: str, policy: str, seed: int) -> dict:
    row = run_episode(ALL_CANDIDATES[cand], policy, seed)
    return {"candidate": cand, **row}


def run_jobs(jobs: list[tuple[str, str, int]], workers: int, path: Path = CSV_PATH) -> None:
    done = {(r["candidate"], r["policy"], int(r["seed"])) for r in load_rows(path)}
    todo = [j for j in jobs if j not in done]
    print(f"{len(todo)} episodes to run ({len(jobs) - len(todo)} already in {path.name})")
    if not todo:
        return
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with open(path, "a", newline="") as f, ProcessPoolExecutor(workers) as pool:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for i, row in enumerate(pool.map(_job, *zip(*todo), chunksize=1)):
            w.writerow(row)
            f.flush()
            if (i + 1) % 50 == 0 or i + 1 == len(todo):
                print(f"  {i + 1}/{len(todo)}", flush=True)


def best_heuristic(rows: list[dict], cand: str) -> str:
    """Heuristic with the highest mean service level (ties: earlier in HEURISTICS)."""
    def score(h):
        xs = [float(r["service_level_pct"]) for r in rows
              if r["candidate"] == cand and r["policy"] == h]
        return statistics.fmean(xs) if xs else -1.0
    return max(HEURISTICS, key=score)


def rollout_policies(rows: list[dict], cand: str) -> list[str]:
    base = best_heuristic(rows, cand)
    return [oracle_spec(base), causal_spec(base)]


# -- selection -----------------------------------------------------------------
#
# A candidate qualifies if, on the selection seeds (paired by seed, service
# level in percentage points, 95% Student-t intervals):
#   (1) separation, random vs heuristics: the best heuristic beats masked-random
#       with the CI excluding 0 (knowing the task beats guessing);
#   (2) separation, heuristics vs search: the causal rollout (4 resampled
#       futures) beats the best heuristic with the CI excluding 0;
#   (3) not saturated: the causal rollout's mean service level is at most 97%,
#       and the best heuristic's at most 95%;
#   (4) not collapsed: masked-random's mean service level is at least 10%.
# Among qualifying candidates, difficulty is the best heuristic's mean service
# level. The selection takes the qualifying candidate with the largest
# rollout-over-best-heuristic gap in each difficulty band (easy >= 75%,
# medium 50-75%, hard < 50%), then fills up to five scenarios with the
# largest remaining gaps, adding none to a layout that already has two
# (select_original). This was amended after the sweep (select, AMENDMENT).


def candidate_stats(rows: list[dict], cand: str) -> dict | None:
    sel = [r for r in rows if r["candidate"] == cand]
    if any(sum(r["policy"] == p for r in sel) < len(SEEDS) for p in SCREEN_POLICIES):
        return None  # screen incomplete
    base = best_heuristic(rows, cand)
    causal = causal_spec(base)
    oracle = oracle_spec(base)
    means = {}
    for p in {r["policy"] for r in sel}:
        means[p] = mean_ci([float(r["service_level_pct"]) for r in sel if r["policy"] == p])
    return {
        "candidate": cand,
        "base": base,
        "means": means,
        "best_vs_random": paired(rows, cand, base, "random_masked"),
        "causal_vs_best": paired(rows, cand, causal, base),
        "oracle_vs_best": paired(rows, cand, oracle, base),
        "causal_vs_random": paired(rows, cand, causal, "random_masked"),
        "causal": causal,
        "oracle": oracle,
    }


def excludes_zero_pos(t) -> bool:
    m, ci, n = t
    return n >= 2 and not math.isnan(ci) and m - ci > 0


def qualifies(st: dict) -> tuple[bool, list[str]]:
    why = []
    m = st["means"]
    ran = st["causal"] in m
    if not excludes_zero_pos(st["best_vs_random"]):
        why.append("best heuristic not above random")
    if ran and not excludes_zero_pos(st["causal_vs_best"]):
        why.append("rollout not above best heuristic")
    if m[st["base"]][0] > 95.0 or (ran and m[st["causal"]][0] > 97.0):
        why.append("saturated")
    if m["random_masked"][0] < 10.0:
        why.append("collapsed")
    if not ran:
        why.append("rollout not run")
    return not why, why


def band(best: float) -> str:
    return "easy" if best >= 75.0 else ("medium" if best >= 50.0 else "hard")


def _layout(s: dict) -> str:
    return s["candidate"].split("-")[0]


def _orders(s: dict) -> str:
    return s["candidate"].split("-")[2]


def select_original(stats: list[dict]) -> list[dict]:
    """The rule as fixed before any rollout was run: band picks, then fill to five, at
    most two per layout."""
    ok = [s for s in stats if s["candidate"] not in REFERENCE and qualifies(s)[0]]
    gap = lambda s: s["causal_vs_best"][0]  # noqa: E731
    chosen = []
    for b in ("easy", "medium", "hard"):
        pool = [s for s in ok if band(s["means"][s["base"]][0]) == b]
        if pool:
            chosen.append(max(pool, key=gap))
    for s in sorted(ok, key=gap, reverse=True):
        if len(chosen) >= 5:
            break
        if s in chosen or sum(_layout(c) == _layout(s) for c in chosen) >= 2:
            continue
        chosen.append(s)
    return chosen


def qualifies_oracle(st: dict) -> bool:
    """Criteria (1), (3) for the best heuristic, (4), and (2) with the oracle rollout."""
    m = st["means"]
    return (st["oracle"] in m and excludes_zero_pos(st["best_vs_random"])
            and excludes_zero_pos(st["oracle_vs_best"]) and m[st["base"]][0] <= 95.0
            and m["random_masked"][0] >= 10.0)


def select(stats: list[dict]) -> list[dict]:
    """The rule as amended (see AMENDMENT): the original selection, plus, for
    each difficulty band it leaves empty, the candidate with the largest
    oracle-over-best-heuristic gap among those meeting the oracle criteria."""
    chosen = select_original(stats)
    cands = [s for s in stats if s["candidate"] not in REFERENCE]
    for b in ("easy", "medium", "hard"):
        if any(band(c["means"][c["base"]][0]) == b for c in chosen):
            continue
        pool = [s for s in cands if band(s["means"][s["base"]][0]) == b and qualifies_oracle(s)]
        if pool:
            chosen.append(max(pool, key=lambda s: s["oracle_vs_best"][0]))
    return chosen


AMENDMENT = (
    "Amendment, made after the sweep and before any benchmark-seed run. The original rule "
    "selects only two candidates, both in the easy band: the causal rollout beats the best "
    "heuristic significantly on only two candidates, while the oracle rollout does on every "
    "candidate that passes (1). To obtain the required three scenarios and a difficulty "
    "spread, each band the original rule leaves empty receives the candidate with the largest "
    "oracle − best-heuristic gap among those meeting (1), (4), best heuristic ≤ 95%, and "
    "oracle − best heuristic > 0 with the CI excluding 0. The candidate added this way "
    "separates random < heuristics < oracle rollout, but not the causal rollout from the "
    "best heuristic."
)


def fmt(t) -> str:
    m, ci, n = t
    return f"{m:+.1f} ± {ci:.1f}" if n else "n/a"


def report(rows: list[dict]) -> str:
    stats = [s for s in (candidate_stats(rows, c) for c in CANDIDATES) if s]
    chosen = select(stats)
    names = {s["candidate"] for s in chosen}
    out = [
        "# v1 headroom sweep",
        "",
        f"Selection seeds {SEEDS[0]}–{SEEDS[-1]} (n = {len(SEEDS)}), disjoint from the benchmark "
        "seeds. Service level %, mean ± 95% CI; differences are paired by seed, in points. "
        f"`base` is the candidate's best heuristic; `rollout` is one-step rollout over it with "
        f"a {HORIZON_S} s look-ahead and at most {TOP} candidates per decision, `oracle` on the "
        f"true future, `causal` averaged over {FUTURES} resampled futures. Raw rows: "
        "`headroom_sweep_v1.csv`. Generated by `headroom_sweep.py select`.",
        "",
        "Selection rule. A candidate qualifies if (1) the best heuristic beats masked-random, "
        "(2) the causal rollout beats the best heuristic, both as paired differences whose 95% "
        "CI excludes 0, (3) it is not saturated (best heuristic ≤ 95%, causal rollout ≤ 97%) "
        "and (4) masked-random is not collapsed (≥ 10%). Difficulty band by the best "
        "heuristic's mean: easy ≥ 75%, medium 50–75%, hard < 50%. The selection takes the "
        "qualifying candidate with the largest causal − best-heuristic gap in each band, then "
        "fills up to five with the largest remaining gaps, adding none to a layout that already "
        "has two (as fixed before any rollout was run; amended below). Rollouts were skipped for some candidates that were already saturated or "
        "failed (1) on the screen; they cannot qualify.",
        "",
        "| candidate | random | best heuristic (base) | rollout causal | rollout oracle "
        "| base − random | causal − base | oracle − base | verdict |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for s in stats:
        if s["candidate"] in REFERENCE:
            continue
        m = s["means"]
        ok, why = qualifies(s)
        cell = lambda p: f"{m[p][0]:.1f} ± {m[p][1]:.1f}" if p in m else "n/a"  # noqa: E731
        if ok:
            verdict = "**selected**" if s["candidate"] in names else "qualifies"
        elif s["candidate"] in names:
            verdict = "**selected** by the amendment (" + "; ".join(why) + ")"
        else:
            verdict = "; ".join(why)
        out.append(
            f"| {s['candidate']} | {cell('random_masked')} | {cell(s['base'])} ({s['base']}) "
            f"| {cell(s['causal'])} | {cell(s['oracle'])} | {fmt(s['best_vs_random'])} "
            f"| {fmt(s['causal_vs_best'])} | {fmt(s['oracle_vs_best'])} | {verdict} |"
        )
    out += ["", "Reference: the v0 benchmark scenarios through the same phases (never selected).",
            "", "| scenario | random | best heuristic (base) | rollout causal | rollout oracle "
            "| base − random | causal − base | oracle − base |", "|---|---|---|---|---|---|---|---|"]
    for s in stats:
        if s["candidate"] not in REFERENCE:
            continue
        m = s["means"]
        cell = lambda p: f"{m[p][0]:.1f} ± {m[p][1]:.1f}" if p in m else "n/a"  # noqa: E731
        out.append(
            f"| {s['candidate']} | {cell('random_masked')} | {cell(s['base'])} ({s['base']}) "
            f"| {cell(s['causal'])} | {cell(s['oracle'])} | {fmt(s['best_vs_random'])} "
            f"| {fmt(s['causal_vs_best'])} | {fmt(s['oracle_vs_best'])} |"
        )
    out += ["", f"Abandoned ({ABANDONED_REASON}): rows in the CSV, not evaluated.", "",
            "| candidate | episodes screened | decisions per episode (min–max) |", "|---|---|---|"]
    for c in ABANDONED:
        dec = [int(r["decisions"]) for r in rows if r["candidate"] == c]
        span = f"{min(dec)}–{max(dec)}" if dec else "–"
        out.append(f"| {c} | {len(dec)} | {span} |")
    orig = [s["candidate"] for s in select_original(stats)]
    out += ["", "Selected (difficulty band by best-heuristic service level):", "",
            AMENDMENT, "", f"The original rule would select: {', '.join(orig) or 'none'}.", ""]
    for s in chosen:
        out.append(f"- `{s['candidate']}` ({band(s['means'][s['base']][0])}): "
                   f"{CANDIDATES[s['candidate']]}")
    return "\n".join(out) + "\n"


def select_hard(stats: list[dict]) -> list[dict]:
    """Stage 3: the v1 rule (criteria (1)-(4), no amendment) restricted to the hard
    band. The qualifying hard candidate with the largest causal - best-heuristic
    gap first, then the next largest gaps up to HARD_MAX_SELECTED, at most two per
    layout."""
    gap = lambda s: s["causal_vs_best"][0]  # noqa: E731
    ok = [s for s in stats if qualifies(s)[0] and band(s["means"][s["base"]][0]) == "hard"]
    chosen = []
    for s in sorted(ok, key=gap, reverse=True):
        if len(chosen) >= HARD_MAX_SELECTED:
            break
        if sum(_layout(c) == _layout(s) for c in chosen) >= 2:
            continue
        chosen.append(s)
    return chosen


def mean_decisions(rows: list[dict], cand: str, policy: str) -> float:
    xs = [int(r["decisions"]) for r in rows if r["candidate"] == cand and r["policy"] == policy]
    return statistics.fmean(xs) if xs else float("nan")


def report_hard(rows: list[dict]) -> str:
    stats = [s for s in (candidate_stats(rows, c) for c in HARD) if s]
    chosen = select_hard(stats)
    names = {s["candidate"] for s in chosen}
    out = [
        "# Hard-band headroom sweep (stage 3)",
        "",
        f"Selection seeds {SEEDS[0]}–{SEEDS[-1]} (n = {len(SEEDS)}), disjoint from the benchmark "
        "seeds. Service level %, mean ± 95% CI; differences are paired by seed, in points. "
        f"`base` is the candidate's best heuristic; rollout is one-step rollout over it with a "
        f"{HORIZON_S} s look-ahead and at most {TOP} candidates per decision, `oracle` on the "
        f"true future, `causal` averaged over {FUTURES} resampled futures. Raw rows: "
        "`headroom_sweep_hard.csv`. Generated by `headroom_sweep.py select --stage hard`.",
        "",
        "Selection rule: the v1 rule without the amendment. A candidate qualifies if (1) the "
        "best heuristic beats masked-random, (2) the causal rollout beats the best heuristic, "
        "both as paired differences whose 95% CI excludes 0, (3) it is not saturated (best "
        "heuristic ≤ 95%, causal rollout ≤ 97%) and (4) masked-random is not collapsed "
        "(≥ 10%). This stage selects only from the hard band (best heuristic < 50%): the "
        "qualifying candidate with the largest causal − best-heuristic gap, then the next "
        f"largest gaps, up to {HARD_MAX_SELECTED} and at most two per layout. Rollouts were "
        "skipped for candidates that already failed (1) or (4) on the screen, whose best "
        "heuristic was outside the hard band (this stage cannot select them), or whose best "
        f"heuristic averaged more than {HARD_MAX_DECISIONS:,} decisions per episode (too "
        "costly to roll out).",
        "",
        "| candidate | random | best heuristic (base) | rollout causal | rollout oracle "
        "| base − random | causal − base | oracle − base | base decisions / episode "
        "| verdict |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in stats:
        m = s["means"]
        ok, why = qualifies(s)
        cell = lambda p: f"{m[p][0]:.1f} ± {m[p][1]:.1f}" if p in m else "n/a"  # noqa: E731
        b = band(m[s["base"]][0])
        if ok:
            verdict = "**selected**" if s["candidate"] in names else f"qualifies ({b} band)"
        elif b != "hard" and s["causal"] not in m:
            verdict = f"{b} band, not selectable here; " + "; ".join(why)
        else:
            verdict = "; ".join(why)
        out.append(
            f"| {s['candidate']} | {cell('random_masked')} | {cell(s['base'])} ({s['base']}) "
            f"| {cell(s['causal'])} | {cell(s['oracle'])} | {fmt(s['best_vs_random'])} "
            f"| {fmt(s['causal_vs_best'])} | {fmt(s['oracle_vs_best'])} "
            f"| {mean_decisions(rows, s['candidate'], s['base']):,.0f} | {verdict} |"
        )
    out += ["", "Selected (hard band):", ""]
    if not chosen:
        out.append("None: no candidate in the hard band meets criteria (1)–(4).")
    for s in chosen:
        out.append(f"- `{s['candidate']}`: {HARD[s['candidate']]}")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("phase", choices=["screen", "rollout", "select"])
    ap.add_argument("--stage", choices=["v1", "hard"], default="v1",
                    help="v1: the sweep behind the -v1 scenarios (default); hard: stage 3, "
                         "the hard-band sweep (own CSV and report)")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--only", nargs="*", help="restrict to these candidates")
    ap.add_argument("--kind", choices=["both", "oracle", "causal"], default="both",
                    help="rollout phase: which rollout policies to run")
    ap.add_argument("--require-separation", action="store_true",
                    help="rollout phase: skip candidates that already fail criterion (1) or (4)")
    args = ap.parse_args()
    hard = args.stage == "hard"
    path = HARD_CSV_PATH if hard else CSV_PATH
    cands = args.only or list(HARD if hard else CANDIDATES)
    if args.phase == "screen":
        run_jobs([(c, p, s) for c in cands for p in SCREEN_POLICIES for s in SEEDS], args.jobs,
                 path)
    elif args.phase == "rollout":
        rows = load_rows(path)
        jobs = []
        for c in cands:
            base = best_heuristic(rows, c)
            m = statistics.fmean(float(r["service_level_pct"]) for r in rows
                                 if r["candidate"] == c and r["policy"] == base)
            if c not in REFERENCE and m > 95.0:
                print(f"skip {c}: best heuristic already at {m:.1f}% (saturated)")
                continue
            if c not in REFERENCE and args.require_separation and \
                    not excludes_zero_pos(paired(rows, c, base, "random_masked")):
                print(f"skip {c}: best heuristic not above random (criterion 1)")
                continue
            rnd = statistics.fmean(float(r["service_level_pct"]) for r in rows
                                   if r["candidate"] == c and r["policy"] == "random_masked")
            if c not in REFERENCE and args.require_separation and rnd < 10.0:
                print(f"skip {c}: masked-random at {rnd:.1f}% (collapsed, criterion 4)")
                continue
            if hard and band(m) != "hard":
                print(f"skip {c}: best heuristic at {m:.1f}% is outside the hard band "
                      "(this stage cannot select it)")
                continue
            dec = mean_decisions(rows, c, base)
            if hard and dec > HARD_MAX_DECISIONS:
                print(f"skip {c}: {base} averages {dec:,.0f} decisions per episode "
                      f"(> {HARD_MAX_DECISIONS:,})")
                continue
            specs = rollout_policies(rows, c)
            specs = {"both": specs, "oracle": specs[:1], "causal": specs[1:]}[args.kind]
            jobs += [(c, p, s) for p in specs for s in SEEDS]
        run_jobs(jobs, args.jobs, path)
    else:
        text = report_hard(load_rows(path)) if hard else report(load_rows(path))
        (HARD_MD_PATH if hard else MD_PATH).write_text(text)
        print(text)


if __name__ == "__main__":
    main()
