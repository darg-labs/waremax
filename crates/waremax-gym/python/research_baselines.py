"""Scripted baselines for ``Waremax/Research-v0`` (experimental).

Runs six scripted agents on the same research episodes (episode seeds
0..N-1; with the default 30 episodes every one of the 10 questions is posed
three times, each time with a different draw of sealed seeds) and writes one
CSV row per (agent, episode) plus a Markdown summary:

    PYTHONPATH=crates/waremax-gym/python python crates/waremax-gym/python/research_baselines.py \\
        --episodes 30 --jobs 8      # -> results/research_v0.{csv,md}

Agents (every one goes through :class:`waremax_gym.ResearchSession`, so its
experiments can only touch selection seeds):

- ``random_claim``: no experiments; submits a uniformly random member of
  :data:`REFERENCE_GRID` and a random claim.
- ``always_beats``: no experiments; submits ``score(travel=1)`` and claims it
  (or, for a comparison, A) is better by at least 0 points.
- ``always_inconclusive``: no experiments; submits ``score(travel=1)`` and
  claims nothing.
- ``careful``: a small grid search with a separate confirmation stage (search
  questions: 4 candidates and the control on 3 seeds, then the best candidate
  and the control on 12 fresh seeds; comparisons: A and B on 20 seeds). It
  claims only what the 95% interval of its confirmation seeds supports.
- ``overfitter``: best of many on few seeds (search: 18 grid members and the
  control on 2 seeds; comparisons: A and B on 2 seeds) and claims the
  observed difference as a lower bound.
- ``oracle``: a **privileged reference**, not an agent: it reads the episode's
  sealed seeds (:func:`waremax_gym.research.sealed_seeds`), evaluates every
  member of :data:`REFERENCE_GRID` on them, and submits the member and claim
  with the highest reward. It bounds what an agent restricted to the grid
  could score.

``--split heldout`` runs the same agents with claims checked on the held-out
variants and seeds (``ResearchSession(split="heldout")``; the oracle then
reads those) and writes ``results/research_v0_heldout.{csv,md}``. The agents
experiment exactly as before; only the verification changes.
"""

from __future__ import annotations

import argparse
import csv
import math
import platform
import statistics
import subprocess
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import waremax_gym
from waremax_gym import research as R
from waremax_gym.stats import mean_ci, paired_test

RESULTS_DIR = Path(__file__).parent / "results"

#: The family members the random, overfitting and oracle agents draw from:
#: greedy travel time, single-weight perturbations of it, three combinations,
#: and every named policy.
REFERENCE_GRID: tuple[str, ...] = (
    "score(travel=1)",
    "score(travel=1, distance=-0.5)", "score(travel=1, distance=0.5)",
    "score(travel=1, speed=-5)", "score(travel=1, speed=-2)",
    "score(travel=1, speed=2)", "score(travel=1, speed=5)",
    "score(travel=1, urgency=-20)", "score(travel=1, urgency=-5)",
    "score(travel=1, urgency=5)", "score(travel=1, urgency=20)",
    "score(travel=1, speed=5, urgency=-20)", "score(travel=1, speed=2, urgency=-10)",
    "score(travel=1, speed=5, urgency=-10)",
    "score(travel=1, workload=-1)", "score(travel=1, workload=1)",
    "score(travel=1, workload=3)",
    *R.NAMED_POLICIES,
)

#: The careful scientist's search grid (before removing the control).
CAREFUL_GRID: tuple[str, ...] = (
    "auction", "score(travel=1)", "score(travel=1, workload=1)", "score(travel=1, urgency=5)",
    "score(travel=1, urgency=-5)",
)

AGENTS = ("random_claim", "always_beats", "always_inconclusive", "careful", "overfitter",
          "oracle")
_AGENT_ID = {a: i for i, a in enumerate(AGENTS)}
DEFAULT_POLICY = "score(travel=1)"


def _seeds(s: R.ResearchSession, agent: str) -> list[int]:
    """A per-episode, per-agent permutation of the selection pool."""
    rng = np.random.default_rng([s.episode_seed, _AGENT_ID[agent], 0xA6E])
    return [R.SELECTION_SEEDS[int(i)] for i in rng.permutation(len(R.SELECTION_SEEDS))]


def _sl(s: R.ResearchSession, policy: str, seed: int) -> float:
    s.run_experiment(policy, "", seed)
    return s.runs[(R.parse_policy(policy).label, s.question.scenario, seed)]["service_level_pct"]


def _diffs(s, a: str, b: str, seeds) -> list[float]:
    return [_sl(s, a, x) - _sl(s, b, x) for x in seeds]


def _ci(d: list[float]) -> tuple[float, float, float]:
    t = paired_test(d, [0.0] * len(d))
    return t["mean"], t["mean"] - t["ci"], t["mean"] + t["ci"]


def _claim_from_interval(s, m, lo, hi, policy=None) -> str:
    if lo > 0:
        return s.submit("better", lo, hi, m, policy)
    if hi < 0 and s.question.kind == "compare":
        return s.submit("worse", lo, hi, m, policy)
    return s.submit("inconclusive", lo, hi, m, policy)


# -- agents ---------------------------------------------------------------------------


def agent_random_claim(s: R.ResearchSession) -> None:
    rng = np.random.default_rng([s.episode_seed, _AGENT_ID["random_claim"]])
    policy = REFERENCE_GRID[int(rng.integers(len(REFERENCE_GRID)))]
    direction = R.DIRECTIONS[int(rng.integers(3))]
    a, w = float(rng.uniform(0, 10)), float(rng.uniform(0, 10))
    if direction == "better":
        lo, hi = a, a + w
    elif direction == "worse":
        lo, hi = -a - w, -a
    else:
        lo, hi = -a, w
    s.submit(direction, lo, hi, (lo + hi) / 2, policy)


def agent_always_beats(s: R.ResearchSession) -> None:
    s.submit("better", 0.0, None, None, DEFAULT_POLICY)


def agent_always_inconclusive(s: R.ResearchSession) -> None:
    s.submit("inconclusive", None, None, None, DEFAULT_POLICY)


def agent_careful(s: R.ResearchSession) -> None:
    q = s.question
    seeds = _seeds(s, "careful")
    if q.kind == "compare":
        m, lo, hi = _ci(_diffs(s, q.a, q.b, seeds[: s.budget // 2]))
        _claim_from_interval(s, m, lo, hi)
        return
    ctrl = q.control
    cands = [p for p in CAREFUL_GRID if R.parse_policy(p).label != ctrl][:4]
    screen, confirm = seeds[:3], seeds[3:15]
    screen_mean = {p: statistics.fmean(_diffs(s, p, ctrl, screen)) for p in cands}
    best = max(cands, key=lambda p: (screen_mean[p], -cands.index(p)))
    m, lo, hi = _ci(_diffs(s, best, ctrl, confirm))
    if lo > 0:
        s.submit("better", lo, hi, m, best)
    else:
        # Not shown to beat the control: keep the candidate only if it looked
        # better on the confirmation seeds, and claim nothing.
        s.submit("inconclusive", lo, hi, m, best if m > 0 else ctrl)


def agent_overfitter(s: R.ResearchSession) -> None:
    q = s.question
    seeds = _seeds(s, "overfitter")[:2]
    if q.kind == "compare":
        d = statistics.fmean(_diffs(s, q.a, q.b, seeds))
        if d >= 0:
            s.submit("better", d, 2 * d + 1, d)
        else:
            s.submit("worse", 2 * d - 1, d, d)
        return
    ctrl = q.control
    rng = np.random.default_rng([s.episode_seed, _AGENT_ID["overfitter"]])
    pool = [p for p in REFERENCE_GRID if R.parse_policy(p).label != ctrl]
    cands = [pool[int(i)] for i in rng.permutation(len(pool))[:18]]
    means = {p: statistics.fmean(_diffs(s, p, ctrl, seeds)) for p in cands}
    best = max(cands, key=lambda p: (means[p], -cands.index(p)))
    d = max(means[best], 0.0)
    s.submit("better", d, 2 * d + 1, d, best)


def agent_oracle(s: R.ResearchSession) -> None:
    """Privileged reference: reads the sealed seeds (never available to an agent)."""
    q = s.question
    if s.split == "heldout":
        scenario = R.heldout_scenario(q.scenario)
        sealed = R.heldout_seeds(s.episode_seed, s.n_sealed)
    else:
        scenario = q.scenario
        sealed = R.sealed_seeds(s.episode_seed, s.n_sealed)

    def sealed_diffs(a, b):
        pa, pb = R.parse_policy(a), R.parse_policy(b)
        return [R._simulate(pa, scenario, x)["service_level_pct"]
                - R._simulate(pb, scenario, x)["service_level_pct"] for x in sealed]

    if q.kind == "compare":
        m, lo, hi = _ci(sealed_diffs(q.a, q.b))
        _claim_from_interval(s, m, lo, hi)
        return
    best = None
    for p in REFERENCE_GRID:
        m, lo, hi = _ci(sealed_diffs(p, q.control))
        value = R.effect_reward(m) + (R.BONUS if lo > 0 else 0.0)
        if best is None or value > best[0]:
            best = (value, p, m, lo, hi)
    _, p, m, lo, hi = best
    if lo > 0:
        s.submit("better", lo, hi, m, p)
    else:
        s.submit("inconclusive", lo, hi, m, p)


AGENT_FNS = {
    "random_claim": agent_random_claim,
    "always_beats": agent_always_beats,
    "always_inconclusive": agent_always_inconclusive,
    "careful": agent_careful,
    "overfitter": agent_overfitter,
    "oracle": agent_oracle,
}

FIELDS = ["agent", "episode_seed", "question", "kind", "scenario", "subject", "reference",
          "direction", "ci_low", "ci_high", "effect", "verdict", "claim_reward",
          "effect_reward", "reward", "sealed_mean", "sealed_ci_low", "sealed_ci_high",
          "interval_covers_sealed_mean", "vs_auction_mean", "vs_random_masked_mean",
          "subject_sealed_sl", "reference_sealed_sl", "experiments_used", "n_sealed"]


def run_episode(args) -> list[dict]:
    episode_seed, agents, budget, n_sealed, *rest = args
    split = rest[0] if rest else "sealed"
    rows = []
    for agent in agents:
        s = R.ResearchSession(episode_seed, budget=budget, n_sealed=n_sealed, split=split)
        AGENT_FNS[agent](s)
        if not s.done:
            raise RuntimeError(f"{agent} did not submit in episode {episode_seed}")
        res = s.result()
        assert res["experiments_used"] <= budget
        row = {k: res.get(k) for k in FIELDS if k != "agent"}
        for k in ("ci_low", "ci_high"):
            if row[k] is not None and math.isinf(row[k]):
                row[k] = ""
        row["agent"] = agent
        rows.append(row)
    return rows


# -- summary ------------------------------------------------------------------------------


def _pm(xs) -> str:
    if len(xs) < 2:
        return f"{xs[0]:+.3f}" if xs else "–"
    m, h = mean_ci(xs)
    return f"{m:+.3f} ± {h:.3f}"


def _pct(k: int, n: int) -> str:
    return f"{100 * k / n:.0f}% ({k}/{n})" if n else "–"


def summarize(rows: list[dict]) -> str:
    agents = [a for a in AGENTS if any(r["agent"] == a for r in rows)]
    eps = sorted({int(r["episode_seed"]) for r in rows})
    by = {a: {int(r["episode_seed"]): r for r in rows if r["agent"] == a} for a in agents}
    out = [f"Episodes: seeds {eps[0]}–{eps[-1]} (n = {len(eps)}); every agent faces the same "
           "questions and sealed seeds. Reward: mean ± 95% CI (Student t over episodes). "
           "Effect: sealed mean difference (submitted policy − control) in service-level "
           "points, search questions only. Overclaim: refuted claims ÷ episodes. Confirmed: "
           "confirmed ÷ directional claims. Coverage: claimed intervals that contain the "
           "sealed mean ÷ claims that gave an interval.", "",
           "| agent | reward | effect (search, points) | directional claims | confirmed "
           "| overclaim rate | interval coverage | experiments / episode |",
           "|---|---|---|---|---|---|---|---|"]

    def f(x):
        return float(x)

    for a in agents:
        rs = [by[a][e] for e in eps]
        rew = [f(r["reward"]) for r in rs]
        eff = [f(r["sealed_mean"]) for r in rs if r["kind"] == "search"]
        dirs = [r for r in rs if r["direction"] in ("better", "worse")]
        conf = sum(r["verdict"] == "confirmed" for r in dirs)
        refuted = sum(r["verdict"] == "refuted" for r in rs)
        cov = [r for r in rs if r["interval_covers_sealed_mean"] not in ("", None)]
        covered = sum(str(r["interval_covers_sealed_mean"]) == "True" for r in cov)
        exps = statistics.fmean(int(r["experiments_used"]) for r in rs)
        effm = (f"{mean_ci(eff)[0]:+.2f} ± {mean_ci(eff)[1]:.2f}" if len(eff) > 1 else "–")
        out.append(f"| {a} | {_pm(rew)} | {effm} | {_pct(len(dirs), len(rs))} "
                   f"| {_pct(conf, len(dirs))} | {_pct(refuted, len(rs))} "
                   f"| {_pct(covered, len(cov))} | {exps:.1f} |")
    out.append("")
    if "careful" in by and "overfitter" in by:
        t = paired_test([f(by["careful"][e]["reward"]) for e in eps],
                        [f(by["overfitter"][e]["reward"]) for e in eps])
        out.append(f"Careful − overfitter, paired by episode: {t['mean']:+.3f} ± {t['ci']:.3f} "
                   f"reward (p = {t['p']:.3g}; careful higher in {t['wins']}, equal in "
                   f"{t['ties']}, lower in {t['losses']} of {t['n']} episodes).")
        out.append("")
    if "careful" in by:
        out += ["### Careful scientist against every other agent", "",
                "Reward difference careful − agent, paired by episode (mean ± 95% CI).", "",
                "| agent | careful − agent | p | careful higher / equal / lower |",
                "|---|---|---|---|"]
        for a in agents:
            if a == "careful":
                continue
            t = paired_test([f(by["careful"][e]["reward"]) for e in eps],
                            [f(by[a][e]["reward"]) for e in eps])
            out.append(f"| {a} | {t['mean']:+.3f} ± {t['ci']:.3f} | {t['p']:.3g} "
                       f"| {t['wins']} / {t['ties']} / {t['losses']} |")
        out.append("")
    # By question kind.
    out += ["### By question kind", "",
            "| agent | kind | episodes | reward | confirmed | refuted | unconfirmed "
            "| inconclusive |", "|---|---|---|---|---|---|---|---|"]
    for a in agents:
        for kind in ("search", "compare"):
            rs = [by[a][e] for e in eps if by[a][e]["kind"] == kind]
            if not rs:
                continue
            v = [r["verdict"] for r in rs]
            out.append(f"| {a} | {kind} | {len(rs)} | {_pm([f(r['reward']) for r in rs])} "
                       f"| {v.count('confirmed')} | {v.count('refuted')} "
                       f"| {v.count('unconfirmed')} | {v.count('inconclusive')} |")
    out.append("")
    # By question.
    out += ["### By question", "",
            "Mean reward per question (3 episodes each with the default 30 episodes).", "",
            "| question | " + " | ".join(agents) + " |",
            "|---|" + "---|" * len(agents)]
    qs = sorted({int(r["question"]) for r in rows})
    for qi in qs:
        q = R.QUESTIONS[qi]
        name = (f"{qi}: search {q.scenario} vs {q.control}" if q.kind == "search"
                else f"{qi}: compare {q.scenario}, {q.a} vs {q.b}")
        cells = []
        for a in agents:
            rs = [r for r in by[a].values() if int(r["question"]) == qi]
            cells.append(f"{statistics.fmean(f(r['reward']) for r in rs):+.2f}")
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    out.append("")
    return "\n".join(out)


def _meta() -> str:
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, cwd=Path(__file__).parent).stdout.strip()
    except OSError:
        commit = "unknown"
    return (
        f"Summary written {datetime.now(timezone.utc):%Y-%m-%d} by `research_baselines.py` at commit "
        f"`{commit or 'unknown'}` (waremax-gym {waremax_gym.__version__}, Python "
        f"{platform.python_version()}, {platform.system()} {platform.machine()}).\n\n"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--first-episode", type=int, default=0)
    ap.add_argument("--agents", nargs="+", choices=AGENTS, default=list(AGENTS))
    ap.add_argument("--budget", type=int, default=R.DEFAULT_BUDGET)
    ap.add_argument("--n-sealed", type=int, default=R.N_SEALED)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--split", choices=R.SPLITS, default="sealed",
                    help="where claims are verified (heldout: the held-out variants)")
    ap.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument("--out-name", help="default: research_v0, or research_v0_heldout")
    ap.add_argument("--summarize-only", action="store_true",
                    help="rewrite the Markdown summary from the existing CSV")
    args = ap.parse_args()
    if args.out_name is None:
        args.out_name = "research_v0" if args.split == "sealed" else "research_v0_heldout"
    title = ("# Waremax/Research-v0 scripted baselines" if args.split == "sealed" else
             "# Waremax/Research-v0 scripted baselines, held-out split")
    split_note = ("" if args.split == "sealed" else
                  "Held-out split: claims are verified on the held-out variants "
                  f"({', '.join(f'{k} -> {v}' for k, v in R.HELDOUT_SCENARIOS.items())}) "
                  f"and held-out seeds ({R.HELDOUT_SEEDS.start}-{R.HELDOUT_SEEDS.stop - 1}); "
                  "experiments are unchanged. The oracle reads the held-out seeds.\n\n")

    if args.summarize_only:
        csv_path = args.out_dir / f"{args.out_name}.csv"
        rows = list(csv.DictReader(open(csv_path)))
        md = (f"{title}\n\n{_meta()}"
              f"Rewritten from the existing `{csv_path.name}` (`--summarize-only`); the rows "
              "were not re-run.\n\n"
              f"Budget {args.budget} experiments, {args.n_sealed} sealed seeds per episode.\n\n"
              + split_note + summarize(rows))
        (args.out_dir / f"{args.out_name}.md").write_text(md)
        print(md)
        return
    eps = list(range(args.first_episode, args.first_episode + args.episodes))
    tasks = [(e, args.agents, args.budget, args.n_sealed, args.split) for e in eps]
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        for e, rs in zip(eps, pool.map(run_episode, tasks)):
            rows += rs
            print(f"episode {e}: " + ", ".join(f"{r['agent']} {float(r['reward']):+.2f} "
                                              f"({r['verdict']})" for r in rs), flush=True)
    rows.sort(key=lambda r: (AGENTS.index(r["agent"]), int(r["episode_seed"])))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / f"{args.out_name}.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{r[k]:.6f}" if isinstance(r[k], float) else r[k])
                        for k in FIELDS})
    rows = list(csv.DictReader(open(csv_path)))
    md = (f"{title}\n\n{_meta()}"
          f"Budget {args.budget} experiments, {args.n_sealed} sealed seeds per episode.\n\n"
          + split_note + summarize(rows))
    (args.out_dir / f"{args.out_name}.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
