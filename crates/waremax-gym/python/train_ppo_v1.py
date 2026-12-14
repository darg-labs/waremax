"""Short MaskablePPO runs on the -v1 scenarios, evaluated like the baselines.

Trains the permutation-equivariant candidate-scoring policy
(``candidate_policy.py``) with sb3-contrib's MaskablePPO on a registered ``-v1``
ID (default reward ``routed``, v1 observation layout) for a fixed number of
environment steps, once per training seed, then evaluates each trained model
deterministically on the benchmark seeds (1000-1029) and writes one CSV row per
(scenario, training seed, evaluation seed). Compare with ``baselines_v1.csv``,
which uses the same evaluation seeds; ``--summarize`` writes ``ppo_v1.md`` with
paired tests against masked-random and the best heuristic.

    PYTHONPATH=crates/waremax-gym/python python crates/waremax-gym/python/train_ppo_v1.py \\
        --scenarios MixedFleetRush --timesteps 50000 --train-seeds 0 1 2 --jobs 3

Torch is limited to one thread per run; runs for different training seeds go
to separate processes (``--jobs``).
"""

from __future__ import annotations

import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

RESULTS_DIR = Path(__file__).parent / "results"
FIELDS = ["scenario", "env_id", "train_seed", "timesteps", "eval_seed", "service_level_pct",
          "on_time_pct", "throughput_per_hour", "orders_open_overdue", "train_wall_s"]


def train_and_eval(scenario: str, train_seed: int, timesteps: int, eval_seeds: list[int]):
    import gymnasium as gym
    import torch
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.maskable.utils import get_action_masks
    from sb3_contrib.common.wrappers import ActionMasker

    import waremax_gym  # noqa: F401  (registers the IDs)
    from candidate_policy import CandidateScoringPolicy
    from waremax_gym.scenarios import env_id

    torch.set_num_threads(1)
    eid = env_id(scenario)

    def make(base_seed):
        return ActionMasker(gym.make(eid, base_seed=base_seed).unwrapped,
                            lambda e: e.action_masks())

    env = make(train_seed)
    model = MaskablePPO(CandidateScoringPolicy, env, seed=train_seed, n_steps=512,
                        batch_size=128, verbose=0, policy_kwargs={"hidden": 128})
    t0 = time.perf_counter()
    model.learn(total_timesteps=timesteps, progress_bar=False)
    wall = time.perf_counter() - t0

    rows = []
    for s in eval_seeds:
        ev = make(s)
        obs, _ = ev.reset(seed=s)
        done, info = False, {}
        while not done:
            action, _ = model.predict(obs, action_masks=get_action_masks(ev), deterministic=True)
            obs, _r, term, trunc, info = ev.step(int(action))
            done = term or trunc
        rows.append({
            "scenario": scenario, "env_id": eid, "train_seed": train_seed,
            "timesteps": timesteps, "eval_seed": s,
            "service_level_pct": round(100 * info["service_level"], 6),
            "on_time_pct": round(100 * info["on_time_rate"], 6),
            "throughput_per_hour": round(info["throughput_per_hour"], 6),
            "orders_open_overdue": info["orders_open_overdue"],
            "train_wall_s": round(wall, 1),
        })
    return rows


def summarize(ppo_csv: Path, baselines_csv: Path) -> str:
    """Markdown table: each trained model and the seed-average of the training
    seeds, against masked-random and the best heuristic on the same eval seeds."""
    import statistics

    from waremax_gym import HEURISTICS
    from waremax_gym.stats import mean_ci, paired_test

    ppo = list(csv.DictReader(open(ppo_csv)))
    base = list(csv.DictReader(open(baselines_csv)))

    def by_seed(rows, **kw):
        return {int(r["eval_seed"] if "eval_seed" in r else r["seed"]): float(r["service_level_pct"])
                for r in rows if all(r[k] == str(v) for k, v in kw.items())}

    out = ["| scenario | policy | service level % | Δ vs masked-random | p | Δ vs best heuristic | p |",
           "|---|---|---|---|---|---|---|"]
    for sc in dict.fromkeys(r["scenario"] for r in ppo):
        rnd = by_seed(base, scenario=sc, policy="random_masked")
        best = max(HEURISTICS, key=lambda h: statistics.fmean(
            by_seed(base, scenario=sc, policy=h).values()))
        bh = by_seed(base, scenario=sc, policy=best)
        seeds = sorted(rnd)
        cells = {f"PPO train seed {t}": by_seed(ppo, scenario=sc, train_seed=t)
                 for t in sorted({int(r["train_seed"]) for r in ppo if r["scenario"] == sc})}
        cells["PPO, mean of training seeds"] = {
            s: statistics.fmean(c[s] for c in list(cells.values())) for s in seeds}
        cells[f"best heuristic ({best})"] = bh
        cells["masked-random"] = rnd
        for name, v in cells.items():
            x = [v[s] for s in seeds]
            m, ci = mean_ci(x)
            row = f"| {sc} | {name} | {m:.1f} ± {ci:.1f} "
            for ref in (rnd, bh):
                if v is ref:
                    row += "| – | – "
                    continue
                t = paired_test(x, [ref[s] for s in seeds])
                p = "< 0.001" if t["p"] < 0.001 else f"{t['p']:.3f}"
                row += f"| {t['mean']:+.1f} ± {t['ci']:.1f} | {p} "
            out.append(row + "|")
    return "\n".join(out) + "\n"


def main():
    from waremax_gym.scenarios import BENCHMARK_SCENARIOS_V1

    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", nargs="+", default=list(BENCHMARK_SCENARIOS_V1))
    ap.add_argument("--timesteps", type=int, default=50_000)
    ap.add_argument("--train-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--eval-seeds", type=int, default=30)
    ap.add_argument("--first-eval-seed", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "ppo_v1.csv")
    ap.add_argument("--summarize", action="store_true",
                    help="only write ppo_v1.md from --out and results/baselines_v1.csv")
    args = ap.parse_args()
    if args.summarize:
        text = summarize(args.out, RESULTS_DIR / "baselines_v1.csv")
        args.out.with_suffix(".md").write_text(text)
        print(text)
        return

    eval_seeds = list(range(args.first_eval_seed, args.first_eval_seed + args.eval_seeds))
    jobs = [(sc, ts) for sc in args.scenarios for ts in args.train_seeds]
    rows = []
    with ProcessPoolExecutor(args.jobs) as pool:
        futs = [pool.submit(train_and_eval, sc, ts, args.timesteps, eval_seeds)
                for sc, ts in jobs]
        for (sc, ts), f in zip(jobs, futs):
            rows.extend(f.result())
            print(f"[done] {sc} train seed {ts}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
