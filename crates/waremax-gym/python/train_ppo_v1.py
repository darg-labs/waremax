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

Saving and re-evaluating models: with ``--save-dir DIR`` each trained model is
written to ``DIR/<scenario>_seed<k>.zip`` and a manifest
``<scenario>_seed<k>.json`` to ``--manifest-dir`` (default
``results/ppo_v1_models/``): scenario, reward mode, training seed, timesteps,
the SHA256 of the model file and of its parameters, the evaluation summary,
``pip freeze``, Python, CPU and git commit (see ``model_store.py``). Model
files stay out of git; the manifests are committed. ``--eval-only`` re-runs the
benchmark-seed evaluation of saved models without training and compares each
row with ``--out`` (default ``results/ppo_v1.csv``). It uses the torch thread
count recorded in the manifest (1): with more threads a few episodes take a
different action at a near-tie and their rows change::

    PYTHONPATH=crates/waremax-gym/python python crates/waremax-gym/python/train_ppo_v1.py \\
        --eval-only crates/waremax-gym/python/results/ppo_v1_models/*.json --model-dir DIR
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

RESULTS_DIR = Path(__file__).parent / "results"
MANIFEST_DIR = RESULTS_DIR / "ppo_v1_models"
REWARD_MODE = "routed"  # the registered -v1 default, which these runs use
FIELDS = ["scenario", "env_id", "train_seed", "timesteps", "eval_seed", "service_level_pct",
          "on_time_pct", "throughput_per_hour", "orders_open_overdue", "train_wall_s"]


def _make_env(eid: str, base_seed: int):
    import gymnasium as gym
    from sb3_contrib.common.wrappers import ActionMasker

    import waremax_gym  # noqa: F401  (registers the IDs)

    return ActionMasker(gym.make(eid, base_seed=base_seed).unwrapped,
                        lambda e: e.action_masks())


def evaluate(model, scenario: str, eval_seeds: list[int]) -> list[dict]:
    """Deterministic episodes of ``model`` on ``eval_seeds``; one row per seed."""
    from sb3_contrib.common.maskable.utils import get_action_masks

    from waremax_gym.scenarios import env_id

    eid = env_id(scenario)
    rows = []
    for s in eval_seeds:
        ev = _make_env(eid, s)
        obs, _ = ev.reset(seed=s)
        done, info = False, {}
        while not done:
            action, _ = model.predict(obs, action_masks=get_action_masks(ev), deterministic=True)
            obs, _r, term, trunc, info = ev.step(int(action))
            done = term or trunc
        rows.append({
            "scenario": scenario, "env_id": eid, "eval_seed": s,
            "service_level_pct": round(100 * info["service_level"], 6),
            "on_time_pct": round(100 * info["on_time_rate"], 6),
            "throughput_per_hour": round(info["throughput_per_hour"], 6),
            "orders_open_overdue": info["orders_open_overdue"],
        })
    return rows


def model_name(scenario: str, train_seed: int) -> str:
    return f"{scenario}_seed{train_seed}"


def train_and_eval(scenario: str, train_seed: int, timesteps: int, eval_seeds: list[int],
                   save_dir: Path | None = None, manifest_dir: Path = MANIFEST_DIR,
                   rows_file: str = "ppo_v1.csv"):
    import statistics

    import torch
    from sb3_contrib import MaskablePPO

    from candidate_policy import CandidateScoringPolicy
    from waremax_gym.scenarios import env_id

    torch.set_num_threads(1)
    eid = env_id(scenario)

    env = _make_env(eid, train_seed)
    model = MaskablePPO(CandidateScoringPolicy, env, seed=train_seed, n_steps=512,
                        batch_size=128, verbose=0, policy_kwargs={"hidden": 128})
    t0 = time.perf_counter()
    model.learn(total_timesteps=timesteps, progress_bar=False)
    wall = time.perf_counter() - t0

    rows = []
    for r in evaluate(model, scenario, eval_seeds):
        rows.append({**r, "train_seed": train_seed, "timesteps": timesteps,
                     "train_wall_s": round(wall, 1)})
    if save_dir is not None:
        from model_store import save_model

        sl = [r["service_level_pct"] for r in rows]
        save_model(model, save_dir, manifest_dir, model_name(scenario, train_seed), {
            "script": "train_ppo_v1.py",
            "algorithm": "sb3_contrib.MaskablePPO",
            "policy": "candidate_policy.CandidateScoringPolicy",
            "policy_kwargs": {"hidden": 128},
            "ppo_kwargs": {"n_steps": 512, "batch_size": 128},
            "scenario": scenario, "env_id": eid, "reward_mode": REWARD_MODE,
            "train_seed": train_seed, "timesteps": timesteps,
            "train_wall_s": round(wall, 1),
            "eval": {
                "seeds": [min(eval_seeds), max(eval_seeds)],
                "deterministic": True,
                "service_level_pct_mean": round(statistics.fmean(sl), 6),
                "rows_file": rows_file,
            },
        })
    return rows


def eval_only(manifests: list[Path], model_dir: Path, compare: Path | None,
              eval_seeds: list[int]) -> tuple[list[dict], int]:
    """Re-evaluate saved models; return the rows and the number of rows that differ
    from ``compare`` (every column except ``train_wall_s``, which comes from the
    manifest)."""
    import torch

    from model_store import load_model

    committed = {}
    if compare is not None and compare.exists():
        for r in csv.DictReader(open(compare)):
            committed[(r["scenario"], r["train_seed"], r["eval_seed"])] = r
    rows, mismatches = [], 0
    for mp in manifests:
        model, man = load_model(mp, model_dir)
        # The evaluation depends on torch's intra-op thread count (a different
        # summation order can flip a near-tie between candidates), so evaluate
        # with the thread count the model was evaluated with at training time.
        torch.set_num_threads(man["environment"].get("torch_threads") or 1)
        print(f"[loaded] {man['model_file']} sha256 {man['model_sha256'][:12]}… "
              f"params {man['params_sha256'][:12]}… (trained at {man['environment']['git_commit'][:7]})",
              flush=True)
        for r in evaluate(model, man["scenario"], eval_seeds):
            row = {**r, "train_seed": man["train_seed"], "timesteps": man["timesteps"],
                   "train_wall_s": man["train_wall_s"]}
            rows.append(row)
            ref = committed.get((row["scenario"], str(row["train_seed"]), str(row["eval_seed"])))
            if ref is None:
                continue
            diff = [k for k in FIELDS if k != "train_wall_s" and str(row[k]) != ref[k]
                    and not _same_number(row[k], ref[k])]
            if diff:
                mismatches += 1
                print(f"  MISMATCH {row['scenario']} train seed {row['train_seed']} "
                      f"eval seed {row['eval_seed']}: " +
                      ", ".join(f"{k} {row[k]} vs {ref[k]}" for k in diff), flush=True)
    return rows, mismatches


def _same_number(a, b) -> bool:
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return False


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
    ap.add_argument("--save-dir", type=Path,
                    help="save each trained model here (keep it out of git) and write its "
                         "manifest to --manifest-dir")
    ap.add_argument("--manifest-dir", type=Path, default=MANIFEST_DIR,
                    help="where --save-dir writes the JSON manifests (default %(default)s)")
    ap.add_argument("--eval-only", type=Path, nargs="+", metavar="MANIFEST",
                    help="no training: load the models these manifests describe from "
                         "--model-dir, check their SHA256, re-run the evaluation and compare "
                         "each row with --out")
    ap.add_argument("--model-dir", type=Path,
                    help="--eval-only: directory holding the model files (default --save-dir)")
    ap.add_argument("--eval-out", type=Path,
                    help="--eval-only: also write the re-evaluated rows to this CSV")
    args = ap.parse_args()
    if args.summarize:
        text = summarize(args.out, RESULTS_DIR / "baselines_v1.csv")
        args.out.with_suffix(".md").write_text(text)
        print(text)
        return

    eval_seeds = list(range(args.first_eval_seed, args.first_eval_seed + args.eval_seeds))
    if args.eval_only:
        model_dir = args.model_dir or args.save_dir
        if model_dir is None:
            ap.error("--eval-only needs --model-dir")
        rows, mismatches = eval_only(args.eval_only, model_dir, args.out, eval_seeds)
        if args.eval_out:
            _write(args.eval_out, rows)
        print(f"{len(rows)} rows re-evaluated; {mismatches} differ from {args.out}")
        sys.exit(1 if mismatches else 0)

    jobs = [(sc, ts) for sc in args.scenarios for ts in args.train_seeds]
    rows = []
    with ProcessPoolExecutor(args.jobs) as pool:
        futs = [pool.submit(train_and_eval, sc, ts, args.timesteps, eval_seeds,
                            args.save_dir, args.manifest_dir, args.out.name)
                for sc, ts in jobs]
        for (sc, ts), f in zip(jobs, futs):
            rows.extend(f.result())
            print(f"[done] {sc} train seed {ts}", flush=True)
    _write(args.out, rows)
    print(f"wrote {args.out}")


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
