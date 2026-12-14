"""GRPO on the WareMax operator environment with TRL's ``environment_factory``.

UNTESTED IN CI: this script needs a GPU-backed TRL install (``pip install trl``,
transformers >= 5.2) and a tool-calling chat model; it has not been run to
produce any reported number. CI checks only the environment contract it relies
on (see tests/test_trl_env.py). ``environment_factory`` is marked experimental in
TRL itself.

    pip install ./crates/waremax-gym "trl>=1.20"
    python integrations/trl/grpo_example.py --model Qwen/Qwen3-1.7B
"""

from __future__ import annotations

import argparse

from datasets import Dataset
from trl import GRPOConfig, GRPOTrainer

from waremax_trl import WarehouseOperatorEnv

SYSTEM = (
    "You operate a robotic warehouse through tools. Inspect the pending decision with "
    "get_state, then dispatch robots with assign_task, defer_task or advance_time. "
    "Call finish when you are done."
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--scenario", default="StandardTight")
    ap.add_argument("--train-seeds", type=int, default=256, help="episodes use seeds 0..N-1")
    ap.add_argument("--output-dir", default="waremax-grpo")
    args = ap.parse_args()

    # Training seeds start at 0; keep 1000+ for evaluation, as in docs/baselines.md.
    rows = [
        {
            "prompt": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": "Run this shift."},
            ],
            "seed": seed,
            "scenario": args.scenario,
        }
        for seed in range(args.train_seeds)
    ]
    trainer = GRPOTrainer(
        model=args.model,
        args=GRPOConfig(output_dir=args.output_dir, max_completion_length=4096),
        train_dataset=Dataset.from_list(rows),
        environment_factory=WarehouseOperatorEnv,
    )
    trainer.train()


if __name__ == "__main__":
    main()
