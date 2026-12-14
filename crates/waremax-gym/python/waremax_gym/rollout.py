"""Rollout dispatching: a search-based reference policy built on simulator snapshots.

At every decision with more than one valid action, :class:`RolloutPolicy` asks the
environment for the rollout value of each action (copy the simulator, apply the
action, let a base heuristic play the rest of the horizon, read the service
level) and takes the best one. If no candidate is strictly better than letting
the base heuristic decide, it delegates the decision to the base heuristic, so
on ties it behaves exactly like its base.

This is one-step rollout in the sense of Bertsekas: a policy-improvement step
on top of a base heuristic. With ``samples=0`` it evaluates actions on the
episode's actual future orders, which no causal policy can know; with
``samples=k`` it averages over ``k`` resampled futures and uses only the
present state. Either way it is a strong reference policy, not the optimum.
See ``docs/headroom.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RolloutPolicy:
    """One-step rollout over a base heuristic.

    Args:
        base: heuristic that plays every decision after the evaluated one.
        horizon_s: look-ahead in simulated seconds; ``None`` runs to the end of
            the episode.
        samples: ``0`` for the clairvoyant (true-future) value, ``k > 0`` to
            average over ``k`` resampled futures.
        max_candidates: evaluate only this many candidates, those with the
            shortest estimated travel time to the pickup (``None``: all). The
            base heuristic's own decision is always evaluated as well.
    """

    base: str = "round_robin"
    horizon_s: float | None = None
    samples: int = 0
    max_candidates: int | None = None

    def act(self, env, obs, decision_index: int, episode_seed: int):
        """Take one decision in ``env`` (a ``WaremaxAllocEnv`` built with
        ``snapshots=True``) and return the gym step tuple."""
        valid = np.flatnonzero(obs["action_mask"])
        if len(valid) <= 1:
            # Nothing to choose between: let the base heuristic decide, so its
            # internal state stays in step with a pure base-heuristic run.
            return env.step_heuristic(self.base)
        subset = None
        if self.max_candidates is not None and len(valid) > self.max_candidates:
            cands = env.decision_context()["candidates"]
            order = sorted(range(len(cands)), key=lambda i: (cands[i]["est_travel_s"], i))
            subset = order[: self.max_candidates]
        values, base_value, _ = env.rollout(
            base=self.base,
            horizon_s=self.horizon_s,
            samples=self.samples,
            sample_seed=(episode_seed * 1_000_003 + decision_index) & (2**63 - 1),
            candidates=subset,
        )
        v = np.where(np.isnan(values[valid]), -np.inf, values[valid])
        best = int(np.argmax(v))
        if v[best] > base_value:
            return env.step(int(valid[best]))
        return env.step_heuristic(self.base)

    @property
    def name(self) -> str:
        h = "end" if self.horizon_s is None else f"{self.horizon_s:g}s"
        f = "oracle" if self.samples == 0 else f"{self.samples}futures"
        c = "" if self.max_candidates is None else f",top{self.max_candidates}"
        return f"rollout[{self.base},{h},{f}{c}]"


def run_episode(env, policy: RolloutPolicy, seed: int) -> tuple[dict, int, int]:
    """Run one seeded episode with ``policy``; returns (terminal info, decisions, rollouts)."""
    obs, info = env.reset(seed=seed)
    k = 0
    rollouts = 0
    done = False
    while not done:
        if int(obs["action_mask"].sum()) > 1:
            rollouts += 1
        obs, _, done, _, info = policy.act(env, obs, k, seed)
        k += 1
    return info, k, rollouts
