"""Gymnasium environment ``Waremax/Research-v0`` (experimental).

A thin wrapper over :class:`waremax_gym.research.ResearchSession`: one step is
one experiment or the final submission. See ``docs/research-env.md``.

Action (``Dict``):

- ``op``: 0 = run an experiment, 1 = submit.
- ``policy_kind``: 0 = the scoring rule given by ``weights``; ``k >= 1`` = the
  named policy ``NAMED_POLICIES[k - 1]``.
- ``weights``: the scoring-rule weights, in the order of ``WEIGHTS``
  (``travel``, ``distance``, ``speed``, ``urgency``, ``workload``).
- ``scenario``: index into ``RESEARCH_SCENARIOS`` (experiments only).
- ``seed_index``: the experiment's seed is ``SELECTION_SEEDS[seed_index]``.
- ``direction``: index into ``DIRECTIONS`` (``inconclusive``, ``better``, ``worse``).
- ``interval``: the claimed interval, sorted on read; the estimate is its midpoint.

Observation (``Dict``): ``text`` (the question, then the latest tool result,
printable ASCII), ``budget_left``, ``kpis`` (the latest experiment's service
level %, on-time %, orders completed and throughput per hour; zeros before the
first) and ``question`` (the question index).

Reward: 0 on every step except the one that ends the episode, which returns
the episode reward of :meth:`ResearchSession.result`. A submit ends the
episode (``terminated=True``) unless the claim is malformed, which returns an
error message instead. After ``budget + 20`` steps without a valid submission
the episode is truncated and scored as a submission of the reference with no
claim.
"""

from __future__ import annotations

import string

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from waremax_gym.research import (
    DEFAULT_BUDGET,
    DIRECTIONS,
    N_SEALED,
    NAMED_POLICIES,
    QUESTIONS,
    RESEARCH_SCENARIOS,
    SELECTION_SEEDS,
    WEIGHTS,
    ResearchSession,
)

RESEARCH_ENV_ID = "Waremax/Research-v0"
#: The same environment with ``split="heldout"``: claims are checked on held-out
#: variants of the scenarios (``docs/research-env.md``, "Held-out split").
RESEARCH_HELDOUT_ENV_ID = "Waremax/ResearchHeldout-v0"
#: Characters the text observation may contain.
TEXT_CHARSET = string.printable
TEXT_MAX_LENGTH = 6000
#: Steps allowed beyond the budget before the episode is truncated.
EXTRA_STEPS = 20
#: Range of each scoring-rule weight in the action space.
WEIGHT_RANGE = 10.0


def _ascii(text: str) -> str:
    text = text.encode("ascii", "replace").decode("ascii")
    text = "".join(c if c in TEXT_CHARSET else "?" for c in text)
    return text[:TEXT_MAX_LENGTH] or " "


class ResearchEnv(gym.Env):
    """Run experiments on selection seeds, then submit a policy and a claim that
    the world checks on sealed seeds.

    Args:
        budget: experiments per episode.
        n_sealed: sealed seeds used to verify the claim.
        split: ``"sealed"`` (default) or ``"heldout"`` (see
            :class:`~waremax_gym.research.ResearchSession`).
    """

    metadata = {"render_modes": []}

    def __init__(self, budget: int = DEFAULT_BUDGET, n_sealed: int = N_SEALED,
                 split: str = "sealed"):
        super().__init__()
        self.budget = int(budget)
        self.n_sealed = int(n_sealed)
        self.split = split
        self.max_steps = self.budget + EXTRA_STEPS
        self.action_space = spaces.Dict({
            "op": spaces.Discrete(2),
            "policy_kind": spaces.Discrete(1 + len(NAMED_POLICIES)),
            "weights": spaces.Box(-WEIGHT_RANGE, WEIGHT_RANGE, shape=(len(WEIGHTS),),
                                  dtype=np.float32),
            "scenario": spaces.Discrete(len(RESEARCH_SCENARIOS)),
            "seed_index": spaces.Discrete(len(SELECTION_SEEDS)),
            "direction": spaces.Discrete(len(DIRECTIONS)),
            "interval": spaces.Box(-100.0, 100.0, shape=(2,), dtype=np.float32),
        })
        self.observation_space = spaces.Dict({
            "text": spaces.Text(max_length=TEXT_MAX_LENGTH, min_length=1,
                                charset=TEXT_CHARSET),
            "budget_left": spaces.Box(0, self.budget, shape=(1,), dtype=np.int64),
            "kpis": spaces.Box(0.0, 1e6, shape=(4,), dtype=np.float32),
            "question": spaces.Discrete(len(QUESTIONS)),
        })
        self.session: ResearchSession | None = None
        self._seed_rng = np.random.default_rng(0)

    # ------------------------------------------------------------------ helpers

    def _obs(self, message: str) -> dict:
        s = self.session
        text = s.get_question() + "\n\n" + message
        return {
            "text": _ascii(text),
            "budget_left": np.array([s.budget_left], dtype=np.int64),
            "kpis": self._kpis.copy(),
            "question": int(s.question_index),
        }

    def _policy(self, action) -> str | dict:
        kind = int(action["policy_kind"])
        if kind > 0:
            return NAMED_POLICIES[kind - 1]
        w = np.asarray(action["weights"], dtype=np.float64)
        w = np.clip(w, -WEIGHT_RANGE, WEIGHT_RANGE)
        return {k: float(v) for k, v in zip(WEIGHTS, w)}

    # ------------------------------------------------------------------ API

    def reset(self, *, seed=None, options=None):
        """``seed`` is the episode seed (question ``seed % 10`` and the sealed draw);
        ``options={"question": i}`` overrides the question."""
        super().reset(seed=seed)
        if seed is not None:
            self._seed_rng = np.random.default_rng(seed)
            episode_seed = int(seed)
        else:
            episode_seed = int(self._seed_rng.integers(0, 2**31 - 1))
        question = None if not options else options.get("question")
        self.session = ResearchSession(episode_seed, budget=self.budget, n_sealed=self.n_sealed,
                                       split=self.split)
        self.session.reset(question=question)
        self._kpis = np.zeros(4, dtype=np.float32)
        self._steps = 0
        info = {"episode_seed": episode_seed, "question": self.session.question_index,
                "kind": self.session.question.kind}
        return self._obs("No experiments yet."), info

    def step(self, action):
        if self.session is None:
            raise RuntimeError("call reset() first")
        if self.session.done:
            raise RuntimeError("episode is over; call reset()")
        s = self.session
        self._steps += 1
        info: dict = {}
        op = int(action["op"])
        if op == 0:
            before = s.used
            n_runs = len(s.log)
            msg = s.run_experiment(self._policy(action),
                                   RESEARCH_SCENARIOS[int(action["scenario"])],
                                   SELECTION_SEEDS[int(action["seed_index"])])
            if len(s.log) > n_runs:
                k = s.log[-1]
                self._kpis = np.array([k["service_level_pct"], k["on_time_pct"],
                                       k["orders_completed"], k["throughput_per_hour"]],
                                      dtype=np.float32)
            info["experiment_used_budget"] = s.used > before
        else:
            lo, hi = sorted(float(x) for x in np.asarray(action["interval"], dtype=np.float64))
            direction = DIRECTIONS[int(action["direction"])]
            policy = self._policy(action) if s.question.kind == "search" else None
            msg = s.submit(direction, lo, hi, (lo + hi) / 2.0, policy)
        reward, terminated, truncated = 0.0, False, False
        if s.done:
            terminated = True
        elif self._steps >= self.max_steps:
            truncated = True
            msg += "\nStep limit reached without a valid submission."
        if terminated or truncated:
            res = s.result()
            reward = float(res["reward"])
            info["result"] = res
            msg += "\n" + s._verdict_text() if truncated else ""
        return self._obs(msg), reward, terminated, truncated, info


def register() -> None:
    if RESEARCH_ENV_ID not in gym.registry:
        gym.register(id=RESEARCH_ENV_ID, entry_point="waremax_gym.research_env:ResearchEnv")
    if RESEARCH_HELDOUT_ENV_ID not in gym.registry:
        gym.register(id=RESEARCH_HELDOUT_ENV_ID,
                     entry_point="waremax_gym.research_env:ResearchEnv",
                     kwargs={"split": "heldout"})
