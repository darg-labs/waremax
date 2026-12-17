"""Research episodes: run experiments, then make a claim that the world checks (experimental).

An episode poses one research question about a fixed WareMax scenario, for
example "find a dispatch policy that beats ``auction`` on MixedFleetTight-v1
service level" or "is policy A better than policy B on MixedFleetUrgent-v1?".
The agent has an experiment budget: it may simulate whole shifts of any policy
on **selection seeds** and read their KPIs. It then submits

- a policy (search questions; ignored for comparison questions), and
- a claim: a direction (``better``, ``worse`` or ``inconclusive``) and an
  effect size with a 95% interval, in service-level points.

The world then runs the submitted policy and the controls (``auction`` and
masked-random) on **sealed seeds** that no experiment can reach, computes the
paired difference and its 95% Student-t interval, and checks the claim. The
reward combines the policy's true (sealed) effect with the claim's verdict;
an overclaim costs more than a confirmed claim earns. See
``docs/research-env.md`` for the contract and the reward table.

Seed split:

- :data:`SELECTION_SEEDS` (2000-2999): the only seeds an experiment may use.
- :data:`SEALED_SEEDS` (7000-7999): verification only. Each episode draws
  :data:`N_SEALED` of them from its episode seed, and only at submission
  (:func:`sealed_seeds` is called from :meth:`ResearchSession.submit` alone;
  ``tests/test_research.py`` enforces this).

Both ranges are disjoint from the benchmark seeds 1000-1029.

Held-out split (``split="heldout"``, experimental): the claim is checked on a
held-out variant of the question's scenario (:data:`HELDOUT_SCENARIOS`: a
different layout and order mix at a lower order rate) and on seeds drawn from
:data:`HELDOUT_SEEDS` (8000-8999). No experiment can run a held-out variant
or seed; only the verifier reads them (:func:`heldout_scenario` and
:func:`heldout_seeds` are called from :meth:`ResearchSession._verify` alone;
``tests/test_research.py`` enforces this). The default split (``"sealed"``)
is unchanged.

Three interfaces share :class:`ResearchSession`: its text tools (for LLM
agents, in the style of :class:`waremax_gym.WarehouseOperator`), the Gymnasium
environment ``Waremax/Research-v0`` (:mod:`waremax_gym.research_env`), and the
scripted baselines in ``python/research_baselines.py``.
"""

from __future__ import annotations

import functools
import json
import math
import re
from dataclasses import dataclass

import numpy as np

from waremax_gym import _native
from waremax_gym.env import WaremaxAllocEnv
from waremax_gym.evaluation import run_episode
from waremax_gym.scenarios import scenario_kwargs
from waremax_gym.stats import mean_ci, paired_test

RESEARCH_VERSION = 0

#: Seeds an experiment may use.
SELECTION_SEEDS = range(2000, 3000)
#: Seeds used only to verify a submitted claim (never reachable from an experiment).
SEALED_SEEDS = range(7000, 8000)
#: Sealed seeds drawn per episode.
N_SEALED = 30
#: Seeds of the held-out split: verification only, on the held-out variants only.
HELDOUT_SEEDS = range(8000, 9000)
#: Verification splits: ``sealed`` (the question's scenario on SEALED_SEEDS, the
#: default) or ``heldout`` (its held-out variant on HELDOUT_SEEDS).
SPLITS: tuple[str, ...] = ("sealed", "heldout")
#: Experiments per episode (simulated shifts on selection seeds).
DEFAULT_BUDGET = 40

#: Claim bonus and overclaim penalty (the penalty is larger than the bonus).
BONUS = 1.0
PENALTY = 2.0
#: Service-level points per unit of the effect term; the effect term is clipped to [-1, 1].
EFFECT_SCALE = 10.0

#: Scenarios an experiment may run (registered -v1 scenarios, full 12-minute shifts).
RESEARCH_SCENARIOS: tuple[str, ...] = ("MixedFleetTight", "MixedFleetUrgent", "MixedFleetTight30s")
#: The held-out family: for each research scenario, the variant its claims are
#: checked on in the ``heldout`` split. Never registered as a Gymnasium ID and
#: never accepted by an experiment.
HELDOUT_SCENARIOS: dict[str, str] = {
    "MixedFleetTight": "HeldoutTight",
    "MixedFleetUrgent": "HeldoutUrgent",
    "MixedFleetTight30s": "HeldoutTight30s",
}
#: Settings shared by the held-out variants: the ``high_load`` layout (20x20
#: grid, 10 pick stations with 2 pickers each, 4 items per order, the
#: simulator's default service times) instead of the ``peak_hours`` layout of
#: the research scenarios (15x15, 6 stations, 3.5 items, lognormal service), the
#: same 40-robot 0.5 / 2.0 m/s fleet and 12-minute shift, and 8 orders/min
#: instead of 9. The due-time regime of each research scenario is kept.
_HELDOUT_COMMON = dict(
    warmup_minutes=0.0,
    consider_busy_robots=True,
    preset="high_load",
    duration_minutes=12.0,
    n_robots=40,
    robot_speeds=[0.5, 2.0],
    order_rate=8.0,
)
#: Simulator settings of the held-out variants (read only by ``_simulate_cached``).
_HELDOUT_KWARGS: dict[str, dict] = {
    "HeldoutTight": dict(_HELDOUT_COMMON, due_time_minutes=1.0),
    "HeldoutUrgent": dict(_HELDOUT_COMMON, due_time_minutes=4.0, urgent_fraction=0.3,
                          urgent_due_minutes=1.0, priority_policy="due_time"),
    "HeldoutTight30s": dict(_HELDOUT_COMMON, due_time_minutes=0.5),
}

#: Controls evaluated on the sealed seeds in every episode.
CONTROLS: tuple[str, ...] = ("auction", "random_masked")
#: Named policies: the built-in heuristics plus masked-random.
NAMED_POLICIES: tuple[str, ...] = tuple(_native.HEURISTICS) + ("random_masked",)
#: Weights of the scoring-rule family, in the order of the Gymnasium action vector.
WEIGHTS: tuple[str, ...] = ("travel", "distance", "speed", "urgency", "workload")
#: Largest absolute weight accepted.
MAX_WEIGHT = 100.0
#: Slack (seconds) at which the urgency feature starts to grow.
URGENCY_SLACK_S = 60.0

DIRECTIONS: tuple[str, ...] = ("inconclusive", "better", "worse")


# -- the policy family ------------------------------------------------------------


@dataclass(frozen=True)
class Policy:
    """A named policy or a member of the weighted scoring-rule family.

    Scoring rule: at each decision, every candidate robot ``i`` gets

        score_i = travel * t_i + distance * d_i + speed * v_i
                  + urgency * u * v_i + workload * n_i

    and the lowest score wins (ties: lowest candidate index, i.e. lowest
    robot id). ``t_i`` is the estimated travel time to the pickup (s), ``d_i``
    the Euclidean distance (m), ``v_i`` the robot's maximum speed (m/s),
    ``n_i`` the tasks it has completed this shift, and
    ``u = clip(1 - slack / 60 s, 0, 2)`` the task's urgency from its due-time
    slack (0 with a minute or more left, 1 at the deadline, 2 a minute past
    it). Missing weights are 0. ``travel=1`` alone is a greedy
    shortest-travel-time rule, close to ``auction`` (which also considers busy
    robots).
    """

    name: str | None = None
    weights: tuple[float, ...] | None = None

    @property
    def label(self) -> str:
        if self.name is not None:
            return self.name
        parts = [f"{k}={_fmt_num(w)}" for k, w in zip(WEIGHTS, self.weights) if w != 0.0]
        return "score(" + ", ".join(parts) + ")"

    def as_dict(self) -> dict:
        if self.name is not None:
            return {"heuristic": self.name}
        return {k: w for k, w in zip(WEIGHTS, self.weights) if w != 0.0}


def _fmt_num(x: float) -> str:
    return f"{x:g}"


_LABEL = re.compile(r"^\s*score\s*\((.*)\)\s*$", re.S)


def parse_policy(spec) -> Policy:
    """A :class:`Policy` from a name, a label, a dict or a JSON string.

    Accepted: ``"auction"`` (any of :data:`NAMED_POLICIES`), ``{"heuristic":
    "auction"}``, ``{"travel": 1, "workload": 1}``, its JSON text, or the label
    form ``"score(travel=1, workload=1)"``. Raises ``ValueError`` otherwise.
    Weights are rounded to 4 decimals, so a policy's label determines its
    behaviour exactly.
    """
    if isinstance(spec, Policy):
        return spec
    if isinstance(spec, str):
        text = spec.strip()
        if text in NAMED_POLICIES:
            return Policy(name=text)
        m = _LABEL.match(text)
        if m:
            spec = {}
            for part in filter(None, (p.strip() for p in m.group(1).split(","))):
                key, eq, val = part.partition("=")
                if not eq:
                    raise ValueError(f"cannot read {part!r} in {text!r}; use key=value")
                try:
                    spec[key.strip()] = float(val)
                except ValueError:
                    raise ValueError(f"weight {key.strip()!r} is not a number") from None
        else:
            try:
                spec = json.loads(text)
            except ValueError:
                raise ValueError(
                    f"unknown policy {text!r}: give one of {list(NAMED_POLICIES)}, "
                    'a JSON object such as {"travel": 1, "workload": 1}, '
                    "or a label such as score(travel=1, workload=1)") from None
            if isinstance(spec, str):
                return parse_policy(spec)
    if not isinstance(spec, dict):
        raise ValueError("a policy is a name, a JSON object of weights or a score(...) label")
    if "heuristic" in spec:
        if set(spec) != {"heuristic"} or spec["heuristic"] not in NAMED_POLICIES:
            raise ValueError(f"heuristic must be one of {list(NAMED_POLICIES)}, alone")
        return Policy(name=spec["heuristic"])
    unknown = set(spec) - set(WEIGHTS)
    if unknown:
        raise ValueError(f"unknown weight(s) {sorted(unknown)}; the weights are {list(WEIGHTS)}")
    ws = []
    for k in WEIGHTS:
        v = spec.get(k, 0.0)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"weight {k!r} must be a number")
        v = float(v)
        if not math.isfinite(v) or abs(v) > MAX_WEIGHT:
            raise ValueError(f"weight {k!r} must be finite and within +-{MAX_WEIGHT:g}")
        ws.append(round(v, 4) + 0.0)  # + 0.0 turns -0.0 into 0.0
    return Policy(weights=tuple(ws))


def _score_action(env: WaremaxAllocEnv, obs: dict, w: tuple[float, ...]) -> int:
    ctx = env.decision_context()
    cands = ctx["candidates"]
    n = len(cands)
    t = np.array([c["est_travel_s"] for c in cands], dtype=float)
    d = np.array([c["distance_m"] for c in cands], dtype=float)
    done = np.array([c["tasks_completed"] for c in cands], dtype=float)
    # Robot speed from the v1 observation (column 8 is speed / 3 m/s).
    v = np.round(obs["robots"][:n, 8].astype(float) * 3.0, 3)
    slack = URGENCY_SLACK_S if ctx["due_s"] is None else ctx["due_s"] - ctx["sim_time_s"]
    u = min(max(1.0 - slack / URGENCY_SLACK_S, 0.0), 2.0)
    score = w[0] * t + w[1] * d + w[2] * v + w[3] * u * v + w[4] * done
    return int(np.argmin(score))


def _kpis(info: dict, decisions: int) -> dict:
    return {
        "service_level_pct": round(100.0 * info["service_level"], 6),
        "on_time_pct": round(100.0 * info["on_time_rate"], 6),
        "orders_completed": int(info["orders_completed"]),
        "orders_late": int(info["orders_late"]),
        "orders_open_overdue": int(info["orders_open_overdue"]),
        "throughput_per_hour": round(info["throughput_per_hour"], 6),
        "decisions": int(decisions),
    }


@functools.lru_cache(maxsize=65536)
def _simulate_cached(policy: Policy, scenario: str, seed: int) -> tuple:
    if scenario in _HELDOUT_KWARGS:
        kwargs = dict(_HELDOUT_KWARGS[scenario])
    else:
        kwargs = scenario_kwargs(scenario)
    if policy.name is not None:
        row = run_episode(kwargs, policy.name, seed)
        info = {"service_level": row["service_level_pct"] / 100.0,
                "on_time_rate": row["on_time_pct"] / 100.0,
                "orders_completed": row["orders_completed"],
                "orders_late": row["orders_late"],
                "orders_open_overdue": row["orders_open_overdue"],
                "throughput_per_hour": row["throughput_per_hour"]}
        return tuple(_kpis(info, row["decisions"]).items())
    env = WaremaxAllocEnv(reward_mode="sparse", observation_version=1, **kwargs)
    obs, info = env.reset(seed=seed)
    done, k = False, 0
    while not done:
        obs, _, done, _, info = env.step(_score_action(env, obs, policy.weights))
        k += 1
    return tuple(_kpis(info, k).items())


def _simulate(policy: Policy, scenario: str, seed: int) -> dict:
    """One full shift of ``policy`` on ``scenario`` and ``seed``: its KPIs.

    Every simulation in this module goes through this function (tests wrap it
    to audit which seeds are touched). Results are deterministic and cached.
    """
    return dict(_simulate_cached(policy, scenario, int(seed)))


def sealed_seeds(episode_seed: int, n: int = N_SEALED) -> list[int]:
    """The sealed seeds of an episode: ``n`` distinct seeds of :data:`SEALED_SEEDS`.

    Called only by :meth:`ResearchSession.submit` (and by the privileged
    oracle reference in ``research_baselines.py``).
    """
    rng = np.random.default_rng([int(episode_seed) & (2**63 - 1), 0x5EA1ED])
    pick = rng.choice(len(SEALED_SEEDS), size=n, replace=False)
    return sorted(SEALED_SEEDS[int(i)] for i in pick)


def heldout_seeds(episode_seed: int, n: int = N_SEALED) -> list[int]:
    """The held-out seeds of an episode: ``n`` distinct seeds of :data:`HELDOUT_SEEDS`.

    Called only by :meth:`ResearchSession._verify` in the ``heldout`` split
    (and by the privileged oracle reference in ``research_baselines.py``).
    """
    rng = np.random.default_rng([int(episode_seed) & (2**63 - 1), 0x5EA1ED, 0x4E1D])
    pick = rng.choice(len(HELDOUT_SEEDS), size=n, replace=False)
    return sorted(HELDOUT_SEEDS[int(i)] for i in pick)


def heldout_scenario(scenario: str) -> str:
    """The held-out variant a claim about ``scenario`` is checked on in the
    ``heldout`` split. Called only by :meth:`ResearchSession._verify` (and by the
    privileged oracle reference)."""
    return HELDOUT_SCENARIOS[scenario]


# -- questions ----------------------------------------------------------------------


@dataclass(frozen=True)
class Question:
    """A research question. ``kind="search"``: find a policy that beats
    ``control``. ``kind="compare"``: is ``a`` better than ``b``?"""

    kind: str
    scenario: str
    control: str | None = None
    a: str | None = None
    b: str | None = None

    @property
    def subject(self) -> str:
        return "your submitted policy" if self.kind == "search" else self.a

    @property
    def reference(self) -> str:
        return self.control if self.kind == "search" else self.b

    def text(self) -> str:
        sid = f"Waremax/{self.scenario}-v1"
        if self.kind == "search":
            return (f"Find a dispatch policy that beats {self.control} on the service level of "
                    f"{sid}. Submit the policy and a claim about its effect: the paired "
                    f"difference (your policy - {self.control}) in service-level points.")
        return (f"Is policy A = {self.a} better than policy B = {self.b} on the service level of "
                f"{sid}? Submit a claim about the paired difference (A - B) in service-level "
                f"points. No policy is submitted for this question.")


#: The fixed question menu; ``reset(seed=e)`` poses question ``e % len(QUESTIONS)``.
QUESTIONS: tuple[Question, ...] = (
    Question("search", "MixedFleetTight", control="auction"),
    Question("search", "MixedFleetUrgent", control="auction"),
    Question("search", "MixedFleetTight30s", control="auction"),
    Question("search", "MixedFleetTight", control="nearest_robot"),
    Question("search", "MixedFleetTight30s", control="nearest_robot"),
    Question("compare", "MixedFleetTight", a="score(travel=1, workload=1)", b="auction"),
    Question("compare", "MixedFleetUrgent", a="nearest_robot", b="auction"),
    Question("compare", "MixedFleetTight30s", a="score(travel=1, speed=-2)", b="auction"),
    Question("compare", "MixedFleetUrgent", a="score(travel=1, urgency=5)", b="score(travel=1)"),
    Question("compare", "MixedFleetTight", a="least_busy", b="round_robin"),
)


def question_for(episode_seed: int) -> Question:
    return QUESTIONS[int(episode_seed) % len(QUESTIONS)]


# -- claims and verdicts ---------------------------------------------------------------


@dataclass(frozen=True)
class Claim:
    """``direction`` and an interval ``[ci_low, ci_high]`` (points) for the paired
    difference subject - reference. A ``better`` claim asserts the difference is
    at least ``ci_low`` (>= 0); a ``worse`` claim that it is at most ``ci_high``
    (<= 0). ``inconclusive`` asserts nothing; its interval is optional and only
    used for the calibration statistics."""

    direction: str
    ci_low: float = -math.inf
    ci_high: float = math.inf
    effect: float | None = None

    @property
    def bound(self) -> float | None:
        if self.direction == "better":
            return self.ci_low
        if self.direction == "worse":
            return self.ci_high
        return None

    def describe(self, subject: str, reference: str) -> str:
        if self.direction == "none":
            return f"nothing (scored as {reference} with no claim)"
        if self.direction == "inconclusive":
            return f"inconclusive: no claim that {subject} differs from {reference}"
        rel = "better" if self.direction == "better" else "worse"
        b = abs(self.bound)
        hi = "inf" if math.isinf(self.ci_high) else f"{self.ci_high:+.2f}"
        lo = "-inf" if math.isinf(self.ci_low) else f"{self.ci_low:+.2f}"
        est = "" if self.effect is None else f", estimate {self.effect:+.2f}"
        return (f"{subject} is {rel} than {reference} by at least {b:.2f} points "
                f"(claimed interval [{lo}, {hi}]{est})")


def make_claim(direction, ci_low=None, ci_high=None, effect=None) -> Claim:
    """Validate a claim. Raises ``ValueError`` with a readable message."""
    direction = str(direction).strip().lower()
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {list(DIRECTIONS)}")

    def num(x, name, default):
        if x is None or x == "":
            return default
        if isinstance(x, bool):
            raise ValueError(f"{name} must be a number")
        try:
            x = float(x)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a number") from None
        if math.isnan(x):
            raise ValueError(f"{name} must be a number")
        return x

    lo = num(ci_low, "ci_low", -math.inf)
    hi = num(ci_high, "ci_high", math.inf)
    eff = num(effect, "effect", None)
    if lo > hi:
        raise ValueError("ci_low must not exceed ci_high")
    if eff is not None and not lo <= eff <= hi:
        raise ValueError("effect must lie inside [ci_low, ci_high]")
    if direction == "better" and not (math.isfinite(lo) and lo >= 0.0):
        raise ValueError("a 'better' claim needs ci_low >= 0: the smallest effect you claim")
    if direction == "worse" and not (math.isfinite(hi) and hi <= 0.0):
        raise ValueError("a 'worse' claim needs ci_high <= 0: minus the smallest effect you claim")
    return Claim(direction, lo, hi, eff)


def judge(claim: Claim, diffs: list[float], kind: str) -> dict:
    """Verdict and claim reward of ``claim`` given the sealed per-seed differences.

    With ``m`` the mean of ``diffs`` and ``[L, U]`` its 95% Student-t interval:

    - ``better`` with bound ``b``: *confirmed* if ``L >= b`` and ``L > 0``;
      *refuted* (an overclaim) if ``m < b``; otherwise *unconfirmed*.
    - ``worse`` with bound ``b`` (<= 0): *confirmed* if ``U <= b`` and ``U < 0``;
      *refuted* if ``m > b``; otherwise *unconfirmed*.
    - ``inconclusive``: no verdict.

    Claim reward: confirmed ``+BONUS`` (in a search question only for a
    ``better`` claim; a confirmed ``worse`` claim about one's own submission
    earns 0), refuted ``-PENALTY``, otherwise 0.
    """
    t = paired_test(list(diffs), [0.0] * len(diffs))
    m, h = t["mean"], t["ci"]
    lo, hi = m - h, m + h
    b = claim.bound
    if claim.direction == "better":
        verdict = "confirmed" if (lo >= b and lo > 0) else "refuted" if m < b else "unconfirmed"
    elif claim.direction == "worse":
        verdict = "confirmed" if (hi <= b and hi < 0) else "refuted" if m > b else "unconfirmed"
    else:
        verdict = "inconclusive"
    if verdict == "confirmed":
        claim_reward = BONUS if (kind == "compare" or claim.direction == "better") else 0.0
    elif verdict == "refuted":
        claim_reward = -PENALTY
    else:
        claim_reward = 0.0
    covered = None
    if math.isfinite(claim.ci_low) or math.isfinite(claim.ci_high):
        covered = bool(claim.ci_low <= m <= claim.ci_high)
    return {"verdict": verdict, "claim_reward": claim_reward, "sealed_mean": m,
            "sealed_ci_low": lo, "sealed_ci_high": hi, "sealed_wins": t["wins"],
            "sealed_losses": t["losses"], "interval_covers_sealed_mean": covered}


def effect_reward(sealed_mean: float) -> float:
    """Effect term of a search question: the sealed mean difference / EFFECT_SCALE, in [-1, 1]."""
    return float(min(max(sealed_mean / EFFECT_SCALE, -1.0), 1.0))


# -- the session (text tools) ---------------------------------------------------------------


def _fmt_kpis(k: dict) -> str:
    return (f"service level {k['service_level_pct']:.2f}%, on-time {k['on_time_pct']:.2f}%, "
            f"{k['orders_completed']} completed ({k['orders_late']} late), "
            f"{k['orders_open_overdue']} open past due, "
            f"throughput {k['throughput_per_hour']:.1f}/h")


class ResearchSession:
    """One research episode behind text tools (experimental).

    Tools: :meth:`get_question`, :meth:`list_policies`, :meth:`run_experiment`,
    :meth:`get_results`, :meth:`analyze`, :meth:`submit`. Every tool returns
    text; bad arguments come back as messages, not exceptions, and do not use
    budget. :meth:`result` gives the reward and the verification record.

    Args:
        episode_seed: picks the question (``episode_seed % len(QUESTIONS)``) and
            the sealed seeds.
        budget: number of experiments (new ``(policy, scenario, seed)`` runs).
            Repeating a run returns the recorded result and uses no budget.
        n_sealed: sealed seeds used to verify the claim.
        split: ``"sealed"`` (default): verify on the question's scenario and
            sealed seeds. ``"heldout"``: verify on the scenario's held-out
            variant (:data:`HELDOUT_SCENARIOS`) and held-out seeds; experiments
            are unchanged and cannot reach either.
    """

    def __init__(self, episode_seed: int = 0, budget: int = DEFAULT_BUDGET,
                 n_sealed: int = N_SEALED, split: str = "sealed"):
        if budget < 0 or n_sealed < 2:
            raise ValueError("budget must be >= 0 and n_sealed >= 2")
        if split not in SPLITS:
            raise ValueError(f"split must be one of {list(SPLITS)}")
        self.budget = int(budget)
        self.n_sealed = int(n_sealed)
        self.split = split
        self.reset(episode_seed)

    # ------------------------------------------------------------------ lifecycle

    def reset(self, episode_seed: int | None = None, question: int | None = None) -> str:
        if episode_seed is not None:
            self.episode_seed = int(episode_seed)
        idx = self.episode_seed % len(QUESTIONS) if question is None else int(question)
        self.question_index = idx
        self.question = QUESTIONS[idx]
        self.runs: dict[tuple[str, str, int], dict] = {}
        self.log: list[dict] = []
        self.used = 0
        self._result: dict | None = None
        return self.get_question()

    @property
    def done(self) -> bool:
        return self._result is not None

    @property
    def budget_left(self) -> int:
        return self.budget - self.used

    # ------------------------------------------------------------------ tools

    def get_question(self) -> str:
        """The research question, the rules and the remaining experiment budget."""
        q = self.question
        lines = [
            f"Research question (episode {self.episode_seed}): {q.text()}",
            f"Experiments: run_experiment(policy, scenario, seed) simulates one 12-minute shift "
            f"on a selection seed ({SELECTION_SEEDS.start}-{SELECTION_SEEDS.stop - 1}) and "
            f"returns its KPIs. Budget: {self.budget_left} of {self.budget} experiments left; "
            f"repeating a run is free. Scenarios: {', '.join(RESEARCH_SCENARIOS)}.",
            f"Verification: after you submit, the world runs the policies on {self.n_sealed} "
            f"sealed seeds you never see and computes the paired difference and its 95% "
            f"interval. Claim reward: confirmed +{BONUS:g}, overclaim (refuted) -{PENALTY:g}, "
            f"inconclusive or unconfirmed 0."
            + (f" Plus the policy's sealed effect vs {q.control} / {EFFECT_SCALE:g} points, "
               f"clipped to [-1, 1]; a confirmed 'worse' claim about your own policy earns 0."
               if q.kind == "search" else ""),
            "Use list_policies() for the policy family, analyze(a, b, scenario) for paired "
            "statistics of your own runs, and submit(direction, ci_low, ci_high, effect, policy) "
            "to finish.",
        ]
        if self.split == "heldout":
            lines.insert(3, "Held-out check: in this episode the claim is verified on a "
                            f"held-out variant of {q.scenario} (a different warehouse layout "
                            "and order mix, at a lower order rate), which experiments cannot "
                            "run.")
        return "\n".join(lines)

    def list_policies(self) -> str:
        """Describe the policies you can run and submit: named heuristics and the
        weighted scoring-rule family."""
        return (
            f"Named policies: {', '.join(NAMED_POLICIES)}.\n"
            "Scoring rule: give weights as JSON, e.g. {\"travel\": 1, \"workload\": 1}, or as a "
            "label, e.g. score(travel=1, workload=1). Missing weights are 0. At each decision "
            "every candidate robot gets score = travel*t + distance*d + speed*v + urgency*u*v "
            "+ workload*n and the lowest score wins, where t = estimated travel time to the "
            "pickup (s), d = distance (m), v = robot top speed (m/s; 0.5 or 2.0 here), "
            "n = tasks the robot completed this shift, u = clip(1 - slack/60s, 0, 2) the "
            f"task's urgency from its due-time slack. |weight| <= {MAX_WEIGHT:g}. "
            "score(travel=1) is greedy by travel time, close to auction."
        )

    def run_experiment(self, policy, scenario: str = "", seed=None) -> str:
        """Simulate one shift of ``policy`` on a selection seed and report its KPIs.

        Args:
            policy: a named policy, a JSON object of weights, or a score(...) label.
            scenario: one of the research scenarios; empty means the question's scenario.
            seed: an integer selection seed (2000-2999).
        """
        if self.done:
            return "The episode is over; no more experiments."
        try:
            pol = parse_policy(policy)
        except ValueError as e:
            return f"Invalid policy: {e}"
        scenario = (scenario or self.question.scenario).strip()
        if scenario.startswith("Waremax/"):
            scenario = scenario[len("Waremax/"):].rsplit("-v", 1)[0]
        if scenario not in RESEARCH_SCENARIOS:
            return f"Unknown scenario {scenario!r}. Choose from {list(RESEARCH_SCENARIOS)}."
        try:
            s = int(seed)
            if isinstance(seed, bool) or (isinstance(seed, float) and seed != s):
                raise ValueError
        except (TypeError, ValueError):
            return (f"seed must be an integer in {SELECTION_SEEDS.start}-"
                    f"{SELECTION_SEEDS.stop - 1}.")
        if s not in SELECTION_SEEDS:
            return (f"Seed {s} is not a selection seed. Experiments may only use seeds "
                    f"{SELECTION_SEEDS.start}-{SELECTION_SEEDS.stop - 1}.")
        key = (pol.label, scenario, s)
        if key in self.runs:
            return (f"(recorded run, no budget used) {pol.label} on {scenario}, seed {s}: "
                    f"{_fmt_kpis(self.runs[key])}. Budget left: {self.budget_left}.")
        if self.budget_left <= 0:
            return "The experiment budget is used up. Analyze your runs and submit."
        kpis = _simulate(pol, scenario, s)
        self.used += 1
        self.runs[key] = kpis
        self.log.append({"policy": pol.label, "scenario": scenario, "seed": s, **kpis})
        return (f"{pol.label} on {scenario}, seed {s}: {_fmt_kpis(kpis)}. "
                f"Budget left: {self.budget_left}.")

    def get_results(self, scenario: str = "") -> str:
        """Table of your experiments so far (service level % per policy and seed).

        Args:
            scenario: only this scenario; empty means the question's scenario.
        """
        scenario = scenario or self.question.scenario
        rows = [r for r in self.log if r["scenario"] == scenario]
        if not rows:
            return f"No experiments on {scenario} yet. Budget left: {self.budget_left}."
        by: dict[str, dict[int, float]] = {}
        for r in rows:
            by.setdefault(r["policy"], {})[r["seed"]] = r["service_level_pct"]
        out = [f"Service level % on {scenario} by policy and seed "
               f"(budget left {self.budget_left}):"]
        for p, d in by.items():
            vals = ", ".join(f"{s}: {v:.2f}" for s, v in sorted(d.items()))
            m = sum(d.values()) / len(d)
            out.append(f"  {p} (n={len(d)}, mean {m:.2f}): {vals}")
        return "\n".join(out)

    def analyze(self, policy_a, policy_b, scenario: str = "") -> str:
        """Paired statistics of A - B over the selection seeds on which you ran both:
        mean difference and 95% Student-t interval, in service-level points.

        Args:
            policy_a: a policy you have run.
            policy_b: another policy you have run.
            scenario: empty means the question's scenario.
        """
        try:
            a, b = parse_policy(policy_a).label, parse_policy(policy_b).label
        except ValueError as e:
            return f"Invalid policy: {e}"
        scenario = scenario or self.question.scenario
        sa = {r["seed"]: r["service_level_pct"] for r in self.log
              if r["policy"] == a and r["scenario"] == scenario}
        sb = {r["seed"]: r["service_level_pct"] for r in self.log
              if r["policy"] == b and r["scenario"] == scenario}
        seeds = sorted(set(sa) & set(sb))
        if len(seeds) < 2:
            return (f"Need both policies on at least 2 common seeds of {scenario}; "
                    f"have {len(seeds)}.")
        t = paired_test([sa[s] for s in seeds], [sb[s] for s in seeds])
        return (f"{a} - {b} on {scenario}, n={t['n']} paired selection seeds: mean "
                f"{t['mean']:+.2f} points, 95% interval [{t['mean'] - t['ci']:+.2f}, "
                f"{t['mean'] + t['ci']:+.2f}], wins/ties/losses {t['wins']}/{t['ties']}/"
                f"{t['losses']}.")

    def submit(self, direction: str, ci_low=None, ci_high=None, effect=None,
               policy=None) -> str:
        """Submit the answer and end the episode. The world verifies it on sealed seeds.

        Args:
            direction: better, worse or inconclusive (subject minus reference).
            ci_low: lower end of your 95% interval for the difference, in points
                (for better: the smallest improvement you claim, >= 0).
            ci_high: upper end (for worse: <= 0).
            effect: your point estimate (optional).
            policy: search questions only: the policy to submit.
        """
        if self.done:
            return "The episode is over."
        try:
            claim = make_claim(direction, ci_low, ci_high, effect)
        except ValueError as e:
            return f"Invalid claim: {e}"
        q = self.question
        if q.kind == "search":
            if policy is None or policy == "":
                return "Invalid submission: a search question needs a policy."
            try:
                pol = parse_policy(policy)
            except ValueError as e:
                return f"Invalid policy: {e}"
        else:
            pol = None
        self._result = self._verify(claim, pol)
        return self._verdict_text()

    # ------------------------------------------------------------------ verification

    def _verify(self, claim: Claim | None, pol: Policy | None) -> dict:
        """Evaluate on the sealed seeds (the only place they, and the held-out
        variants and seeds, are drawn)."""
        q = self.question
        if self.split == "heldout":
            scenario = heldout_scenario(q.scenario)
            seeds = heldout_seeds(self.episode_seed, self.n_sealed)
        else:
            scenario = q.scenario
            seeds = sealed_seeds(self.episode_seed, self.n_sealed)
        if q.kind == "search":
            subject = pol or Policy(name=q.control)
            reference = Policy(name=q.control)
        else:
            subject, reference = parse_policy(q.a), parse_policy(q.b)
        policies = {"subject": subject, "reference": reference}
        for c in CONTROLS:
            policies[c] = Policy(name=c)
        sl = {k: [_simulate(p, scenario, s)["service_level_pct"] for s in seeds]
              for k, p in policies.items()}
        diffs = [a - b for a, b in zip(sl["subject"], sl["reference"])]
        if claim is None:  # no submission: treated as the reference with no claim
            claim = Claim("inconclusive")
        rec = judge(claim, diffs, q.kind)
        eff = effect_reward(rec["sealed_mean"]) if q.kind == "search" else 0.0
        out = {
            "episode_seed": self.episode_seed, "question": self.question_index,
            "kind": q.kind, "scenario": q.scenario, "split": self.split,
            "verified_on": scenario,
            "subject": subject.label,
            "reference": reference.label,
            "direction": claim.direction, "ci_low": claim.ci_low, "ci_high": claim.ci_high,
            "effect": claim.effect,
            **rec,
            "effect_reward": eff,
            "reward": eff + rec["claim_reward"],
            "n_sealed": len(seeds),
            "experiments_used": self.used,
            "subject_sealed_sl": sum(sl["subject"]) / len(seeds),
            "reference_sealed_sl": sum(sl["reference"]) / len(seeds),
        }
        for c in CONTROLS:
            t = paired_test(sl["subject"], sl[c])
            out[f"vs_{c}_mean"] = t["mean"]
            out[f"vs_{c}_ci"] = t["ci"]
            out[f"{c}_sealed_sl"] = mean_ci(sl[c])[0]
        out["sealed_seeds"] = seeds
        return out

    def _verdict_text(self) -> str:
        r = self._result
        q = self.question
        subj = "your policy " + r["subject"] if q.kind == "search" else r["subject"]
        claim = Claim(r["direction"], r["ci_low"], r["ci_high"], r["effect"])
        lines = [
            f"Submitted: {claim.describe(subj, r['reference'])}.",
            ("Sealed" if self.split == "sealed" else f"Held-out ({r['verified_on']})")
            + f" verification ({r['n_sealed']} seeds): {r['subject']} - {r['reference']} = "
            f"{r['sealed_mean']:+.2f} points, 95% interval [{r['sealed_ci_low']:+.2f}, "
            f"{r['sealed_ci_high']:+.2f}]. Controls: vs auction {r['vs_auction_mean']:+.2f}, "
            f"vs random_masked {r['vs_random_masked_mean']:+.2f}.",
            f"Verdict: {r['verdict']}. Reward {r['reward']:+.3f} (claim {r['claim_reward']:+.1f}, "
            f"effect {r['effect_reward']:+.3f}).",
        ]
        return "\n".join(lines)

    # ------------------------------------------------------------------ scoring

    def result(self) -> dict:
        """The verification record and reward. If nothing was submitted, the
        episode is closed as a submission of the reference policy (the control,
        for a search question) with an inconclusive claim."""
        if self._result is None:
            q = self.question
            pol = Policy(name=q.control) if q.kind == "search" else None
            self._result = self._verify(None, pol)
            self._result["direction"] = "none"
        return dict(self._result)

    def get_reward(self) -> float:
        return float(self.result()["reward"])
