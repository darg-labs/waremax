# Environment contract

This page specifies the WareMax reinforcement-learning environment as implemented
in [`crates/waremax-rl`](../crates/waremax-rl) (Rust) and
[`crates/waremax-gym`](../crates/waremax-gym) (PyO3 bindings and the
`waremax_gym` Python package). Everything below is read from that code; file
references point at the definitions.

- [Task](#task)
- [Environment IDs and scenarios](#environment-ids-and-scenarios)
- [Decision points](#decision-points)
- [Observation space](#observation-space)
- [Action space and masking](#action-space-and-masking)
- [Rewards](#rewards)
- [Episode end: termination and truncation](#episode-end-termination-and-truncation)
- [Variable time between decisions and discounting](#variable-time-between-decisions-and-discounting)
- [`info` keys](#info-keys)
- [Evaluation KPIs](#evaluation-kpis)
- [Seeds and determinism](#seeds-and-determinism)
- [Snapshots and rollout](#snapshots-and-rollout)
- [Known limitations](#known-limitations)

## Task

A fleet of robots serves pick tasks in a grid warehouse. Orders arrive as a
Poisson stream; each order line becomes a pick task that needs a robot to drive
to the item's storage location and carry it to a pick station, where it queues
for service. The agent controls one lever: **task allocation**, i.e. which idle
robot gets the next pending task. Station assignment, batching, prioritisation,
routing and traffic control stay with the simulator's configured policies.

The simulator is event-driven, so the agent is consulted only when an
allocation decision is due. The environment is a semi-Markov decision process
(SMDP): one `step` is one allocation decision, and the simulated time between
consecutive decisions varies.

## Environment IDs and scenarios

`import waremax_gym` registers one Gymnasium ID per scenario
([`scenarios.py`](../crates/waremax-gym/python/waremax_gym/scenarios.py)):

| ID | Preset | Horizon | Due time | Overrides | Role |
|---|---|---|---|---|---|
| `Waremax/Quick-v0` | `quick` (5x5 grid, 3 robots) | 10 min | preset default | none | smoke test, not a benchmark tier |
| `Waremax/StandardModerate-v0` | `standard` (10x10 grid, 10 robots) | 15 min | 3 min | none | benchmark |
| `Waremax/StandardTight-v0` | `standard` | 15 min | 2 min | none | benchmark |
| `Waremax/PeakTight-v0` | `peak_hours` (15x15 grid, 20 robots) | 12 min | 2 min | none | benchmark |
| `Waremax/Congested-v0` | `standard` | 15 min | 4 min | 12 robots, 5 orders/min, node capacity 1, edge capacity 2 | benchmark |
| `Waremax/MixedFleetUrgent-v1` | `peak_hours` | 12 min | 4 min; 30% urgent at 1 min | v1 common (below), 9 orders/min, `urgent_fraction=0.3`, `priority_policy="due_time"` | benchmark (v1) |
| `Waremax/MixedFleetTight-v1` | `peak_hours` | 12 min | 1 min | v1 common, 9 orders/min | benchmark (v1) |
| `Waremax/MixedFleetTightPeak-v1` | `peak_hours` | 12 min | 1 min | v1 common, 12 orders/min | benchmark (v1) |
| `Waremax/MixedFleetTight30s-v1` | `peak_hours` | 12 min | 0.5 min | v1 common, 9 orders/min | benchmark (v1, hard band) |

`import waremax_gym` also registers `Waremax/Research-v0` (experimental), a
different kind of environment built on these scenarios: the agent runs
experiments on selection seeds and submits a policy and a claim that the
world checks on sealed seeds. Its contract is in
[`research-env.md`](research-env.md), not on this page.

**v1 common settings:** 40 robots alternating between 0.5 and 2.0 m/s
(`robot_speeds=[0.5, 2.0]`), `consider_busy_robots=True` (so `auction` and
`workload_balanced` also weigh busy robots), and `observation_version=1`
([v1 layout](#observation-space)). The v1 scenarios were selected by a
documented rule (amended once, after the sweep) from a sweep of 40 candidates
([`headroom.md`](headroom.md)); their measured baselines are in
[`baselines.md`](baselines.md#v1-baselines). For new work, report the v1
scenarios.

All scenarios use zero warm-up. The four v0 benchmark scenarios are the ones behind
the committed experiment grid in `crates/waremax-gym/python/results/` (named
`standard_mod`, `standard_tight`, `peak_tight` and `congested` there).
[`docs/baselines.md`](baselines.md) gives measured heuristic and random-policy
performance for each; use those numbers rather than the names to judge
difficulty. In short, on v0 masked-random is statistically indistinguishable
from the best heuristic in all four scenarios, so they separate bad dispatching
from reasonable dispatching but not reasonable from good. On v1 the best
heuristic is 10–33 points above masked-random, at 91%, 76%, 50% and (on the
hard MixedFleetTight30s) 29% service level. MixedFleetTight30s-v1 was added
later by a separate sweep stage under the same rule
([`headroom.md`](headroom.md#a-hard-band-stage-3)); it has MixedFleetTight-v1's
dynamics and order stream with a 30-second due time.

The registered IDs use `reward_mode="routed"`. Every constructor argument of
`WaremaxAllocEnv` can be overridden through `gym.make`, e.g.
`gym.make("Waremax/StandardTight-v0", reward_mode="dense")`, but a run with
overrides is no longer the registered benchmark and should be reported as such.

**Versioning.** The version suffix is bumped whenever a change would alter
trajectories for a fixed seed and action sequence: scenario parameters,
observation or reward definitions, or simulator dynamics. The `-v1` IDs are new
scenarios with a new observation layout, not a replacement: every `-v0` ID keeps
its parameters, observation and trajectories, and tests check that the new
simulator options default to the v0 behaviour.

## Decision points

A decision is due whenever the simulator runs a dispatch round
(`SimEvent::DispatchTasks`, in
[`handlers.rs`](../crates/waremax-sim/src/handlers.rs)). Dispatch rounds are
scheduled when an order arrives, when a robot finishes service at a station, when
charging or maintenance ends, and during deadlock resolution. In a round,
the pending tasks are ordered by the configured priority policy and offered one at
a time to the allocation policy, which for the RL env is
[`RlPolicy`](../crates/waremax-rl/src/policy.rs).

A task is put to the agent only if at least one robot is **available**: idle,
with no current task, not failed and not due for maintenance
(`Robot::is_available`). If no robot is available the agent is not consulted and
the task simply stays pending. Every observation the agent sees therefore has at
least one valid action.

Several decisions can occur at the same simulated time, one per pending task in
the round.

## Observation space

```python
Dict({
    "robots":      Box(-1.0, 1.0, shape=(64, 8), dtype=float32),
    "task":        Box(-1.0, 1.0, shape=(6,),    dtype=float32),
    "action_mask": Box(0, 1,       shape=(64,),   dtype=int8),
})
```

Built by `build_observation` in
[`observation.rs`](../crates/waremax-rl/src/observation.rs).

**`robots`.** Row `i` describes candidate robot `i`. Candidates are the available
robots, sorted by robot id. Rows past the number of candidates are zero. Features
per row (all clamped to the box bounds):

| Column | Feature | Scaling |
|---|---|---|
| 0 | Euclidean distance from the robot's node to the task's pickup node | metres / 50, clamped to [0, 1] |
| 1 | battery state of charge | already in [0, 1] |
| 2 | number of tasks queued on the robot | / 10, clamped to [0, 1] |
| 3 | availability flag | always 1 for a candidate row |
| 4 | tasks the robot has completed this episode | / 100, clamped to [0, 1] |
| 5 | x offset of the robot from the pickup node | metres / 50, clamped to [-1, 1] |
| 6 | y offset of the robot from the pickup node | metres / 50, clamped to [-1, 1] |
| 7 | total distance the robot has driven this episode | metres / 1000, clamped to [0, 1] |

**`task`.** Features of the task being allocated:

| Index | Feature | Scaling |
|---|---|---|
| 0 | time until the order's due time | minutes / 120, clamped to [-1, 1]; 0 if the order has no due time |
| 1 | quantity | / 10, clamped to [0, 1] |
| 2 | pending (unassigned) tasks, including this one | / 50, clamped to [0, 1] |
| 3 | number of candidates | / 64 |
| 4 | current simulated time | seconds / 7200, clamped to [0, 1] |
| 5 | queue length at the task's destination station | / 10, clamped to [0, 1] |

The scales are fixed constants, not tuned per scenario. Several features saturate
in some scenarios; for example distance saturates beyond 50 m.

**`action_mask`.** 1 for the rows holding a real candidate, 0 elsewhere.

**v1 layout (the `-v1` IDs).** The `-v1` environments use
`observation_version=1`, which appends columns that the v1 scenarios make
decision-relevant (`ObsVersion::V1` in `observation.rs`). The first 8 robot
columns and 6 task columns are exactly the v0 layout.

```python
Dict({
    "robots":      Box(-1.0, 1.0, shape=(64, 10), dtype=float32),
    "task":        Box(-1.0, 1.0, shape=(7,),     dtype=float32),
    "action_mask": Box(0, 1,       shape=(64,),    dtype=int8),
})
```

| Where | Feature | Scaling |
|---|---|---|
| `robots[:, 8]` | the robot's maximum speed | m/s / 3, clamped to [0, 1] |
| `robots[:, 9]` | estimated travel time to the pickup (`est_travel_s` in the context) | seconds / 120, clamped to [0, 1] |
| `task[6]` | time until the order's due time | minutes / 5, clamped to [-1, 1]; 0 without a due time |

Without these, a v0 observation cannot tell a 0.5 m/s robot from a 2 m/s one,
and its due-time feature (scaled by 120 minutes) barely separates a 1-minute
order from a 4-minute one. `gym.make(id, observation_version=0)` gives a v1
scenario with the v0 layout; the layout never changes dynamics.

**Raw context.** `env.unwrapped.decision_context()` returns the same decision
unnormalised: simulated time, task and order ids, due time, quantity, pickup
node, destination station and its queue, per-candidate robot id, distance, a
lower bound on travel time, queue length and battery, plus up to 32 open orders
sorted by due time. Candidate `i` in the context is action `i`. The context is
not part of the observation space; it exists for text and tool interfaces (see
[`llm-agents.md`](llm-agents.md)) and for debugging.

**Terminal observation.** The observation returned with `terminated=True` is all
zeros, with an all-zero mask.

## Action space and masking

`Discrete(64)`: the index of a candidate row. Use the mask, either via
`obs["action_mask"]` or `env.unwrapped.action_masks()`. The latter is the hook
that sb3-contrib's `MaskablePPO` looks for.

An action whose mask entry is 0 is not an error. It allocates **no robot**: the
task stays pending and is offered again at the next dispatch round.
`info["invalid_action"]` is `True` for that step. There is no explicit penalty,
but the delay shows up in the reward through lateness and throughput.

The raw extension (`waremax_gym.WaremaxEnv`) has two more actions that the
Gymnasium env does not expose: `step_noop()` (deliberately allocate nothing) and
`step_heuristic(name)` (let a built-in heuristic make this decision). Delegating
every decision to a heuristic reproduces the pure heuristic run exactly; this is
tested in
[`crates/waremax-rl/tests/heuristics.rs`](../crates/waremax-rl/tests/heuristics.rs).

## Rewards

Rewards are defined in [`reward.rs`](../crates/waremax-rl/src/reward.rs) and
[`policy.rs`](../crates/waremax-rl/src/policy.rs). The reward returned by
`step(a_k)` covers the simulated interval from decision `k` to decision `k+1`, or
to the end of the episode for the last step. It is computed as the change in
cumulative world aggregates over that interval. `reset` returns no reward.

Aggregates, cumulative from the start of the episode:

- `C`: orders completed.
- `L`: completed orders whose completion time is after their due time.
- `Λ`: total lateness of those late orders, in seconds.
- `P`: pending (unassigned) tasks at the end of the interval. This is a level, not
  a cumulative count.
- `W`: attributed robot-assignment wait over completed tasks, in seconds
  (attribution modes only).
- `T`: attributed travel-to-pickup time over completed tasks, in seconds
  (attribution modes only).
- `U`: attributed congestion wait plus station-queue time over completed tasks, in
  seconds (`attribution_full` only).

`Δ` denotes the change over the interval. With the default weights
(`RewardConfig::default()`; the weights are not settable from Python):

| Mode | Reward for `step(a_k)` |
|---|---|
| `sparse` | `1.0·ΔC − 2.0·ΔL` |
| `dense` (default of `WaremaxAllocEnv`) | `1.0·ΔC − 2.0·ΔL − 0.1·ΔΛ/60 − 0.01·P` |
| `attribution` | `1.0·ΔC − 0.2·ΔW/60 − 0.1·ΔT/60` |
| `attribution_full` | `1.0·ΔC − 0.2·(ΔW + ΔU)/60 − 0.1·ΔT/60` |
| `routed` (default of the registered IDs) | `1.0·ΔC − 2.0·ΔL − c(a_k)` |

For `routed`, `c(a) = 0.1·d/(v·60) + 0.1·q`. Here `d` is the Euclidean distance in
metres from the chosen robot to the pickup node, `v` is the robot's maximum speed
in m/s, and `q` is the number of tasks already queued on the chosen robot. If no
robot is allocated, `c(a) = 0`. The cost is charged to the step whose action
incurred it. Exception: the cost of the very last decision of an episode is not
charged (the terminal reward is `1.0·ΔC − 2.0·ΔL` only).

Notes:

- Every term is built from order and task aggregates (counts and sums), so the
  reward does not depend on hash-map iteration order.
- Completions and lateness are credited when an order *completes*. In `sparse`,
  `routed` and the attribution modes, an order that is still open at the end of
  the episode contributes nothing, however overdue it is. `dense` sees open work
  only through `P`.
- In the attribution modes, `W`, `T` and `U` come from the simulator's per-task
  delay attribution and are credited when the task completes. That can be several
  decisions after the decision that caused the delay.
- The reward is a training signal. Report benchmark results with the KPIs below,
  not with returns: returns are not comparable across reward modes.

## Episode end: termination and truncation

The episode ends when the simulated clock reaches the scenario horizon
(`duration_minutes`). That step returns `terminated=True, truncated=False`, and
its `info` carries the end-of-episode KPIs. A fixed-length shift is part of the
task definition, which is why this is termination rather than truncation: there is
no value beyond the horizon to bootstrap from, because the KPIs are evaluated at
the horizon. The time remaining is observable through `task[4]` (time / 7200 s)
together with the known horizon.

The environment never returns `truncated=True`. If you wrap it in a
`TimeLimit`, the truncation comes from that wrapper, not from the task.

If a scenario produced no decisions at all, `reset` raises `RuntimeError` rather
than return a terminal first observation. The registered scenarios always produce
decisions.

## Variable time between decisions and discounting

`info["sim_time_s"]` is the simulated time of the decision the agent now faces;
at the end of an episode it is the horizon. `reset` returns it too. The gap
`Δt_k = sim_time_s[k+1] − sim_time_s[k]` varies widely. It is zero for decisions
in the same dispatch round and can be tens of seconds when the fleet is busy.

Consequences:

- A per-step discount `γ` (as used by PPO and DQN by default) discounts by number
  of *decisions*, not by elapsed time. Busy periods produce more decisions, so
  they are discounted more steeply in wall-clock terms. With v0 episodes of about
  60 to 5,000 decisions on average, depending on scenario and policy (see the `decisions` column in
  [`results/baselines_v0.csv`](../crates/waremax-gym/python/results/baselines_v0.csv)),
  `γ = 0.99` looks roughly 100 decisions ahead.
- For SMDP-correct discounting, discount each transition by `γ^(Δt_k/τ)` for a
  time constant `τ` of your choice, using the `sim_time_s` values. The reward of a
  step is the undiscounted sum of everything that happened within its interval.
- The committed PPO results use stable-baselines3 defaults: a per-decision
  `γ = 0.99`, with no time-based discounting.

## `info` keys

Every step (and `reset`):

| Key | Meaning |
|---|---|
| `sim_time_s` | simulated time of the next decision (horizon at the end) |
| `completed_delta`, `late_delta` | `ΔC`, `ΔL` over the step's interval |
| `lateness_delta_s` | `ΔΛ` over the interval |
| `pending` | pending tasks at the end of the interval |
| `prev_choice` | robot id the previous action allocated, or `None` (see [limitations](#known-limitations)) |
| `errored` | `True` only if the simulator panicked; the episode then ends |
| `invalid_action` | `True` if the action was not a valid candidate (step only) |
| `episode_seed` | simulator seed of the episode (reset only) |

On the terminal step, the KPIs listed below are added.

## Evaluation KPIs

The terminal `info` carries the simulator's end-of-episode report:

| Key | Definition |
|---|---|
| `on_time_rate` | completed orders that met their due time ÷ completed orders, in [0, 1] (`1 − sla_miss_rate`; 0 if nothing completed) |
| `service_level` | completed orders that met their due time ÷ (completed orders + open orders whose due time has passed at the horizon), in [0, 1] |
| `orders_completed`, `orders_late` | counts over the episode |
| `orders_open`, `orders_open_overdue` | incomplete orders at the horizon, and those already past due |
| `p95_lateness_s` | 95th percentile of (completion − due) over completed orders |
| `avg_cycle_time_s`, `p95_cycle_time_s` | order cycle time (arrival to completion) |
| `throughput_per_hour` | completed orders per simulated hour |
| `robot_utilization` | fleet utilisation |

`on_time_rate` is the headline metric of the committed results and the baseline
tables. It only counts orders that completed, so a policy that leaves hard orders
unserved can raise it. Always read it together with `throughput_per_hour`, or use
`service_level`, which also charges orders still open past their due time.

## Seeds and determinism

**What a seed controls.** `reset(seed=s)` runs the simulator with seed `s`. All
stochastic inputs come from one ChaCha8 generator seeded from `s`
([`rng.rs`](../crates/waremax-core/src/rng.rs)): order inter-arrival times,
lines per order, SKU choice and quantities, initial inventory placement, and
repair durations when failures are enabled. Station service times are
deterministic functions of the item count. Together with the scenario, `s` fixes
the exogenous inputs; the trajectory then depends only on the actions.

**Unseeded resets.** `reset()` with no seed draws the episode seed from a NumPy
generator. That generator is seeded by the constructor's `base_seed` (default 0)
and re-seeded by every explicit `reset(seed=s)`. A run is therefore reproducible
from its first seed, as Gymnasium expects. `info["episode_seed"]` records the seed
actually used.

**What is byte-identical.** The same build of WareMax on the same platform, given
the same scenario, seed and action sequence, produces identical observations,
rewards, `info` and final report, down to the bit. The simulator is
single-threaded per episode. Iteration over hash maps is canonicalised (sorted by
id) wherever it affects behaviour. The agent and the simulator worker thread
exchange messages in a strict one-at-a-time handshake. This holds within one
process, across environment instances and across processes, and is tested by:

- [`crates/waremax-rl/tests/determinism.rs`](../crates/waremax-rl/tests/determinism.rs):
  within one env, across fresh envs, across presets, the attribution and routed
  modes, and reset mid-episode;
- [`crates/waremax-rl/tests/heuristics.rs`](../crates/waremax-rl/tests/heuristics.rs):
  delegated heuristics match pure heuristic runs bit-for-bit;
- [`crates/waremax-gym/python/tests/`](../crates/waremax-gym/python/tests): the
  same properties through the Python bindings, plus replay of LLM-operator action
  logs.

**What is not guaranteed.**

- *Across platforms, architectures or compiler versions:* not tested. CI runs
  Linux x86-64 only. The simulator samples its distributions (e.g. exponential
  inter-arrival times) through `libm` functions such as `ln` and `exp`, whose
  last-bit results can differ between platforms. Treat results from other platforms as
  statistically, not bitwise, comparable.
- *Across WareMax versions:* only within one env version. A change that alters
  trajectories bumps the `-vN` suffix.
- *Learning runs:* simulator determinism does not make training deterministic.
  PyTorch kernels, thread counts and library versions all affect a PPO run.
  Report several training seeds, as the committed results do.

## Snapshots and rollout

Because a seeded episode is deterministic, the simulator can be copied at a
decision and continued along different actions. This is opt-in: build the env
with `snapshots=True` (`gym.make(id, snapshots=True)`). Snapshots cost time and
memory (one copy of the simulator per dispatch round) but do not change
trajectories; the tests check this.

| Method (`WaremaxAllocEnv`) | Effect |
|---|---|
| `snapshot()` | an opaque `Snapshot` of the pending decision |
| `restore(snapshot)` | continue from the snapshot instead of the current episode; returns `(obs, info)` like `reset`. A snapshot can be restored many times, into any env with the same scenario and reward mode |
| `fork()` | `(env, obs, info)`: an independent copy positioned at the pending decision |
| `rollout(base, horizon_s, samples, sample_seed, candidates)` | rollout value of each valid action (see below) |
| `step_heuristic(name)` | let built-in heuristic `name` make the pending decision |

**Exactness.** Restoring a snapshot and replaying the same actions reproduces
the original continuation bit-for-bit: observations, rewards, `info` and the
final report
([`crates/waremax-rl/tests/snapshot.rs`](../crates/waremax-rl/tests/snapshot.rs),
[`tests/test_snapshot.py`](../crates/waremax-gym/python/tests/test_snapshot.py)).
Internally a snapshot is the simulator copied at the start of the current
dispatch round plus the actions already taken in that round, which are replayed
on restore. In Rust the same API is `RlEnv::with_snapshots`, `snapshot`,
`restore`, `fork` and `rollout`, built on `SimulationRunner::try_clone`. A
scenario with a custom policy or distribution that cannot be copied returns
`SnapshotError::Unsupported`.

**Rollout values.** `rollout(base, horizon_s, samples, ...)` returns, for each
valid action `i`, the service level `horizon_s` simulated seconds later
(end of episode if `None`) when action `i` is taken now and heuristic `base`
makes every later decision; it also returns the value of delegating the
decision to `base`. Values are computed on copies in the calling thread; the
episode itself does not move. Two kinds of future:

- `samples=0` (**oracle**): the copies keep the episode's random-number
  generator, so they see the orders that will actually arrive. Clairvoyant: no
  policy that sees only the present can do this.
- `samples=k` (**sampled**): each copy's generator is reseeded and the value is
  the mean over `k` resampled futures, with the same `k` seeds for every action
  (common random numbers). The copies still know what the simulator has
  already scheduled, notably the arrival time of the next order; otherwise this
  uses only the present state.

The truncated-horizon value is the service level at the horizon time:
on-time orders ÷ (completed orders + open orders already past due).
`candidates=[...]` restricts the evaluation to some actions (others are `nan`).

[`waremax_gym.rollout.RolloutPolicy`](../crates/waremax-gym/python/waremax_gym/rollout.py)
turns this into a policy: at each decision with more than one valid action it
takes the action with the best rollout value if that is strictly better than
delegating to the base heuristic, and delegates otherwise. In benchmark tables
it is written `rollout:<base>:<samples>:<horizon_s>:<top>`, where `top` limits
the evaluation to the candidates with the shortest estimated travel time.
Its cost and its use as a headroom reference are in [`headroom.md`](headroom.md).

## Known limitations

- **Single decision type.** Only task allocation is controlled; there is no
  multi-agent (PettingZoo) interface and no vectorised native mode. Each `reset`
  spawns one simulator thread.
- **Fleet size.** The observation has 64 robot rows. Building an env for a
  scenario with more than 64 robots raises `ValueError`; earlier versions silently
  truncated the candidate list.
- **Same-round reassignment.** Within one dispatch round, a robot chosen for an
  earlier task can still appear as a candidate for a later task in the same round,
  because the assignment takes effect when its event is processed, after the
  round. Choosing such a robot again is dropped by the simulator: the task stays
  pending, and `info["prev_choice"]` still reports the robot. Heuristics face the
  same behaviour.
- **Last routed cost.** In `routed` mode, the cost of the final decision of an
  episode is not charged (see [Rewards](#rewards)).
- **Fixed normalisation.** Observation scales are constants, so some features
  saturate in larger layouts.
