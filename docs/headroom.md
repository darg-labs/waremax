# Dispatching headroom: why v0 could not separate policies, and what v1 changes

A dispatching benchmark is useful only if a better dispatcher gets a better
score. This note asks whether WareMax does that, and records how the `-v1`
scenarios were built to make it so. Every number here comes from a script and
a CSV committed under
[`crates/waremax-gym/python/results/`](../crates/waremax-gym/python/results);
the file is named next to each claim.

- [Short version](#short-version)
- [The v0 finding: masked-random matches the best heuristic](#the-v0-finding-masked-random-matches-the-best-heuristic)
- [A search-based reference: one-step rollout](#a-search-based-reference-one-step-rollout)
- [Rollout on v0](#rollout-on-v0)
- [Building v1: levers, sweep and selection rule](#building-v1-levers-sweep-and-selection-rule)
- [v1 results](#v1-results)
- [A hard band: stage 3](#a-hard-band-stage-3)
- [Cost of rollout](#cost-of-rollout)
- [What the gaps mean for RL](#what-the-gaps-mean-for-rl)
- [Limitations](#limitations)
- [Reproducing](#reproducing)

## Short version

- On the four v0 scenarios, a uniformly random valid robot scores the same as
  the best heuristic. Three scenarios are saturated (98–100% service level),
  and in the fourth (Congested) only about 3% of decisions offer more than one
  robot. Even a rollout policy that knows the future gains at most 1.2 points
  on the saturated three.
- The v1 scenarios were chosen by a sweep over 40 candidate scenarios. The
  best heuristic beat random significantly on only 9 of them, 7 of which are a
  large fleet with mixed robot speeds (40 robots at 0.5 or 2.0 m/s). Three
  such scenarios are registered as
  `Waremax/MixedFleetUrgent-v1`, `MixedFleetTight-v1` and
  `MixedFleetTightPeak-v1`.
- On 30 held-out seeds, masked-random < busy-aware `auction` < oracle rollout, with
  paired 95% CIs excluding 0: random 81.5 / 42.2 / 18.6%, `auction`
  91.3 / 75.5 / 49.7%, oracle rollout 98.9 / 93.5 / 85.6%. A causal
  (non-clairvoyant) rollout beats `auction` on the first two scenarios
  (+4.3 and +9.3 points) but not on MixedFleetTightPeak.
- A 50,000-step MaskablePPO run (3 seeds) lands between random and `auction`.
- A later sweep (stage 3) looked for a hard scenario under the same rule,
  without the amendment. One of 8 candidates qualified and is registered as
  `Waremax/MixedFleetTight30s-v1`: MixedFleetTight with every order due 30 s
  after arrival. On the 30 benchmark seeds: random 10.5%, `auction` 28.8%,
  causal rollout 36.7% (+7.9 ± 2.3 over `auction`), oracle rollout 45.9%.
  The larger 64-robot layout did not qualify: masked-random collapsed below
  10% wherever the best heuristic was under 50%.
- Caveats: rollout is a reference, not the optimum; the selection rule was
  amended after the v1 sweep to fill an empty difficulty band; all four
  scenarios share one layout, and MixedFleetTight30s differs from
  MixedFleetTight only in its due time.

## The v0 finding: masked-random matches the best heuristic

On the four `-v0` benchmark scenarios, a policy that picks a uniformly random
valid robot is statistically indistinguishable from the best built-in
heuristic (round-robin): the paired service-level differences over 30 seeds
are +0.5 ± 1.0, +0.3 ± 1.4, +0.1 ± 0.2 and −0.1 ± 4.8 points
([`baselines.md`](baselines.md#v0-baselines), `baselines_v0.csv`). The committed
PPO agents land at the same level. Three things explain this, and they are
properties of the scenarios, not of the learners:

1. **The KPI is saturated.** StandardModerate, StandardTight and PeakTight
   finish at 98–100% service level under masked-random and under round-robin.
   An episode of StandardModerate or StandardTight has about 16 orders and 61–70
   decisions; with 10 robots at 2 m/s on a 10×10 grid and 2–3 minutes to
   deliver, almost any idle robot is in time. There is little left to win.
2. **Where it is not saturated, there is no choice to make.** Congested
   (12 robots, 5 orders/min, capacity-1 nodes) has about 3,400–3,600 decisions
   per episode, but under the rollout policy only about 100 of them (3%) had
   more than one valid robot (`headroom_sweep_v1.csv`, rows `v0-Congested`):
   the fleet is saturated, so each task is offered when exactly one robot frees
   up. The service level (about 54%) is set by capacity and congestion, which
   allocation does not control.
3. **The heuristics could not express a better choice.** In v0, `auction` and
   `workload_balanced` only see idle robots, whose queue and workload terms are
   zero, so both reduce to `nearest_robot`. With every robot at the same speed,
   "nearest" and "any idle robot" differ only in travel distance, which the
   slack in due times absorbs.

None of this says dispatching never matters in warehouses. It says these four
scenarios do not reward it, so a learner that matches random on them has not
been tested.

## A search-based reference: one-step rollout

A heuristic baseline only shows what one fixed rule achieves. To see whether a
scenario rewards *better* dispatching at all, we need a policy that is
substantially better than the heuristics wherever improvement is possible.
WareMax is deterministic given the seed, so it can search.

**Snapshots.** `WaremaxAllocEnv(snapshots=True)` keeps a copy of the simulator
at each dispatch round. `snapshot()` / `restore()` / `fork()` copy a running
episode at a decision; replaying the same actions reproduces the original
continuation bit-for-bit (tested in Rust and Python; see
[`environment.md`](environment.md#snapshots-and-rollout)).

**Rollout.** At a decision with candidates `0..n`, the rollout value of
candidate `i` is the service level reached `H` simulated seconds later when the
simulator is copied, `i` is chosen, and a base heuristic makes every later
decision. The rollout policy takes the candidate with the best value if it is
strictly better than letting the base heuristic decide, and otherwise delegates
to the base heuristic. This is one-step rollout in the sense of Bertsekas: one
policy-improvement step on top of the base heuristic.

Two variants are reported:

- **Oracle** (`samples=0`): the copies keep the episode's random-number
  generator, so they see the orders that will actually arrive. This is
  clairvoyant. It shows how much a decision *could* matter on this exact
  future; no policy that sees only the present can match it in general.
- **Causal** (`samples=4`): each copy draws its future orders afresh from the
  scenario's distributions; the value is the mean over 4 sampled futures, with
  the same 4 seeds for every candidate (common random numbers). It uses the
  present state plus what the simulator has already scheduled (notably the
  arrival time of the next order), and is otherwise non-clairvoyant. This is
  the reference to compare learners with.

Both use the scenario's best heuristic as the base, a look-ahead of `H = 300`
simulated seconds, and evaluate at most the 8 candidates with the shortest
estimated travel time per decision (plus the base heuristic's own choice). The
spec strings in the tables are `rollout:<base>:<samples>:<H>:<top>`.

**What rollout is and is not.**

- It is a *heuristic* reference, not the optimum. One-step rollout over a
  base heuristic improves on that heuristic, but the optimal policy can be
  better still. So "causal rollout − best heuristic" is a lower bound on what
  a causal policy can gain over the heuristics, not the full headroom.
- The causal rollout is a legitimate, if expensive, non-learned policy: a
  learner can in principle match or beat it.
- The oracle rollout is not an upper bound for causal policies in a strict
  sense either: it is one particular clairvoyant policy. It indicates how much
  the outcome depends on the decisions when the future is known.
- The policy-improvement guarantee (never worse than the base) holds exactly
  only for the oracle with a full-episode horizon, where ties go to the base.
  With a 300 s horizon and sampled futures it is not guaranteed; the measured
  differences below are what they are.

## Rollout on v0

The four v0 scenarios through the same sweep phases (selection seeds
2000–2009, n = 10; `headroom_sweep_v1.md`, "Reference"):

| scenario | masked-random | best heuristic | rollout (causal) | rollout (oracle) | best − random | causal − best | oracle − best |
|---|---|---|---|---|---|---|---|
| StandardModerate-v0 | 100.0 ± 0.0 | 100.0 ± 0.0 (round_robin) | 100.0 ± 0.0 | 100.0 ± 0.0 | +0.0 ± 0.0 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| StandardTight-v0 | 98.7 ± 3.0 | 98.1 ± 3.1 (round_robin) | 98.7 ± 3.0 | 99.3 ± 1.5 | −0.5 ± 1.2 | +0.5 ± 1.2 | +1.2 ± 1.8 |
| PeakTight-v0 | 99.4 ± 0.9 | 99.4 ± 1.4 (round_robin) | 100.0 ± 0.0 | 100.0 ± 0.0 | −0.0 ± 1.0 | +0.6 ± 1.4 | +0.6 ± 1.4 |
| Congested-v0 | 56.7 ± 18.5 | 58.3 ± 17.6 (round_robin) | 62.6 ± 16.8 | 69.7 ± 17.9 | +1.7 ± 7.9 | +4.3 ± 5.8 | +11.4 ± 12.2 |

Even with the true future, rollout gains at most about 1 point on the three
saturated scenarios. On Congested the oracle gains +11.4 ± 12.2 points
over round-robin and the causal rollout +4.3 ± 5.8, with intervals
that include 0 at n = 10. The v0 scenarios therefore leave little headroom for
any dispatcher, not just for the heuristics and PPO.

## Building v1: levers, sweep and selection rule

**Levers.** Three simulator knobs were added and one existing setting was
exposed to Python (all off by default, so v0 is unchanged):

| Knob | Effect | Why it should create headroom |
|---|---|---|
| `robot_speeds=[0.5, 2.0]` | robots alternate between 0.5 and 2.0 m/s | the choice of robot now changes travel time by 4×, and distance alone is a poor guide |
| `urgent_fraction`, `urgent_due_minutes` | a fraction of orders is due sooner than the rest | some tasks matter more than others |
| `priority_policy="due_time"` | pending tasks are offered earliest-due first | the urgent orders are offered first |
| `consider_busy_robots=True` | `auction` and `workload_balanced` also cost robots that are still busy (estimated time to finish, then reach the pickup); if a busy robot wins, the task is left pending and offered again at the next dispatch round instead of going to a worse idle robot | the heuristics can express "wait for the fast robot" |

Together with existing knobs (fleet size, arrival rate, due time, node and edge
capacity) these define the candidates.

**Candidates.** A full factorial, stage 1: 4 layouts × 2 speed profiles × 2
order mixes × 2 arrival rates = 32 candidates.

| Layout | Base | Rates (orders/min) |
|---|---|---|
| `std` | `standard` preset: 10×10 grid, 10 robots, 4 stations, 15 min | 2.5, 3.5 |
| `peak` | `peak_hours` preset: 15×15 grid, 20 robots, 6 stations, 12 min | 5, 7 |
| `big` | `peak_hours` layout with 40 robots, 12 min | 9, 12 |
| `jam` | `standard` with 12 robots, node capacity 1, edge capacity 2, 15 min | 2.5, 3.5 |

Speeds: uniform (2.0 m/s) or mixed (0.5 / 2.0 m/s). Order mixes: `due2` (every
order due 2 minutes after arrival) or `urg` (30% urgent, due in 1 minute; the
rest due in 4 minutes; earliest-due-first). All candidates use
`consider_busy_robots=True` and no warm-up.

**Stage 2.** In stage 1, the best heuristic beat masked-random significantly
(criterion 1 below) on four of 32 candidates: three with the 40-robot mixed
fleet (`big-mix-due2-r12`, `big-mix-urg-r9`, `big-mix-urg-r12`) and
`jam-mix-urg-r2.5`, which then failed criterion 2. All four were in the easy
band. To reach harder settings:

- *Abandoned:* the `big` layout at 15 and 18 orders/min. These runs are
  overloaded: pending tasks pile up and every dispatch round offers each of
  them again, so the 22 episodes screened had 3,000–43,000 decisions each,
  too many for rollout. The screen was stopped; its rows stay in the CSV.
- *Kept:* the `big` layout at 9 and 12 orders/min with tighter due times
  (every order due 1.5 or 1 minute after arrival): 8 more candidates, 40 in
  all.

From stage 2 on, rollouts were skipped for candidates that had already failed
criterion 1 or were saturated on the screen, since they cannot qualify.

**Seeds.** Selection uses seeds 2000–2009, disjoint from the benchmark seeds
1000–1029, so the reported v1 results are not inflated by the selection.

**Phases** ([`headroom_sweep.py`](../crates/waremax-gym/python/headroom_sweep.py)):
`screen` runs masked-random and the five heuristics on every candidate;
`rollout` runs the oracle and causal rollouts over each candidate's best
heuristic; `select` applies the rule and writes
[`headroom_sweep_v1.md`](../crates/waremax-gym/python/results/headroom_sweep_v1.md).
Every episode of every phase is a row of
[`headroom_sweep_v1.csv`](../crates/waremax-gym/python/results/headroom_sweep_v1.csv),
including candidates that were not selected or were abandoned.

**Selection rule (fixed before any rollout was run).** On the selection seeds, paired
by seed, in service-level points, with 95% Student-t intervals, a candidate
qualifies if

1. the best heuristic beats masked-random (CI excludes 0);
2. the **causal** rollout beats the best heuristic (CI excludes 0);
3. it is not saturated: best heuristic ≤ 95% and causal rollout ≤ 97%;
4. masked-random is not collapsed: ≥ 10%.

Difficulty is the best heuristic's mean: easy ≥ 75%, medium 50–75%, hard
< 50%. Take the qualifying candidate with the largest causal − best-heuristic
gap in each band, then fill up to five by gap, at most two per layout.

**What happened.** Of the 40 candidates, 9 passed criterion 1, and all but one
of those (`jam-mix-urg-r2.5`) are the 40-robot fleet; 8 of the 9 are mixed-speed. The
oracle rollout beat the best heuristic on 28 of the 30 candidates where it was
run, but the causal rollout did so on only 10, and only two candidates met all
four criteria: `big-mix-urg-r9` and `big-mix-due1-r9`, both easy.

**Amendment (after the sweep, before any benchmark-seed run).** Two scenarios,
both easy, fall short of the three to five scenarios with a difficulty spread
that v1 was meant to have.
Each band left empty by the rule above receives the candidate with the largest
oracle − best-heuristic gap among those that meet criteria 1 and 4, have the
best heuristic ≤ 95%, and beat the best heuristic with the **oracle** rollout
(CI excludes 0). That adds `big-mix-due1-r12` to the medium band. No candidate
had a best heuristic below 50% while passing criteria 1 and 4, so there is
no hard scenario. Both the original and the amended selection are printed in
[`headroom_sweep_v1.md`](../crates/waremax-gym/python/results/headroom_sweep_v1.md).

| v1 ID | sweep candidate | band | random | best heuristic | causal | oracle |
|---|---|---|---|---|---|---|
| `Waremax/MixedFleetUrgent-v1` | `big-mix-urg-r9` | easy | 83.4 ± 3.7 | 93.1 ± 2.7 (auction) | 96.2 ± 2.3 | 99.0 ± 0.8 |
| `Waremax/MixedFleetTight-v1` | `big-mix-due1-r9` | easy | 48.3 ± 6.9 | 82.9 ± 4.3 (auction) | 87.6 ± 3.7 | 95.0 ± 1.8 |
| `Waremax/MixedFleetTightPeak-v1` | `big-mix-due1-r12` | medium (amendment) | 22.7 ± 10.4 | 60.9 ± 16.6 (auction) | 61.1 ± 10.1 | 87.8 ± 4.9 |

(Service level %, selection seeds, n = 10.) All three share the `peak_hours`
layout with 40 robots alternating between 0.5 and 2.0 m/s and a 12-minute
shift. MixedFleetUrgent has 9 orders/min, 30% of them urgent (due in 1 minute,
offered first) and the rest due in 4 minutes; MixedFleetTight has 9 orders/min
all due in 1 minute; MixedFleetTightPeak the same at 12 orders/min.

## v1 results

Benchmark seeds 1000–1029 (n = 30, disjoint from the selection seeds), service
level %, mean ± 95% CI; differences are paired by seed
([`baselines_v1.md`](../crates/waremax-gym/python/results/baselines_v1.md),
raw rows in `baselines_v1.csv`, generated by `benchmark.py --version 1`):

| scenario | masked-random | best heuristic | causal rollout | oracle rollout | best − random | causal − best | oracle − best |
|---|---|---|---|---|---|---|---|
| MixedFleetUrgent-v1 | 81.5 ± 2.7 | 91.3 ± 2.5 (auction) | 95.5 ± 1.4 | 98.9 ± 0.4 | +9.8 ± 2.3 | +4.3 ± 1.9 | +7.6 ± 2.2 |
| MixedFleetTight-v1 | 42.2 ± 3.7 | 75.5 ± 3.7 (auction) | 84.8 ± 2.4 | 93.5 ± 1.5 | +33.3 ± 4.5 | +9.3 ± 2.7 | +18.0 ± 3.0 |
| MixedFleetTightPeak-v1 | 18.6 ± 5.0 | 49.7 ± 8.3 (auction) | 53.7 ± 7.8 | 85.6 ± 2.5 | +31.1 ± 7.7 | +4.0 ± 6.1 | +35.9 ± 6.7 |

What this shows:

- **Random and good dispatching are far apart.** Busy-aware `auction` beats
  masked-random by 9.8–33.3 points, with the paired CI far from 0, on 28–30 of
  30 seeds. On v0 the same comparison was within ±0.5 points.
- **The heuristics are ordered, not tied.** `least_busy` is far below random in
  every scenario (−16 to −38 points), `round_robin` is level with random, and
  `nearest_robot` lies between random and `auction` everywhere;
  `workload_balanced` does on two scenarios and is level with random on
  MixedFleetUrgent. A dispatcher's ranking among them is informative.
- **There is headroom above the best heuristic.** The oracle rollout beats
  `auction` by 7.6, 18.0 and 35.9 points (CIs exclude 0). The causal rollout,
  which does not see the future, beats it by 4.3 and 9.3 points on the two
  9-orders/min scenarios (CIs exclude 0), but not on MixedFleetTightPeak
  (+4.0 ± 6.1).
- **Difficulty.** On the benchmark seeds the best heuristic reaches 91%, 76%
  and 50%. MixedFleetTightPeak, selected as medium on the selection seeds, sits
  at the medium/hard boundary here.

The per-policy tables (service level, on-time rate, p95 lateness, throughput,
paired tests against masked-random and win/tie/loss counts) are in
[`baselines.md`](baselines.md#v1-baselines).

## A hard band: stage 3

The v1 sweep left the hard band (best heuristic < 50%) empty, and
MixedFleetTightPeak-v1, the amendment's medium pick, has no significant
causal-rollout gain. Stage 3 is a separate sweep that tries to fill the hard
band under the same rule
([`headroom_sweep.py --stage hard`](../crates/waremax-gym/python/headroom_sweep.py)).

**What was fixed before the screen** (commit `397a11e`, pushed before any
stage-3 episode was run):

- *Candidates* (8, all mixed-speed, 12-minute shift, busy-aware heuristics):
  - `big`: the v1 layout (`peak_hours` grid, 40 robots) with tighter due
    times than any v1 scenario, every order due 0.75 or 0.5 min after arrival,
    at 9 or 12 orders/min;
  - `xl`: a larger layout, the `high_load` preset (20×20 grid, 10 pick
    stations) with 64 robots (the observation's limit), every order due 1 or
    0.75 min after arrival, at 12 or 15 orders/min.
- *Rule:* criteria (1)–(4) exactly as above, with the causal rollout and
  without the amendment. Only hard-band candidates can be selected: the
  qualifying one with the largest causal − best-heuristic gap, then the next
  largest, up to three and at most two per layout.
- *Seeds:* selection seeds 2000–2009 (as for v1); benchmark seeds 1000–1029.
- *Feasibility limit:* no rollout for a candidate whose best heuristic
  averages more than 6,000 decisions per episode.

The only earlier run was a single `auction` episode of one `xl` candidate on
seed 3000 (outside both seed sets), to check that the layout builds and is
not overloaded. Bursty arrivals were not tried; the simulator has only
Poisson and constant arrival processes.

**One change after the screen.** Before the rollout phase, a skip was added
for candidates whose best heuristic is outside the hard band, since this stage
cannot select them (commit `fd282fe`). It saved two rollouts
(`big-mix-due0.75-r9` and `xl-mix-due1-r12`, both medium) and does not
change which candidates can qualify.

**Result** (selection seeds, n = 10; service level %;
[`headroom_sweep_hard.md`](../crates/waremax-gym/python/results/headroom_sweep_hard.md),
raw rows in `headroom_sweep_hard.csv`):

| candidate | random | best heuristic | causal | oracle | causal − best | verdict |
|---|---|---|---|---|---|---|
| big-mix-due0.75-r9 | 26.8 ± 5.2 | 64.6 ± 5.6 (auction) | – | – | – | medium band, not selectable |
| big-mix-due0.75-r12 | 12.5 ± 5.1 | 42.6 ± 13.0 (auction) | 38.7 ± 11.8 | 67.7 ± 6.5 | −4.0 ± 10.5 | fails (2) |
| big-mix-due0.5-r9 | 12.4 ± 3.1 | 31.8 ± 4.0 (auction) | 37.8 ± 4.6 | 48.5 ± 4.0 | +6.0 ± 4.5 | **selected** |
| big-mix-due0.5-r12 | 4.9 ± 2.2 | 20.1 ± 7.0 (auction) | – | – | – | collapsed (4) |
| xl-mix-due1-r12 | 13.2 ± 6.2 | 66.1 ± 11.8 (auction) | – | – | – | medium band, not selectable |
| xl-mix-due1-r15 | 5.5 ± 2.4 | 52.3 ± 12.6 (auction) | – | – | – | collapsed (4); 7,131 decisions |
| xl-mix-due0.75-r12 | 6.8 ± 3.7 | 45.4 ± 8.4 (auction) | – | – | – | collapsed (4) |
| xl-mix-due0.75-r15 | 3.2 ± 1.7 | 36.6 ± 9.5 (auction) | – | – | – | collapsed (4); 7,131 decisions |

`big-mix-due0.5-r9` is registered as **`Waremax/MixedFleetTight30s-v1`**.
The larger layout never produced a hard candidate with a usable random
baseline: on the `high_load` grid with 64 robots, masked-random fell below 10%
in every candidate whose best heuristic was under 50%.

**Benchmark seeds** (1000–1029, n = 30;
[`baselines_v1_hard.md`](../crates/waremax-gym/python/results/baselines_v1_hard.md),
raw rows in `baselines_v1_hard.csv`, generated by
`benchmark.py --version 1 --scenarios MixedFleetTight30s --out-name baselines_v1_hard`):

| scenario | masked-random | best heuristic | causal rollout | oracle rollout | best − random | causal − best | oracle − best |
|---|---|---|---|---|---|---|---|
| MixedFleetTight30s-v1 | 10.5 ± 1.6 | 28.8 ± 2.2 (auction) | 36.7 ± 2.1 | 45.9 ± 1.7 | +18.3 ± 2.4 | +7.9 ± 2.3 | +17.1 ± 1.8 |

The causal rollout beats `auction` on 27 of 30 seeds (p < 0.001), and both
rollouts beat it with paired CIs well away from 0. `nearest_robot` is
4.4 ± 2.0 points below `auction`, `round_robin` level with random, and
`least_busy` below random (0.7%).

**What to keep in mind about this scenario.**

- *Same dynamics as MixedFleetTight-v1, stricter objective.* Only the due time
  differs (0.5 instead of 1 min). The built-in heuristics and masked-random
  ignore due times, so on every benchmark seed they produce exactly the same
  trajectories in both scenarios (same decisions, completions and cycle
  times; checked against `baselines_v1.csv`); only their scores differ. A
  policy that reads the due-time features or the reward (rollout, a learner)
  can behave differently. The scenario is harder because fewer outcomes count
  as on time, not because the warehouse is busier.
- *Random is near the collapse threshold.* Masked-random is at 12.4% on the
  selection seeds and 10.5 ± 1.6% on the benchmark seeds, close to the 10%
  floor of criterion (4). "Beats random" is a low bar here.
- *The hard band is filled by deadline pressure only.* Neither more robots on
  a bigger grid nor more load produced a qualifying candidate.

## Cost of rollout

From the same benchmark run (mean over 30 episodes; 24-core machine shared with
other jobs at load average 40–70, so these are upper bounds):

| scenario | policy | decisions / episode | of which rolled out | wall s / episode | ms / rolled-out decision |
|---|---|---|---|---|---|
| MixedFleetUrgent-v1 | oracle | 947 | 927 | 90 | 97 |
| MixedFleetUrgent-v1 | causal | 540 | 456 | 164 | 360 |
| MixedFleetTight-v1 | oracle | 915 | 903 | 87 | 97 |
| MixedFleetTight-v1 | causal | 487 | 455 | 163 | 359 |
| MixedFleetTightPeak-v1 | oracle | 1,402 | 1,207 | 181 | 150 |
| MixedFleetTightPeak-v1 | causal | 2,926 | 850 | 691 | 813 |

A rolled-out decision copies the simulator up to 9 times (8 candidates plus
the base heuristic's own choice) per sampled future and simulates 300 s ahead
in each copy; the copy itself is cheap, the simulation dominates. That is
about 7–10 decisions per second for the oracle and 1–3 for the causal rollout
(4 futures), against 4–11 s on average for a whole `auction` episode. The causal rollout's slowest MixedFleetTightPeak episode took
4,172 s: when the policy lets the backlog grow, every dispatch round offers
many pending tasks and each offer is rolled out. Rollout is a reference for
offline evaluation, not a deployable dispatcher at this cost.

## What the gaps mean for RL

- **A learner now has to learn something to look good.** On v0, a policy that
  avoided the worst choices scored like the best heuristic. On v1, matching
  masked-random leaves 10–33 points to the best heuristic, so "beats random" is
  a real (if low) bar, and "beats auction" is a meaningful result.
- **The target above the heuristics is not hypothetical.** The causal rollout
  is a non-learned, non-clairvoyant policy that beats `auction` on two of the
  three scenarios using only the simulator as a model. An RL agent that matches
  it has learned something a hand-written rule does not encode; one that beats
  it has learned more than one step of look-ahead.
- **How far above is unknown.** The oracle gaps (7.6–35.9 points) say how much
  the outcome depends on dispatch decisions when the future is known. A causal
  policy cannot in general reach the oracle, and the optimum is unknown; read
  the oracle column as an indication of leverage, not as a ceiling to reach.
- **Read service level, not return.** All conclusions above use the
  end-of-shift service level, which charges orders left open past their due
  time. The routed reward used for training is a shaping signal.

### PPO on v1

MaskablePPO with the candidate-scoring policy (`candidate_policy.py`), the
registered `routed` reward and the v1 observation, 50,000 environment steps,
3 training seeds, each model evaluated deterministically on the 30 benchmark
seeds ([`train_ppo_v1.py`](../crates/waremax-gym/python/train_ppo_v1.py);
`ppo_v1.csv`, `ppo_v1.md`):

| scenario | policy | service level % | Δ vs masked-random | p | Δ vs best heuristic | p |
|---|---|---|---|---|---|---|
| MixedFleetTight | PPO train seed 0 | 40.1 ± 7.1 | -2.1 ± 5.9 | 0.472 | -35.4 ± 6.0 | < 0.001 |
| MixedFleetTight | PPO train seed 1 | 71.6 ± 3.1 | +29.4 ± 3.9 | < 0.001 | -3.9 ± 2.8 | 0.009 |
| MixedFleetTight | PPO train seed 2 | 66.9 ± 4.3 | +24.7 ± 4.5 | < 0.001 | -8.6 ± 3.6 | < 0.001 |
| MixedFleetTight | PPO, mean of training seeds | 59.5 ± 3.9 | +17.3 ± 3.6 | < 0.001 | -15.9 ± 2.8 | < 0.001 |
| MixedFleetTight | best heuristic (auction) | 75.5 ± 3.7 | +33.3 ± 4.5 | < 0.001 | – | – |
| MixedFleetTight | masked-random | 42.2 ± 3.7 | – | – | -33.3 ± 4.5 | < 0.001 |
| MixedFleetTightPeak | PPO train seed 0 | 32.8 ± 7.8 | +14.2 ± 6.4 | < 0.001 | -16.9 ± 6.4 | < 0.001 |
| MixedFleetTightPeak | PPO train seed 1 | 33.9 ± 7.6 | +15.3 ± 6.7 | < 0.001 | -15.7 ± 6.3 | < 0.001 |
| MixedFleetTightPeak | PPO train seed 2 | 37.5 ± 7.5 | +18.9 ± 6.5 | < 0.001 | -12.1 ± 5.3 | < 0.001 |
| MixedFleetTightPeak | PPO, mean of training seeds | 34.7 ± 7.0 | +16.1 ± 5.8 | < 0.001 | -14.9 ± 5.2 | < 0.001 |
| MixedFleetTightPeak | best heuristic (auction) | 49.7 ± 8.3 | +31.1 ± 7.7 | < 0.001 | – | – |
| MixedFleetTightPeak | masked-random | 18.6 ± 5.0 | – | – | -31.1 ± 7.7 | < 0.001 |

PPO learns to beat masked-random (on 5 of the 6 runs) but stays well below
`auction` in both scenarios, and below the causal rollout. This is a short,
untuned budget: 50,000 decisions are roughly 50 episodes of MixedFleetTight,
and far fewer of MixedFleetTightPeak, where a near-random policy produces about
9,000 decisions per episode. It shows that v1
separates a briefly trained agent from the heuristics; it says nothing about
what a longer or better-designed training run can reach.

## Limitations

- **Rollout is a reference, not the optimum.** "Oracle − best heuristic" is the
  gain of one clairvoyant improvement step over one heuristic, at a 300 s
  look-ahead and with at most 8 candidates evaluated. Better clairvoyant or
  causal policies may exist.
- **The causal rollout is weak and noisy.** Four sampled futures and a
  strict-improvement rule let sampling noise trigger deviations from the base
  heuristic; on the heavier loads that cancels the gains. A more conservative
  rule or more samples might do better; neither was tried.
- **One layout family.** All four v1 scenarios use the 40-robot mixed fleet on
  the `peak_hours` grid. Smaller fleets, uniform speeds and the congested
  layout never separated the best heuristic from random in the sweep, so the
  benchmark does not cover them.
- **One hard scenario, and a narrow one.** In the v1 sweep no candidate with
  a best-heuristic service level below 50% passed the separation criteria.
  Stage 3 found one, MixedFleetTight30s, which shares MixedFleetTight's
  dynamics (see [above](#a-hard-band-stage-3)); overloading the fleet or the
  larger layout collapsed masked-random instead.
- **Selection noise.** The sweep used 10 seeds per candidate; the benchmark
  then uses 30 disjoint seeds, so the reported v1 numbers are not inflated by
  the selection, but some candidates that were not selected might have
  qualified with more seeds.
- **The rule was amended after seeing the data**, as described above; both
  the original and the amended selections are in the committed report.
- **The auction busy penalty was tuned once.** It was first set to 60 s per
  unit of `queue_weight`; after the first screen it was lowered to 10 s, and
  the `auction` rows of the screen were re-run with the new value (the 60 s
  rows were discarded, not committed). No other parameter of a heuristic was
  tuned.
- **Same-round reassignment.** As in v0, a robot chosen earlier in a dispatch
  round can be offered again in the same round; choosing it again leaves the
  task pending ([`environment.md`](environment.md#known-limitations)). Under
  overload this inflates the number of decisions per episode.
- **Timings come from a shared, heavily loaded machine** (24 cores, load
  average 40–70 from other jobs). Some sweep phases also ran at reduced
  priority (`nice`), so the `wall_s` column of the sweep CSV is not
  comparable across rows. Read every timing as an upper bound.

## Reproducing

All commands run from the repository root with
`PYTHONPATH=crates/waremax-gym/python` and the package installed
(`pip install ./crates/waremax-gym`). Results do not depend on `--jobs`.

```bash
# the sweep (rows already in the CSV are skipped, so it can be resumed)
python crates/waremax-gym/python/headroom_sweep.py screen      # all 40 candidates and the v0 reference
python crates/waremax-gym/python/headroom_sweep.py rollout --only <the 24 std-*, peak-* and jam-* candidates>
python crates/waremax-gym/python/headroom_sweep.py rollout --only v0-StandardModerate v0-StandardTight v0-PeakTight v0-Congested
python crates/waremax-gym/python/headroom_sweep.py rollout --require-separation --only <the 16 big-* candidates>
python crates/waremax-gym/python/headroom_sweep.py select      # -> headroom_sweep_v1.md

# the v1 baselines and the PPO runs
python crates/waremax-gym/python/benchmark.py --version 1 --seeds 30 --jobs 20 \
    --scenarios MixedFleetUrgent MixedFleetTight MixedFleetTightPeak               # -> baselines_v1.{csv,md}
python crates/waremax-gym/python/train_ppo_v1.py --scenarios MixedFleetTight MixedFleetTightPeak \
    --timesteps 50000 --train-seeds 0 1 2 --jobs 6                                 # -> ppo_v1.csv
python crates/waremax-gym/python/train_ppo_v1.py --summarize                       # -> ppo_v1.md
```

The hard band (stage 3; own CSV and report):

```bash
python crates/waremax-gym/python/headroom_sweep.py screen --stage hard                        # 8 candidates
python crates/waremax-gym/python/headroom_sweep.py rollout --stage hard --require-separation  # the 2 that can qualify
python crates/waremax-gym/python/headroom_sweep.py select --stage hard                        # -> headroom_sweep_hard.md
python crates/waremax-gym/python/benchmark.py --version 1 --scenarios MixedFleetTight30s --seeds 30 \
    --jobs 8 --out-name baselines_v1_hard                                                       # -> baselines_v1_hard.{csv,md}
```

The partial screen of the abandoned high-load candidates is not reproduced by
these commands (they are no longer in the candidate list); its 22 rows are in
the CSV as run.
