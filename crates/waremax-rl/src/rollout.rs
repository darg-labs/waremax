//! One-step rollout (Bertsekas-style) over simulator snapshots.
//!
//! At a decision with candidates `0..n`, the rollout value of candidate `i` is
//! obtained by copying the simulator, applying action `i`, letting a base
//! heuristic make every later decision, and measuring the service level at the
//! end of a horizon. A rollout *policy* picks the candidate with the best value.
//!
//! The copy runs synchronously in the calling thread with a scripted allocation
//! policy in place of the agent, so no channels or threads are involved.
//!
//! Two kinds of future are available:
//!
//! - **Oracle** (`samples == 0`): the copy keeps the episode's random-number
//!   generator, so it sees the order stream that will actually arrive. Given
//!   the seed the world is deterministic, so this evaluates each action on the
//!   true future. It is clairvoyant: no policy that only sees the present can
//!   use that information.
//! - **Sampled** (`samples == k > 0`): each copy's generator is reseeded, so
//!   future orders are drawn afresh from the scenario's distributions; the
//!   value is the mean over `k` sampled futures. The same `k` seeds are used
//!   for every candidate (common random numbers). The only future information
//!   the copy keeps is what the simulator has already scheduled, such as the
//!   arrival time of the next order.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use waremax_core::{RobotId, SimRng, SimTime, TaskId};
use waremax_policies::{PolicyContext, TaskAllocationPolicy};
use waremax_sim::{SimulationRunner, SnapshotUnsupported, World};

use crate::env::{final_metrics, open_orders};
use crate::observation::MAX_ROBOTS;
use crate::policy::{clone_heuristics, HeuristicSet, PolicyState};
use crate::protocol::{ActionMsg, Heuristic};

/// Parameters of a rollout evaluation.
#[derive(Debug, Clone)]
pub struct RolloutConfig {
    /// Heuristic that makes every decision after the evaluated one.
    pub base: Heuristic,
    /// Look-ahead in simulated seconds; `None` runs to the end of the episode.
    pub horizon_s: Option<f64>,
    /// `0`: oracle future (the episode's own generator). `k > 0`: mean over `k`
    /// sampled futures.
    pub samples: u32,
    /// Seed of the sampled futures (ignored when `samples == 0`).
    pub sample_seed: u64,
    /// Evaluate only these candidate indices (the others get `NaN`); `None`
    /// evaluates every candidate. Restricting the candidate set is the usual
    /// way to bound the cost of rollout with a large fleet.
    pub candidates: Option<Vec<usize>>,
}

/// Rollout values of every candidate at one decision.
#[derive(Debug, Clone)]
pub struct RolloutScores {
    /// `scores[i]`: service level, in [0, 1], at the end of the horizon after
    /// choosing candidate `i` (mean over sampled futures); `NaN` for a
    /// candidate that was not evaluated.
    pub scores: Vec<f64>,
    /// Value of delegating this decision to the base heuristic itself
    /// (`ActionMsg::Heuristic(base)`). This can differ from
    /// `scores[base_action]` for a stateful heuristic: delegating advances its
    /// internal state (e.g. the round-robin cursor), choosing the same robot
    /// explicitly does not.
    pub base_score: f64,
    /// Candidate the base heuristic itself would choose, if any.
    pub base_action: Option<usize>,
    /// The base heuristic (see [`RolloutConfig::base`]).
    pub base: Heuristic,
}

impl RolloutScores {
    /// The rollout decision: delegate to the base heuristic unless some
    /// candidate is strictly better, in which case the best candidate (lowest
    /// index among equals). Keeping the base decision on ties is what makes
    /// oracle rollout to the end of the episode never worse than its base
    /// heuristic (the cost-improvement property of rollout for deterministic
    /// problems).
    pub fn best_action(&self) -> ActionMsg {
        let best = self
            .scores
            .iter()
            .copied()
            .filter(|s| !s.is_nan())
            .fold(f64::NEG_INFINITY, f64::max);
        match self.scores.iter().position(|&s| s == best) {
            Some(i) if best > self.base_score => ActionMsg::Choose(i),
            _ => ActionMsg::Heuristic(self.base),
        }
    }
}

/// Service level at simulated time `t`, from the world's orders: on-time
/// completions / (completions + open orders already past due at `t`); 0 if
/// the denominator is 0.
pub fn service_level_at(world: &World, t: SimTime) -> f64 {
    let mut on_time = 0u32;
    let mut completed = 0u32;
    let mut overdue = 0u32;
    for o in world.orders.values() {
        if o.is_complete() {
            completed += 1;
            let late = matches!((o.due_time, o.completion_time), (Some(d), Some(c)) if c > d);
            if !late {
                on_time += 1;
            }
        } else if o.due_time.is_some_and(|d| d <= t) {
            overdue += 1;
        }
    }
    let denom = completed + overdue;
    if denom > 0 {
        on_time as f64 / denom as f64
    } else {
        0.0
    }
}

/// Available robots sorted by id: the candidate list of an RL decision, in
/// action-index order (the same rule as `build_observation`).
pub(crate) fn candidate_ids(ctx: &PolicyContext) -> Vec<RobotId> {
    let mut ids: Vec<RobotId> = ctx
        .robots
        .values()
        .filter(|r| r.is_available())
        .map(|r| r.id)
        .collect();
    ids.sort_by_key(|r| r.0);
    ids.truncate(MAX_ROBOTS);
    ids
}

/// Allocation policy for a rollout copy: replays `script` (the round's earlier
/// decisions followed by the evaluated action), then defers to the base
/// heuristic. Mirrors `RlPolicy`'s decision semantics exactly, so a script
/// reproduces what the env would have done.
struct ScriptedPolicy {
    script: Mutex<VecDeque<ActionMsg>>,
    heuristics: HeuristicSet,
    base: Heuristic,
    /// Index (within the round) of the decision being evaluated.
    target: usize,
    seen: Mutex<usize>,
    /// The base heuristic's choice at the evaluated decision, computed on a
    /// copy so the heuristic's own state does not advance.
    base_choice: Arc<Mutex<Option<Option<usize>>>>,
}

impl ScriptedPolicy {
    fn heuristic(&self, h: Heuristic) -> Option<&dyn TaskAllocationPolicy> {
        self.heuristics
            .iter()
            .find(|(kind, _)| *kind == h)
            .map(|(_, p)| p.as_ref())
    }
}

impl TaskAllocationPolicy for ScriptedPolicy {
    fn allocate(&self, ctx: &PolicyContext, task_id: TaskId) -> Option<RobotId> {
        let candidates = candidate_ids(ctx);
        if candidates.is_empty() {
            // The env does not emit a decision without candidates.
            return None;
        }
        let index = {
            let mut seen = self.seen.lock().unwrap();
            *seen += 1;
            *seen - 1
        };
        if index == self.target {
            let choice = self
                .heuristic(self.base)
                .and_then(|p| p.clone_box())
                .and_then(|p| p.allocate(ctx, task_id))
                .and_then(|r| candidates.iter().position(|c| *c == r));
            *self.base_choice.lock().unwrap() = Some(choice);
        }
        let action = self
            .script
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or(ActionMsg::Heuristic(self.base));
        match action {
            ActionMsg::Choose(i) => candidates.get(i).copied(),
            ActionMsg::Heuristic(h) => self.heuristic(h).and_then(|p| p.allocate(ctx, task_id)),
            ActionMsg::NoOp | ActionMsg::Abort => None,
        }
    }

    fn name(&self) -> &'static str {
        "rollout_script"
    }
}

/// Result of one evaluation.
pub(crate) struct Evaluation {
    pub(crate) score: f64,
    pub(crate) base_choice: Option<usize>,
}

/// Value of applying `action` at the decision that follows `prefix` in the
/// round that starts at `runner`, then playing `cfg.base`.
pub(crate) fn evaluate(
    runner: &SimulationRunner,
    state: &PolicyState,
    prefix: &[ActionMsg],
    action: ActionMsg,
    decision_time_s: f64,
    cfg: &RolloutConfig,
    future: Option<u64>,
) -> Result<Evaluation, SnapshotUnsupported> {
    let mut sim = runner.try_clone()?;
    let mut script: VecDeque<ActionMsg> = prefix.iter().copied().collect();
    script.push_back(action);
    let base_choice = Arc::new(Mutex::new(None));
    let policy = ScriptedPolicy {
        script: Mutex::new(script),
        heuristics: clone_heuristics(&state.heuristics)?,
        base: cfg.base,
        target: prefix.len(),
        seen: Mutex::new(0),
        base_choice: base_choice.clone(),
    };
    let world = sim.world_mut();
    world.policies.task_allocation = Box::new(policy);
    if let Some(seed) = future {
        world.rng = SimRng::new(seed);
    }

    let end = sim.end_time();
    let until = cfg
        .horizon_s
        .map(|h| SimTime::from_seconds(decision_time_s + h.max(0.0)))
        .filter(|&u| u < end);
    let score = match until {
        Some(u) => {
            sim.run_until(u);
            service_level_at(sim.world(), u)
        }
        None => {
            while sim.step() {}
            // Exactly the env's end-of-episode service level.
            let report = sim.report();
            final_metrics(&report, open_orders(&sim.world().orders, report.duration_s))
                .service_level
        }
    };
    let base_choice = base_choice.lock().unwrap().flatten();
    Ok(Evaluation { score, base_choice })
}

/// Splitmix64: decorrelated seeds for sampled futures.
fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Rollout values of candidates `0..n` at the decision that follows `prefix`.
pub(crate) fn rollout_scores(
    runner: &SimulationRunner,
    state: &PolicyState,
    prefix: &[ActionMsg],
    n: usize,
    decision_time_s: f64,
    cfg: &RolloutConfig,
) -> Result<RolloutScores, SnapshotUnsupported> {
    let futures: Vec<Option<u64>> = if cfg.samples == 0 {
        vec![None]
    } else {
        (0..cfg.samples as u64)
            .map(|k| Some(mix(cfg.sample_seed ^ mix(k))))
            .collect()
    };
    let mut base_action = None;
    let mut value = |action: ActionMsg| -> Result<f64, SnapshotUnsupported> {
        let mut total = 0.0;
        for f in &futures {
            let ev = evaluate(runner, state, prefix, action, decision_time_s, cfg, *f)?;
            total += ev.score;
            base_action = ev.base_choice;
        }
        Ok(total / futures.len() as f64)
    };
    let base_score = value(ActionMsg::Heuristic(cfg.base))?;
    let mut scores = vec![f64::NAN; n];
    match &cfg.candidates {
        None => {
            for (i, s) in scores.iter_mut().enumerate() {
                *s = value(ActionMsg::Choose(i))?;
            }
        }
        Some(subset) => {
            for &i in subset.iter().filter(|&&i| i < n) {
                scores[i] = value(ActionMsg::Choose(i))?;
            }
        }
    }
    Ok(RolloutScores {
        scores,
        base_score,
        base_action,
        base: cfg.base,
    })
}
