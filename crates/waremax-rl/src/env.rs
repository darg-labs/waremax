//! `RlEnv`: drives a simulation on a worker thread and exposes a Gym-style
//! `reset` / `step` interface in pure Rust.
//!
//! The simulation runs to completion on its own thread; the `RlPolicy` inside it
//! blocks at each allocation decision waiting for an action from this struct.
//! A strict ping-pong over two bounded(1) channels means exactly one side runs
//! at a time, so the run is deterministic given the seed and the action sequence
//! — there is no concurrent access to simulation state.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use crossbeam_channel::{bounded, Receiver, Sender};
use waremax_config::ScenarioConfig;
use waremax_core::RobotId;
use waremax_metrics::SimulationReport;
use waremax_sim::{create_policies, SimulationRunner, SnapshotUnsupported};
use waremax_testing::runner::build_world_from_config;

use crate::observation::{ObsVersion, Observation};
use crate::policy::{HeuristicSet, PolicyState, RlPolicy};
use crate::protocol::{ActionMsg, FinalMetrics, Heuristic, Message, StepInfo};
use crate::reward::{self, RewardConfig};
use crate::rollout::{self, RolloutConfig, RolloutScores};

/// Result of a single `step`.
#[derive(Debug, Clone)]
pub struct StepResult {
    pub obs: Observation,
    pub reward: f32,
    pub done: bool,
    pub info: StepInfo,
}

/// A Gym-style environment over one waremax scenario.
///
/// Construct with [`RlEnv::new`], then call [`RlEnv::reset`] to begin an episode
/// (returns the first observation) and [`RlEnv::step`] repeatedly until
/// `StepResult::done` is true.
pub struct RlEnv {
    scenario: ScenarioConfig,
    reward_cfg: RewardConfig,
    /// Keep a copy of the simulator at the start of every dispatch round so
    /// that [`RlEnv::snapshot`] and [`RlEnv::rollout`] work (off by default:
    /// copying costs time and memory).
    snapshots: bool,
    /// Observation layout.
    obs_version: ObsVersion,

    // Live episode handles (None between episodes).
    obs_rx: Option<Receiver<Message>>,
    action_tx: Option<Sender<ActionMsg>>,
    worker: Option<JoinHandle<()>>,
    shared_report: Arc<Mutex<Option<SimulationReport>>>,
    done: bool,

    // Snapshot support, shared with the worker (see `run_worker`).
    round_start: Arc<Mutex<RoundStartSlot>>,
    round_log: Arc<Mutex<Vec<ActionMsg>>>,
    /// Candidate robots of the decision currently awaiting an action.
    candidates: Vec<RobotId>,
    /// Simulated time of the decision currently awaiting an action.
    decision_time_s: f64,
    seed: u64,
}

/// The simulator and policy state captured just before a dispatch round.
pub(crate) struct RoundStart {
    pub(crate) runner: SimulationRunner,
    pub(crate) state: PolicyState,
}

type RoundStartSlot = Option<Result<RoundStart, SnapshotUnsupported>>;

/// How a worker obtains its simulator.
enum Start {
    /// Build the world from the scenario and initialise it (a fresh episode).
    Fresh(Box<ScenarioConfig>),
    /// Continue an already-running simulator (a restored snapshot).
    Restore(Box<SimulationRunner>),
}

/// Why a snapshot or rollout could not be taken.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SnapshotError {
    /// The env was built without snapshots (see [`RlEnv::with_snapshots`]).
    Disabled,
    /// No decision is awaiting an action (before `reset`, or after the end).
    NoDecision,
    /// A policy or distribution in the scenario cannot be copied.
    Unsupported(String),
    /// The snapshot was taken under a different reward mode.
    RewardModeMismatch,
}

impl std::fmt::Display for SnapshotError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SnapshotError::Disabled => write!(f, "snapshots are disabled for this env"),
            SnapshotError::NoDecision => write!(f, "no decision is awaiting an action"),
            SnapshotError::Unsupported(what) => {
                write!(f, "snapshot unsupported: {what} cannot be copied")
            }
            SnapshotError::RewardModeMismatch => {
                write!(f, "snapshot was taken under a different reward mode")
            }
        }
    }
}

impl std::error::Error for SnapshotError {}

impl From<SnapshotUnsupported> for SnapshotError {
    fn from(e: SnapshotUnsupported) -> Self {
        SnapshotError::Unsupported(e.0)
    }
}

/// The complete state of an episode at one decision, as returned by
/// [`RlEnv::snapshot`]. Restoring it ([`RlEnv::restore`]) and applying the same
/// actions reproduces the original continuation exactly: observations,
/// rewards, `info` and the final report.
///
/// Internally it is the simulator as it was just before the current dispatch
/// round started, plus the decisions already taken in that round, which a
/// restore replays. (Decisions happen inside a round, part-way through an
/// event, where the simulator cannot be copied; a round does not change the
/// world until it ends, so replaying its first decisions is exact and cheap.)
pub struct EnvSnapshot {
    pub(crate) runner: SimulationRunner,
    pub(crate) state: PolicyState,
    pub(crate) prefix: Vec<ActionMsg>,
    pub(crate) candidates: Vec<RobotId>,
    pub(crate) decision_time_s: f64,
    pub(crate) seed: u64,
    pub(crate) reward_mode: crate::reward::RewardMode,
}

impl EnvSnapshot {
    /// Simulated time of the snapshotted decision, seconds.
    pub fn decision_time_s(&self) -> f64 {
        self.decision_time_s
    }

    /// Seed of the episode the snapshot was taken from.
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Number of valid actions (candidate robots) at the snapshotted decision.
    pub fn num_candidates(&self) -> usize {
        self.candidates.len()
    }

    /// An independent copy.
    pub fn try_clone(&self) -> Result<Self, SnapshotError> {
        Ok(Self {
            runner: self.runner.try_clone()?,
            state: self.state.try_clone()?,
            prefix: self.prefix.clone(),
            candidates: self.candidates.clone(),
            decision_time_s: self.decision_time_s,
            seed: self.seed,
            reward_mode: self.reward_mode,
        })
    }
}

impl RlEnv {
    pub fn new(scenario: ScenarioConfig, reward_cfg: RewardConfig) -> Self {
        Self {
            scenario,
            reward_cfg,
            snapshots: false,
            obs_version: ObsVersion::V0,
            obs_rx: None,
            action_tx: None,
            worker: None,
            shared_report: Arc::new(Mutex::new(None)),
            done: false,
            round_start: Arc::new(Mutex::new(None)),
            round_log: Arc::new(Mutex::new(Vec::new())),
            candidates: Vec::new(),
            decision_time_s: 0.0,
            seed: 0,
        }
    }

    /// Enable or disable snapshots for episodes started after this call.
    ///
    /// With snapshots on, the worker copies the simulator at the start of every
    /// dispatch round. That does not change trajectories, only cost.
    pub fn with_snapshots(mut self, on: bool) -> Self {
        self.snapshots = on;
        self
    }

    /// Use this observation layout for episodes started after this call.
    pub fn with_obs_version(mut self, v: ObsVersion) -> Self {
        self.obs_version = v;
        self
    }

    /// The observation layout.
    pub fn obs_version(&self) -> ObsVersion {
        self.obs_version
    }

    /// Whether snapshots are enabled.
    pub fn snapshots_enabled(&self) -> bool {
        self.snapshots
    }

    /// The scenario this env runs.
    pub fn scenario(&self) -> &ScenarioConfig {
        &self.scenario
    }

    /// Whether the current episode has ended.
    pub fn is_done(&self) -> bool {
        self.done
    }

    /// The report of the most recently completed episode, if any.
    pub fn last_report(&self) -> Option<SimulationReport> {
        self.shared_report.lock().unwrap().clone()
    }

    /// Start a new episode with the given seed and return the first observation.
    pub fn reset(&mut self, seed: u64) -> Observation {
        self.reset_with_info(seed).0
    }

    /// Like [`RlEnv::reset`], but also return the first decision's `StepInfo`
    /// (its `reward` is always zero and is not returned). If the episode
    /// produced no decisions at all, the info is the terminal one and
    /// [`RlEnv::is_done`] is true.
    pub fn reset_with_info(&mut self, seed: u64) -> (Observation, StepInfo) {
        // Drain and join any previous episode.
        self.abort_and_join();

        let mut scenario = self.scenario.clone();
        scenario.seed = seed;
        let heuristics = heuristics_for(&scenario);
        self.seed = seed;
        self.launch(
            Start::Fresh(Box::new(scenario)),
            PolicyState::new(heuristics),
            Vec::new(),
        )
    }

    /// A snapshot of the episode at the decision currently awaiting an action.
    /// Requires an env built [`with_snapshots`](RlEnv::with_snapshots).
    pub fn snapshot(&self) -> Result<EnvSnapshot, SnapshotError> {
        let (runner, state) = {
            let slot = self.round_start.lock().unwrap();
            let rs = self.current_round(&slot)?;
            (rs.runner.try_clone()?, rs.state.try_clone()?)
        };
        Ok(EnvSnapshot {
            runner,
            state,
            prefix: self.round_log.lock().unwrap().clone(),
            candidates: self.candidates.clone(),
            decision_time_s: self.decision_time_s,
            seed: self.seed,
            reward_mode: self.reward_cfg.mode,
        })
    }

    /// End the current episode (if any) and continue from `snapshot` instead.
    /// Returns the snapshotted decision's observation and info, like
    /// [`RlEnv::reset_with_info`]. The snapshot is not consumed and can be
    /// restored again.
    pub fn restore(
        &mut self,
        snapshot: &EnvSnapshot,
    ) -> Result<(Observation, StepInfo), SnapshotError> {
        if snapshot.reward_mode != self.reward_cfg.mode {
            return Err(SnapshotError::RewardModeMismatch);
        }
        let runner = snapshot.runner.try_clone()?;
        let state = snapshot.state.try_clone()?;
        self.abort_and_join();
        self.seed = snapshot.seed;
        Ok(self.launch(
            Start::Restore(Box::new(runner)),
            state,
            snapshot.prefix.clone(),
        ))
    }

    /// A new, independent env positioned at the decision currently awaiting
    /// an action in this one, with its observation and info. This env is not
    /// affected.
    pub fn fork(&self) -> Result<(RlEnv, Observation, StepInfo), SnapshotError> {
        let snap = self.snapshot()?;
        let mut env = RlEnv::new(self.scenario.clone(), self.reward_cfg.clone())
            .with_snapshots(self.snapshots)
            .with_obs_version(self.obs_version);
        let (obs, info) = env.restore(&snap)?;
        Ok((env, obs, info))
    }

    /// Rollout values of every valid action at the current decision: for each
    /// candidate `i`, the simulator is copied, action `i` is applied, and the
    /// rest of the horizon is played by `cfg.base`. See [`crate::rollout`].
    pub fn rollout(&self, cfg: &RolloutConfig) -> Result<RolloutScores, SnapshotError> {
        let slot = self.round_start.lock().unwrap();
        let rs = self.current_round(&slot)?;
        let prefix = self.round_log.lock().unwrap().clone();
        rollout::rollout_scores(
            &rs.runner,
            &rs.state,
            &prefix,
            self.candidates.len(),
            self.decision_time_s,
            cfg,
        )
        .map_err(SnapshotError::from)
    }

    fn current_round<'a>(&self, slot: &'a RoundStartSlot) -> Result<&'a RoundStart, SnapshotError> {
        if !self.snapshots {
            return Err(SnapshotError::Disabled);
        }
        if self.done || self.action_tx.is_none() {
            return Err(SnapshotError::NoDecision);
        }
        match slot {
            Some(Ok(rs)) => Ok(rs),
            Some(Err(e)) => Err(e.clone().into()),
            None => Err(SnapshotError::NoDecision),
        }
    }

    /// Spawn a worker for `start` and wait for its first message.
    fn launch(
        &mut self,
        start: Start,
        state: PolicyState,
        replay: Vec<ActionMsg>,
    ) -> (Observation, StepInfo) {
        let (obs_tx, obs_rx) = bounded::<Message>(1);
        let (action_tx, action_rx) = bounded::<ActionMsg>(1);

        // Reset the shared slots for this episode. New Arcs, so a worker that
        // is somehow still alive cannot write into them.
        self.shared_report = Arc::new(Mutex::new(None));
        self.round_start = Arc::new(Mutex::new(None));
        self.round_log = Arc::new(Mutex::new(Vec::new()));

        let ctx = WorkerCtx {
            reward_cfg: self.reward_cfg.clone(),
            snapshots: self.snapshots,
            obs_version: self.obs_version,
            state: Arc::new(Mutex::new(state)),
            report_slot: self.shared_report.clone(),
            round_start: self.round_start.clone(),
            round_log: self.round_log.clone(),
        };
        let worker = thread::spawn(move || run_worker(start, ctx, obs_tx, action_rx, replay));

        self.obs_rx = Some(obs_rx);
        self.action_tx = Some(action_tx);
        self.worker = Some(worker);
        self.done = false;

        // Receive the first message (the first decision, or a terminal if the
        // episode produced no allocation decisions at all).
        match self.obs_rx.as_ref().unwrap().recv() {
            Ok(Message::Decision { obs, info, .. }) => {
                self.note_decision(&obs, &info);
                (obs, info)
            }
            Ok(Message::Terminal { obs, info, .. }) => {
                self.done = true;
                self.join_worker();
                (obs, info)
            }
            Err(_) => {
                self.done = true;
                (Observation::zeros(), StepInfo::default())
            }
        }
    }

    fn note_decision(&mut self, obs: &Observation, info: &StepInfo) {
        self.candidates.clone_from(&obs.candidate_robot_ids);
        self.decision_time_s = info.sim_time_s;
    }

    /// Apply an action and advance to the next decision (or episode end).
    pub fn step(&mut self, action: ActionMsg) -> StepResult {
        if self.done {
            return StepResult {
                obs: Observation::zeros(),
                reward: 0.0,
                done: true,
                info: StepInfo::default(),
            };
        }

        let action_tx = self.action_tx.as_ref().expect("step called before reset");
        if action_tx.send(action).is_err() {
            self.done = true;
            return StepResult {
                obs: Observation::zeros(),
                reward: 0.0,
                done: true,
                info: StepInfo::default(),
            };
        }

        match self.obs_rx.as_ref().unwrap().recv() {
            Ok(Message::Decision { obs, reward, info }) => {
                self.note_decision(&obs, &info);
                StepResult {
                    obs,
                    reward,
                    done: false,
                    info,
                }
            }
            Ok(Message::Terminal { obs, reward, info }) => {
                self.done = true;
                self.join_worker();
                StepResult {
                    obs,
                    reward,
                    done: true,
                    info,
                }
            }
            Err(_) => {
                self.done = true;
                StepResult {
                    obs: Observation::zeros(),
                    reward: 0.0,
                    done: true,
                    info: StepInfo::default(),
                }
            }
        }
    }

    fn join_worker(&mut self) {
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }

    /// End an in-flight episode: reply Abort to the pending decision (after which
    /// the policy stops consulting the agent), wait for the terminal message and
    /// join the worker, so no thread is leaked across episodes.
    fn abort_and_join(&mut self) {
        if let (Some(tx), Some(rx)) = (self.action_tx.take(), self.obs_rx.take()) {
            loop {
                if tx.send(ActionMsg::Abort).is_err() {
                    break;
                }
                match rx.recv() {
                    Ok(Message::Decision { .. }) => continue,
                    Ok(Message::Terminal { .. }) | Err(_) => break,
                }
            }
        }
        self.join_worker();
    }
}

impl Drop for RlEnv {
    fn drop(&mut self) {
        self.abort_and_join();
    }
}

/// Everything a worker shares with its env.
struct WorkerCtx {
    reward_cfg: RewardConfig,
    snapshots: bool,
    obs_version: ObsVersion,
    state: Arc<Mutex<PolicyState>>,
    report_slot: Arc<Mutex<Option<SimulationReport>>>,
    round_start: Arc<Mutex<RoundStartSlot>>,
    round_log: Arc<Mutex<Vec<ActionMsg>>>,
}

/// Body of the simulation worker thread: run the episode to the horizon with
/// an [`RlPolicy`] in charge of allocation, then send the terminal message.
fn run_worker(
    start: Start,
    ctx: WorkerCtx,
    obs_tx: Sender<Message>,
    action_rx: Receiver<ActionMsg>,
    replay: Vec<ActionMsg>,
) {
    let obs_tx_terminal = obs_tx.clone();
    let policy = RlPolicy::new(obs_tx, action_rx, ctx.reward_cfg.clone(), ctx.state.clone())
        .with_round_log(ctx.round_log.clone())
        .with_replay(replay)
        .with_obs_version(ctx.obs_version);

    // Run to completion, then compute the final reward + metrics. The whole
    // thing is unwind-guarded so a simulator panic becomes a clean terminal
    // rather than a poisoned/hung channel.
    let result = catch_unwind(AssertUnwindSafe(|| {
        let mut runner = match start {
            Start::Fresh(scenario) => {
                let duration = scenario.simulation.duration_minutes;
                let warmup = scenario.simulation.warmup_minutes;
                let mut world = build_world_from_config(&scenario);
                // Attribution-shaped reward needs the per-task delay
                // attribution collector running.
                if ctx.reward_cfg.mode.needs_attribution() {
                    world.attribution_collector.enable();
                }
                let mut runner = SimulationRunner::new(world, duration, warmup);
                runner.initialize();
                runner
            }
            Start::Restore(runner) => *runner,
        };
        runner.world_mut().policies.task_allocation = Box::new(policy);

        loop {
            if ctx.snapshots && runner.next_is_dispatch() {
                // Copy the simulator before the round: snapshots taken at any
                // decision of this round restart from here and replay the
                // round's earlier decisions (`round_log`).
                let copy = runner.try_clone().and_then(|r| {
                    let state = ctx.state.lock().unwrap().try_clone()?;
                    Ok(RoundStart { runner: r, state })
                });
                *ctx.round_start.lock().unwrap() = Some(copy);
                ctx.round_log.lock().unwrap().clear();
            }
            if !runner.step() {
                break;
            }
        }
        let report = runner.report();
        let w = runner.world();
        let attribution = if w.attribution_collector.is_enabled() {
            Some(&w.attribution_collector)
        } else {
            None
        };
        let final_snap = reward::snapshot_from(&w.orders, &w.tasks, attribution);
        let open = open_orders(&w.orders, report.duration_s);
        (report, final_snap, open)
    }));
    // Release the round copy (it can be large) before the terminal handshake.
    *ctx.round_start.lock().unwrap() = None;

    let terminal = match result {
        Ok((report, final_snap, open)) => {
            let st = ctx.state.lock().unwrap();
            let prev = &st.reward_snap;
            let reward = reward::delta(prev, &final_snap, &ctx.reward_cfg);
            let info = StepInfo {
                completed_delta: final_snap.completed as i64 - prev.completed as i64,
                late_delta: final_snap.late as i64 - prev.late as i64,
                lateness_delta_s: final_snap.cum_lateness_s - prev.cum_lateness_s,
                pending: final_snap.pending,
                sim_time_s: report.duration_s,
                prev_choice: st.last_choice.map(|r| r.0),
                final_metrics: Some(final_metrics(&report, open)),
                errored: false,
            };
            *ctx.report_slot.lock().unwrap() = Some(report);
            (reward, info)
        }
        Err(_) => {
            let info = StepInfo {
                errored: true,
                ..Default::default()
            };
            (0.0, info)
        }
    };

    let _ = obs_tx_terminal.send(Message::Terminal {
        obs: Observation::zeros(),
        reward: terminal.0,
        info: terminal.1,
    });
}

/// One instance of every built-in heuristic, built by the same factory and from
/// the same policy config (e.g. auction weights) as a pure heuristic run.
fn heuristics_for(scenario: &ScenarioConfig) -> HeuristicSet {
    Heuristic::ALL
        .into_iter()
        .map(|h| {
            let mut cfg = scenario.policies.clone();
            cfg.task_allocation.alloc_type = h.name().to_string();
            (h, create_policies(&cfg).task_allocation)
        })
        .collect()
}

/// (open, open and overdue) order counts at simulated time `end_s`.
pub(crate) fn open_orders(
    orders: &std::collections::HashMap<waremax_core::OrderId, waremax_entities::Order>,
    end_s: f64,
) -> (u32, u32) {
    let mut open = 0u32;
    let mut overdue = 0u32;
    for o in orders.values().filter(|o| !o.is_complete()) {
        open += 1;
        if o.due_time.is_some_and(|d| d.as_seconds() <= end_s) {
            overdue += 1;
        }
    }
    (open, overdue)
}

pub(crate) fn final_metrics(
    report: &SimulationReport,
    (open, overdue): (u32, u32),
) -> FinalMetrics {
    // Prefer SLA-based on-time rate / lateness when available, matching the
    // `metrics_from_report` path on the Python side so the comparison table is
    // apples-to-apples. Fall back to completed-vs-late when no SLA data.
    let (on_time_rate, p95_lateness_s) = match &report.sla {
        Some(sla) => (1.0 - sla.sla_miss_rate, sla.p95_lateness_s),
        None => {
            let rate = if report.orders_completed > 0 {
                (report.orders_completed.saturating_sub(report.orders_late)) as f64
                    / report.orders_completed as f64
            } else {
                0.0
            };
            (rate, 0.0)
        }
    };
    let on_time = report.orders_completed.saturating_sub(report.orders_late);
    let denom = report.orders_completed + overdue;
    let service_level = if denom > 0 {
        on_time as f64 / denom as f64
    } else {
        0.0
    };
    FinalMetrics {
        orders_open: open,
        orders_open_overdue: overdue,
        service_level,
        orders_completed: report.orders_completed,
        orders_late: report.orders_late,
        avg_cycle_time_s: report.avg_cycle_time_s,
        p95_cycle_time_s: report.p95_cycle_time_s,
        p95_lateness_s,
        throughput_per_hour: report.throughput_per_hour,
        on_time_rate,
        robot_utilization: report.robot_utilization,
    }
}
