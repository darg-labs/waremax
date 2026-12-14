//! The `RlPolicy`: a `TaskAllocationPolicy` whose decisions come from an
//! external agent over channels.
//!
//! `allocate` builds an observation, computes the reward accrued since the
//! previous decision, sends both to the agent, and blocks for the chosen
//! action. Control is inverted without touching the event handler: from the
//! simulator's perspective this is just another allocation policy.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use crossbeam_channel::{bounded, Receiver, Sender};
use waremax_core::{RobotId, TaskId};
use waremax_policies::{PolicyContext, TaskAllocationPolicy};
use waremax_sim::SnapshotUnsupported;

use crate::observation::{build_observation_versioned, ObsVersion};
use crate::protocol::{ActionMsg, Heuristic, Message, StepInfo};
use crate::reward::{self, RewardConfig, RewardMode, RewardSnapshot};

/// Built-in heuristic instances an agent can delegate a decision to.
pub type HeuristicSet = Vec<(Heuristic, Box<dyn TaskAllocationPolicy>)>;

/// Copy a heuristic set, including each heuristic's internal state.
pub(crate) fn clone_heuristics(h: &HeuristicSet) -> Result<HeuristicSet, SnapshotUnsupported> {
    h.iter()
        .map(|(kind, p)| {
            p.clone_box()
                .map(|b| (*kind, b))
                .ok_or_else(|| SnapshotUnsupported(p.name().to_string()))
        })
        .collect()
}

/// Mutable per-episode state of an [`RlPolicy`]. Kept separate from the
/// channels so a snapshot can copy it and a restored episode can resume from it.
pub struct PolicyState {
    /// Aggregates at the previous decision; the next reward is the delta from it.
    pub reward_snap: RewardSnapshot,
    /// Routed mode only: the controllable cost of the *previous* decision,
    /// charged to it by emitting it with the reward returned for that action.
    pub pending_cost: f32,
    /// Built-in heuristics the agent can delegate a decision to
    /// ([`ActionMsg::Heuristic`]); one stateful instance each per episode.
    pub heuristics: HeuristicSet,
    /// Robot returned by the most recent decision.
    pub last_choice: Option<RobotId>,
}

impl PolicyState {
    pub fn new(heuristics: HeuristicSet) -> Self {
        Self {
            reward_snap: RewardSnapshot::default(),
            pending_cost: 0.0,
            heuristics,
            last_choice: None,
        }
    }

    /// Deep copy, including the heuristics' internal state.
    pub fn try_clone(&self) -> Result<Self, SnapshotUnsupported> {
        Ok(Self {
            reward_snap: self.reward_snap.clone(),
            pending_cost: self.pending_cost,
            heuristics: clone_heuristics(&self.heuristics)?,
            last_choice: self.last_choice,
        })
    }
}

/// Allocation policy driven by an external agent over channels.
pub struct RlPolicy {
    obs_tx: Sender<Message>,
    action_rx: Receiver<ActionMsg>,
    reward_cfg: RewardConfig,
    /// Shared with the env worker, which reads it for the terminal reward and
    /// copies it at the start of each dispatch round for snapshots. Interior
    /// mutability is required because the trait method takes `&self` and the
    /// trait is `Sync`.
    state: Arc<Mutex<PolicyState>>,
    /// Actions to apply, in order, before consulting the agent again. Used to
    /// restore a snapshot taken in the middle of a dispatch round: the round is
    /// re-run from its start and the decisions already taken are replayed.
    replay: Mutex<VecDeque<ActionMsg>>,
    /// Every action applied in the current dispatch round (cleared by the env
    /// worker at the start of each round); a snapshot records it as the replay.
    round_log: Arc<Mutex<Vec<ActionMsg>>>,
    /// Set once the agent sends [`ActionMsg::Abort`]: every later decision
    /// returns `None` without consulting the agent, so the worker runs the
    /// rest of the (discarded) episode to the horizon without channel traffic.
    aborted: AtomicBool,
    /// Observation layout sent to the agent.
    obs_version: ObsVersion,
}

impl RlPolicy {
    pub fn new(
        obs_tx: Sender<Message>,
        action_rx: Receiver<ActionMsg>,
        reward_cfg: RewardConfig,
        state: Arc<Mutex<PolicyState>>,
    ) -> Self {
        Self {
            obs_tx,
            action_rx,
            reward_cfg,
            state,
            replay: Mutex::new(VecDeque::new()),
            round_log: Arc::new(Mutex::new(Vec::new())),
            aborted: AtomicBool::new(false),
            obs_version: ObsVersion::V0,
        }
    }

    /// Observation layout to send (default [`ObsVersion::V0`]).
    pub fn with_obs_version(mut self, v: ObsVersion) -> Self {
        self.obs_version = v;
        self
    }

    /// Share the per-round action log with the caller.
    pub fn with_round_log(mut self, log: Arc<Mutex<Vec<ActionMsg>>>) -> Self {
        self.round_log = log;
        self
    }

    /// Apply these actions to the next decisions without consulting the agent.
    pub fn with_replay(self, actions: Vec<ActionMsg>) -> Self {
        *self.replay.lock().unwrap() = actions.into();
        self
    }

    /// Controllable cost of assigning `chosen` to `task_id`: estimated
    /// travel-to-pickup time plus the robot's current backlog. Zero for a no-op.
    fn routed_decision_cost(
        &self,
        ctx: &PolicyContext,
        task_id: TaskId,
        chosen: Option<RobotId>,
    ) -> f32 {
        let (Some(robot_id), Some(task)) = (chosen, ctx.tasks.get(&task_id)) else {
            return 0.0;
        };
        let Some(robot) = ctx.robots.get(&robot_id) else {
            return 0.0;
        };
        let dist = ctx
            .map
            .euclidean_distance(robot.current_node, task.source.access_node);
        let travel_min = (dist / robot.max_speed_mps.max(0.1)) / 60.0;
        let backlog = robot.task_queue.len() as f64;
        reward::decision_cost(travel_min, backlog, &self.reward_cfg)
    }
}

impl TaskAllocationPolicy for RlPolicy {
    fn allocate(&self, ctx: &PolicyContext, task_id: TaskId) -> Option<RobotId> {
        if self.aborted.load(Ordering::Relaxed) {
            return None;
        }
        // No available candidates => no decision; never consult the agent.
        let obs = build_observation_versioned(ctx, task_id, self.obs_version)?;
        let candidate_ids = obs.candidate_robot_ids.clone();

        // Reward = global delta since the previous decision; then advance the
        // snapshot. In routed mode, subtract the previous decision's own
        // controllable cost (charged to the action that incurred it).
        let cur = reward::snapshot_from(ctx.orders, ctx.tasks, ctx.attribution);
        let (reward, info) = {
            let mut st = self.state.lock().unwrap();
            let mut reward = reward::delta(&st.reward_snap, &cur, &self.reward_cfg);
            if self.reward_cfg.mode == RewardMode::Routed {
                reward -= st.pending_cost;
            }
            let info = StepInfo {
                completed_delta: cur.completed as i64 - st.reward_snap.completed as i64,
                late_delta: cur.late as i64 - st.reward_snap.late as i64,
                lateness_delta_s: cur.cum_lateness_s - st.reward_snap.cum_lateness_s,
                pending: cur.pending,
                sim_time_s: ctx.current_time.as_seconds(),
                prev_choice: st.last_choice.map(|r| r.0),
                final_metrics: None,
                errored: false,
            };
            st.reward_snap = cur;
            (reward, info)
        };

        // A replayed action is applied without consulting the agent. Otherwise
        // hand the decision to the agent and block for its action. A send/recv
        // error means the env was dropped mid-episode: bail out gracefully.
        let replayed = self.replay.lock().unwrap().pop_front();
        let action = match replayed {
            Some(a) => a,
            None => {
                if self
                    .obs_tx
                    .send(Message::Decision { obs, reward, info })
                    .is_err()
                {
                    return None;
                }
                self.action_rx.recv().unwrap_or(ActionMsg::Abort)
            }
        };

        let mut st = self.state.lock().unwrap();
        let chosen = match action {
            ActionMsg::Choose(i) => candidate_ids.get(i).copied(),
            ActionMsg::Heuristic(h) => st
                .heuristics
                .iter()
                .find(|(kind, _)| *kind == h)
                .and_then(|(_, policy)| policy.allocate(ctx, task_id)),
            ActionMsg::NoOp => None,
            ActionMsg::Abort => {
                self.aborted.store(true, Ordering::Relaxed);
                None
            }
        };
        if !matches!(action, ActionMsg::Abort) {
            self.round_log.lock().unwrap().push(action);
        }
        st.last_choice = chosen;

        // Routed mode: compute the controllable cost of THIS assignment and
        // stash it so it is charged to this action on the next reward emission.
        if self.reward_cfg.mode == RewardMode::Routed {
            st.pending_cost = self.routed_decision_cost(ctx, task_id, chosen);
        }

        chosen
    }

    fn name(&self) -> &'static str {
        "rl_agent"
    }

    /// The copy kept inside a world snapshot is inert: it is never consulted,
    /// because restoring a snapshot installs a fresh `RlPolicy` built from the
    /// snapshot's [`PolicyState`]. It allocates nothing if it ever is.
    fn clone_box(&self) -> Option<Box<dyn TaskAllocationPolicy>> {
        let (obs_tx, _) = bounded(1);
        let (_, action_rx) = bounded(1);
        Some(Box::new(Self {
            obs_tx,
            action_rx,
            reward_cfg: self.reward_cfg.clone(),
            state: Arc::new(Mutex::new(PolicyState::new(Vec::new()))),
            replay: Mutex::new(VecDeque::new()),
            round_log: Arc::new(Mutex::new(Vec::new())),
            aborted: AtomicBool::new(true),
            obs_version: self.obs_version,
        }))
    }
}
