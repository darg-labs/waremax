//! Observation construction for the RL task-allocation MDP.
//!
//! An [`Observation`] is a fully-owned, fixed-shape snapshot of the world at a
//! single allocation decision point. It is built from a [`PolicyContext`] and
//! must contain no borrows so it can be sent across a channel to the agent.
//!
//! Candidate robots (the available ones) occupy the first rows of `robot_feats`,
//! sorted by `RobotId.0` for determinism (HashMap iteration order is otherwise
//! randomized per-process), and `action_mask[i]` marks row `i` as a real
//! candidate. The action is an index into these rows.

use waremax_core::{RobotId, TaskId};
use waremax_entities::Robot;
use waremax_policies::PolicyContext;

/// Maximum number of robots the observation/action space supports.
pub const MAX_ROBOTS: usize = 64;
/// Number of features per robot row.
pub const ROBOT_FEATS: usize = 8;
/// Number of task-level features.
pub const TASK_FEATS: usize = 6;

// Normalization constants (rough; exact values are not critical for a baseline).
const DIST_NORM: f64 = 50.0;
const TRAVEL_NORM: f64 = 1000.0;
const QUEUE_NORM: f64 = 10.0;
const TASKS_DONE_NORM: f64 = 100.0;
const PENDING_NORM: f64 = 50.0;
const DUE_CLAMP_MIN: f64 = 120.0; // +/- 120 minutes window
const PHASE_NORM_S: f64 = 7200.0; // 2-hour phase scale

/// Robot features per row in the v1 observation layout ([`ObsVersion::V1`]).
pub const ROBOT_FEATS_V1: usize = 10;
/// Task features in the v1 observation layout ([`ObsVersion::V1`]).
pub const TASK_FEATS_V1: usize = 7;
const SPEED_NORM: f64 = 3.0; // m/s
const ETA_NORM_S: f64 = 120.0;
const SLACK_NORM_MIN: f64 = 5.0;

/// Observation layout. `V0` is the original layout of the `-v0` environments.
/// `V1` (the `-v1` environments) appends features that the v1 scenarios make
/// decision-relevant: per robot, its maximum speed (/ 3 m/s) and its estimated
/// travel time to the pickup (/ 120 s); per task, the time until its order is
/// due in minutes / 5, clamped to [-1, 1] (the v0 due-time feature is scaled
/// by 120 minutes, too coarse to tell a 1-minute order from a 4-minute one).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ObsVersion {
    #[default]
    V0,
    V1,
}

impl ObsVersion {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::V0),
            1 => Some(Self::V1),
            _ => None,
        }
    }

    /// Features per robot row.
    pub fn robot_feats(self) -> usize {
        match self {
            Self::V0 => ROBOT_FEATS,
            Self::V1 => ROBOT_FEATS_V1,
        }
    }

    /// Task features.
    pub fn task_feats(self) -> usize {
        match self {
            Self::V0 => TASK_FEATS,
            Self::V1 => TASK_FEATS_V1,
        }
    }
}

/// Maximum number of open orders listed in [`DecisionContext::open_orders`].
pub const MAX_OPEN_ORDERS: usize = 32;

/// Raw (unnormalised) description of one candidate robot.
///
/// Row `i` of [`DecisionContext::candidates`] describes the same robot as row `i`
/// of [`Observation::robot_feats`], so an index chosen from either view decodes
/// to the same robot. Used by text and tool-calling interfaces; the numeric
/// observation does not depend on it.
#[derive(Debug, Clone)]
pub struct CandidateInfo {
    pub robot_id: u32,
    pub node: u32,
    /// Euclidean distance from the robot to the task's pickup node, metres.
    pub distance_m: f64,
    /// `distance_m / max_speed_mps`: a lower bound on travel-to-pickup time, seconds.
    pub est_travel_s: f64,
    pub queue_len: usize,
    /// Battery state of charge in [0, 1].
    pub battery_soc: f64,
    pub tasks_completed: u32,
}

/// Raw summary of one order that is not yet complete.
#[derive(Debug, Clone)]
pub struct OrderInfo {
    pub order_id: u32,
    pub arrival_s: f64,
    /// Due time, seconds of simulated time (absent when the order has no SLA).
    pub due_s: Option<f64>,
    pub tasks_total: u32,
    pub tasks_completed: u32,
}

/// Raw, human-readable context for the decision an [`Observation`] encodes.
#[derive(Debug, Clone, Default)]
pub struct DecisionContext {
    /// Simulated time of the decision, seconds since the start of the episode.
    pub sim_time_s: f64,
    pub task_id: u32,
    pub order_id: Option<u32>,
    /// Due time of the task's order, seconds of simulated time.
    pub due_s: Option<f64>,
    pub quantity: u32,
    pub pickup_node: u32,
    /// Destination station's string id (e.g. "S1").
    pub station: String,
    pub station_queue: usize,
    /// Number of pending (unassigned) tasks, including this one.
    pub pending_tasks: usize,
    /// Candidate robots, in action-index order.
    pub candidates: Vec<CandidateInfo>,
    /// Up to [`MAX_OPEN_ORDERS`] incomplete orders, earliest due time first
    /// (orders without a due time last), ties broken by order id.
    pub open_orders: Vec<OrderInfo>,
    /// Total number of incomplete orders (may exceed `open_orders.len()`).
    pub open_orders_total: usize,
}

/// A fixed-shape, fully-owned observation at one allocation decision point.
#[derive(Debug, Clone)]
pub struct Observation {
    /// Flattened `MAX_ROBOTS * ROBOT_FEATS`; row `r` is candidate `r` (or zero-padded).
    pub robot_feats: Vec<f32>,
    /// Length `MAX_ROBOTS`; `true` if row `r` is a real available candidate.
    pub action_mask: Vec<bool>,
    /// Length `TASK_FEATS`; features of the task being allocated.
    pub task_feats: Vec<f32>,
    /// Actual `RobotId` for each filled row, in row order. Length == number of candidates.
    /// Used to decode the agent's action index back into a robot.
    pub candidate_robot_ids: Vec<RobotId>,
    /// Raw context for text/tool interfaces (empty on terminal observations).
    pub context: DecisionContext,
}

impl Observation {
    /// An all-zero observation with an all-false mask (used for terminal steps).
    pub fn zeros() -> Self {
        Self {
            robot_feats: vec![0.0; MAX_ROBOTS * ROBOT_FEATS],
            action_mask: vec![false; MAX_ROBOTS],
            task_feats: vec![0.0; TASK_FEATS],
            candidate_robot_ids: Vec::new(),
            context: DecisionContext::default(),
        }
    }
}

/// Build an observation for allocating `task_id`.
///
/// Returns `None` when there are no available candidate robots — the caller
/// treats this as "no decision needed" and never consults the agent, keeping
/// every emitted decision guaranteed to have at least one valid action.
pub fn build_observation(ctx: &PolicyContext, task_id: TaskId) -> Option<Observation> {
    let task = ctx.tasks.get(&task_id)?;
    let pickup = task.source.access_node;

    // Collect available robots and sort by id.0 for determinism.
    let mut candidates: Vec<&Robot> = ctx.robots.values().filter(|r| r.is_available()).collect();
    if candidates.is_empty() {
        return None;
    }
    candidates.sort_by_key(|r| r.id.0);
    candidates.truncate(MAX_ROBOTS);

    let (px, py) = node_xy(ctx, pickup);

    let mut robot_feats = vec![0.0f32; MAX_ROBOTS * ROBOT_FEATS];
    let mut action_mask = vec![false; MAX_ROBOTS];
    let mut candidate_robot_ids = Vec::with_capacity(candidates.len());
    let mut candidate_infos = Vec::with_capacity(candidates.len());

    for (row, robot) in candidates.iter().enumerate() {
        let (rx, ry) = node_xy(ctx, robot.current_node);
        let dist = ctx.map.euclidean_distance(robot.current_node, pickup);
        let base = row * ROBOT_FEATS;
        robot_feats[base] = norm(dist, DIST_NORM);
        robot_feats[base + 1] = robot.battery.soc as f32;
        robot_feats[base + 2] = norm(robot.task_queue.len() as f64, QUEUE_NORM);
        robot_feats[base + 3] = 1.0; // availability flag (always 1 for a candidate row)
        robot_feats[base + 4] = norm(robot.tasks_completed as f64, TASKS_DONE_NORM);
        robot_feats[base + 5] = ((rx - px) / DIST_NORM).clamp(-1.0, 1.0) as f32;
        robot_feats[base + 6] = ((ry - py) / DIST_NORM).clamp(-1.0, 1.0) as f32;
        robot_feats[base + 7] = norm(robot.total_distance, TRAVEL_NORM);
        action_mask[row] = true;
        candidate_robot_ids.push(robot.id);
        candidate_infos.push(CandidateInfo {
            robot_id: robot.id.0,
            node: robot.current_node.0,
            distance_m: dist,
            est_travel_s: dist / robot.max_speed_mps.max(0.1),
            queue_len: robot.task_queue.len(),
            battery_soc: robot.battery.soc,
            tasks_completed: robot.tasks_completed,
        });
    }

    // Task features.
    let now_s = ctx.current_time.as_seconds();
    let time_to_due = match task.order_id.and_then(|oid| ctx.orders.get(&oid)) {
        Some(order) => match order.due_time {
            Some(due) => {
                let mins = (due.as_seconds() - now_s) / 60.0;
                (mins / DUE_CLAMP_MIN).clamp(-1.0, 1.0)
            }
            None => 0.0,
        },
        None => 0.0,
    };
    let pending = ctx.tasks.values().filter(|t| t.is_pending()).count();
    let station_queue = ctx
        .stations
        .get(&task.destination_station)
        .map(|s| s.queue_length())
        .unwrap_or(0);

    let order_due_s = task
        .order_id
        .and_then(|oid| ctx.orders.get(&oid))
        .and_then(|o| o.due_time)
        .map(|d| d.as_seconds());
    let mut open: Vec<OrderInfo> = ctx
        .orders
        .values()
        .filter(|o| !o.is_complete())
        .map(|o| OrderInfo {
            order_id: o.id.0,
            arrival_s: o.arrival_time.as_seconds(),
            due_s: o.due_time.map(|d| d.as_seconds()),
            tasks_total: o.tasks_total,
            tasks_completed: o.tasks_completed,
        })
        .collect();
    let open_orders_total = open.len();
    // Earliest due first, orders without a due time last, ties by id: a total
    // order, so the listing is independent of HashMap iteration order.
    open.sort_by(|a, b| {
        let ka = a.due_s.unwrap_or(f64::INFINITY);
        let kb = b.due_s.unwrap_or(f64::INFINITY);
        ka.total_cmp(&kb).then(a.order_id.cmp(&b.order_id))
    });
    open.truncate(MAX_OPEN_ORDERS);
    let context = DecisionContext {
        sim_time_s: now_s,
        task_id: task.id.0,
        order_id: task.order_id.map(|o| o.0),
        due_s: order_due_s,
        quantity: task.quantity,
        pickup_node: pickup.0,
        station: ctx
            .stations
            .get(&task.destination_station)
            .map(|s| s.string_id.clone())
            .unwrap_or_default(),
        station_queue,
        pending_tasks: pending,
        candidates: candidate_infos,
        open_orders: open,
        open_orders_total,
    };

    let task_feats = vec![
        time_to_due as f32,
        norm(task.quantity as f64, QUEUE_NORM),
        norm(pending as f64, PENDING_NORM),
        (candidates.len() as f64 / MAX_ROBOTS as f64) as f32,
        (now_s / PHASE_NORM_S).clamp(0.0, 1.0) as f32,
        norm(station_queue as f64, QUEUE_NORM),
    ];

    Some(Observation {
        robot_feats,
        action_mask,
        task_feats,
        candidate_robot_ids,
        context,
    })
}

/// [`build_observation`] in the given layout.
pub fn build_observation_versioned(
    ctx: &PolicyContext,
    task_id: TaskId,
    version: ObsVersion,
) -> Option<Observation> {
    let mut obs = build_observation(ctx, task_id)?;
    if version == ObsVersion::V1 {
        extend_to_v1(&mut obs, ctx);
    }
    Some(obs)
}

/// Widen a v0 observation to the v1 layout (see [`ObsVersion::V1`]).
fn extend_to_v1(obs: &mut Observation, ctx: &PolicyContext) {
    let mut rf = vec![0.0f32; MAX_ROBOTS * ROBOT_FEATS_V1];
    for (row, id) in obs.candidate_robot_ids.iter().enumerate() {
        let dst = row * ROBOT_FEATS_V1;
        let src = row * ROBOT_FEATS;
        rf[dst..dst + ROBOT_FEATS].copy_from_slice(&obs.robot_feats[src..src + ROBOT_FEATS]);
        let speed = ctx.robots.get(id).map(|r| r.max_speed_mps).unwrap_or(0.0);
        rf[dst + ROBOT_FEATS] = norm(speed, SPEED_NORM);
        rf[dst + ROBOT_FEATS + 1] = norm(obs.context.candidates[row].est_travel_s, ETA_NORM_S);
    }
    obs.robot_feats = rf;
    let slack = obs
        .context
        .due_s
        .map(|due| ((due - obs.context.sim_time_s) / 60.0 / SLACK_NORM_MIN).clamp(-1.0, 1.0))
        .unwrap_or(0.0);
    obs.task_feats.push(slack as f32);
}

fn node_xy(ctx: &PolicyContext, node: waremax_core::NodeId) -> (f64, f64) {
    ctx.map
        .get_node(node)
        .map(|n| (n.x, n.y))
        .unwrap_or((0.0, 0.0))
}

fn norm(v: f64, scale: f64) -> f32 {
    (v / scale).clamp(0.0, 1.0) as f32
}
