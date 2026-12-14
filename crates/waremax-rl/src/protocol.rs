//! Message protocol between the simulation worker thread and the driving agent.
//!
//! The worker sends [`Message`]s out (an observation at a decision point, or a
//! terminal at episode end); the agent sends [`ActionMsg`]s back. Two bounded(1)
//! channels enforce a strict ping-pong handshake so exactly one side runs at a
//! time — which is what preserves determinism across the boundary.

use crate::observation::Observation;

/// Per-step diagnostic info (mirrors the reward breakdown; also carries final
/// metrics on the terminal message).
#[derive(Debug, Clone, Default)]
pub struct StepInfo {
    pub completed_delta: i64,
    pub late_delta: i64,
    pub lateness_delta_s: f64,
    pub pending: usize,
    pub sim_time_s: f64,
    /// Robot the *previous* decision handed to the simulator (`None` for a
    /// no-op, an invalid index, or a heuristic that found no robot). The
    /// simulator may still drop that assignment if the robot was already
    /// claimed earlier in the same dispatch round.
    pub prev_choice: Option<u32>,
    /// Populated only on the terminal step.
    pub final_metrics: Option<FinalMetrics>,
    /// True if the episode ended because the simulation worker panicked.
    pub errored: bool,
}

/// End-of-episode summary metrics, surfaced to the agent in `info`.
#[derive(Debug, Clone)]
pub struct FinalMetrics {
    pub orders_completed: u32,
    pub orders_late: u32,
    pub avg_cycle_time_s: f64,
    pub p95_cycle_time_s: f64,
    /// SLA p95 lateness (seconds past due); 0 when no SLA data.
    pub p95_lateness_s: f64,
    pub throughput_per_hour: f64,
    pub on_time_rate: f64,
    pub robot_utilization: f64,
    /// Orders not yet complete when the horizon is reached.
    pub orders_open: u32,
    /// Of those, orders whose due time had already passed at the horizon.
    pub orders_open_overdue: u32,
    /// On-time completions / (completions + `orders_open_overdue`), in [0, 1].
    /// Unlike `on_time_rate`, this also charges work left unserved past its
    /// due time, so it cannot be raised by leaving hard orders open.
    pub service_level: f64,
}

/// A message from the simulation worker to the agent.
#[derive(Debug, Clone)]
pub enum Message {
    /// A decision is required: pick a candidate for the current task.
    Decision {
        obs: Observation,
        reward: f32,
        info: StepInfo,
    },
    /// The episode has finished; no further actions are consumed.
    Terminal {
        obs: Observation,
        reward: f32,
        info: StepInfo,
    },
}

/// A built-in heuristic dispatcher the agent can delegate a decision to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Heuristic {
    NearestRobot,
    LeastBusy,
    RoundRobin,
    Auction,
    WorkloadBalanced,
}

impl Heuristic {
    pub const ALL: [Heuristic; 5] = [
        Heuristic::NearestRobot,
        Heuristic::LeastBusy,
        Heuristic::RoundRobin,
        Heuristic::Auction,
        Heuristic::WorkloadBalanced,
    ];

    /// The scenario-config name of this heuristic (`policies.task_allocation.type`).
    pub fn name(self) -> &'static str {
        match self {
            Heuristic::NearestRobot => "nearest_robot",
            Heuristic::LeastBusy => "least_busy",
            Heuristic::RoundRobin => "round_robin",
            Heuristic::Auction => "auction",
            Heuristic::WorkloadBalanced => "workload_balanced",
        }
    }

    /// Parse a scenario-config name; `None` if unknown.
    pub fn from_name(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|h| h.name() == s)
    }
}

/// A message from the agent to the simulation worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActionMsg {
    /// Choose the candidate at this index into `Observation::candidate_robot_ids`.
    /// An out-of-range index allocates no robot, like [`ActionMsg::NoOp`].
    Choose(usize),
    /// Explicitly allocate no robot this round (`allocate` returns `None`). The
    /// task stays pending and is offered again at the next dispatch round.
    NoOp,
    /// Let a built-in heuristic make this decision. The heuristic instance is
    /// built from the scenario's policy config once per episode and keeps its
    /// own state (e.g. the round-robin cursor) across delegated decisions, so
    /// delegating every decision reproduces a pure heuristic run exactly.
    Heuristic(Heuristic),
    /// Abort the in-flight episode (used when resetting early). The policy stops
    /// consulting the agent, the worker runs the discarded remainder of the
    /// episode to the horizon and sends a terminal message.
    Abort,
}
