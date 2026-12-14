//! Task allocation policies

use crate::traits::{PolicyContext, TaskAllocationPolicy};
use std::sync::atomic::{AtomicUsize, Ordering};
use waremax_core::{NodeId, RobotId, TaskId};
use waremax_entities::{Robot, TaskStatus};

/// Estimated seconds until `robot` could reach `pickup`, and whether it is
/// busy. Idle robots: straight-line travel time. Busy robots: the rest of
/// their current task (travel to its pickup if not yet collected, travel to
/// its station, expected service there including the queue ahead), then travel
/// from that station to `pickup`. `None` for robots that cannot take work
/// (failed, due for maintenance, or busy with something other than a task,
/// such as charging).
pub fn estimated_time_to_pickup(
    ctx: &PolicyContext,
    robot: &Robot,
    pickup: NodeId,
) -> Option<(f64, bool)> {
    if robot.maintenance.is_failed || robot.maintenance.needs_maintenance() {
        return None;
    }
    let v = robot.max_speed_mps.max(0.1);
    if robot.is_available() {
        return Some((
            ctx.map.euclidean_distance(robot.current_node, pickup) / v,
            false,
        ));
    }
    let task = robot.current_task.and_then(|t| ctx.tasks.get(&t))?;
    let station = ctx.stations.get(&task.destination_station)?;
    let to_station = match task.status {
        TaskStatus::MovingToStation => ctx.map.euclidean_distance(robot.current_node, station.node),
        TaskStatus::AtStation | TaskStatus::Completed | TaskStatus::Failed { .. } => 0.0,
        _ => {
            ctx.map
                .euclidean_distance(robot.current_node, task.source.access_node)
                + ctx
                    .map
                    .euclidean_distance(task.source.access_node, station.node)
        }
    };
    let service = station.service_time.calculate(task.quantity).as_seconds();
    let queue_ahead = station.queue_length() as f64 / station.concurrency.max(1) as f64;
    let remaining = to_station / v + service * (1.0 + queue_ahead);
    let onward = ctx.map.euclidean_distance(station.node, pickup) / v;
    Some((remaining + onward, true))
}

/// Pick the lowest-cost robot among all robots that can take work. Returns
/// `None` (leave the task pending) if the winner is busy, so the task waits
/// for it instead of going to a worse idle robot. Ties go to the lower id.
fn best_including_busy(mut costs: Vec<(RobotId, f64, bool)>) -> Option<RobotId> {
    costs.sort_by(|a, b| {
        a.1.partial_cmp(&b.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0 .0.cmp(&b.0 .0))
    });
    match costs.first() {
        Some((id, _, false)) => Some(*id),
        _ => None,
    }
}

/// Penalty, in seconds, `auction` adds per unit of `queue_weight` for a robot
/// that is still busy (with `consider_busy`).
const BUSY_PENALTY_S: f64 = 60.0;

/// Weight `workload_balanced` gives to a robot's accumulated work (seconds of
/// work per second of travel), with `consider_busy`.
const BALANCE_WEIGHT: f64 = 0.25;

/// Allocate tasks to the nearest idle robot
#[derive(Clone)]
pub struct NearestRobotPolicy;

impl NearestRobotPolicy {
    pub fn new() -> Self {
        Self
    }
}

impl Default for NearestRobotPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl TaskAllocationPolicy for NearestRobotPolicy {
    fn clone_box(&self) -> Option<Box<dyn TaskAllocationPolicy>> {
        Some(Box::new(self.clone()))
    }

    fn allocate(&self, ctx: &PolicyContext, task_id: TaskId) -> Option<RobotId> {
        let task = ctx.tasks.get(&task_id)?;
        let pickup_node = task.source.access_node;

        // Find idle robots and calculate distance to pickup
        let mut candidates: Vec<(RobotId, f64)> = ctx
            .robots
            .values()
            .filter(|r| r.is_available())
            .map(|r| {
                let dist = ctx.map.euclidean_distance(r.current_node, pickup_node);
                (r.id, dist)
            })
            .collect();

        // Sort by distance (nearest first), tie-broken by robot id so the
        // choice is independent of HashMap iteration order.
        candidates.sort_by(|a, b| {
            a.1.partial_cmp(&b.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0 .0.cmp(&b.0 .0))
        });

        candidates.first().map(|(id, _)| *id)
    }

    fn name(&self) -> &'static str {
        "nearest_robot"
    }
}

/// Round-robin task allocation - cycles through available robots
pub struct RoundRobinPolicy {
    last_index: AtomicUsize,
}

impl RoundRobinPolicy {
    pub fn new() -> Self {
        Self {
            last_index: AtomicUsize::new(0),
        }
    }
}

impl Clone for RoundRobinPolicy {
    fn clone(&self) -> Self {
        Self {
            last_index: AtomicUsize::new(self.last_index.load(Ordering::Relaxed)),
        }
    }
}

impl Default for RoundRobinPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl TaskAllocationPolicy for RoundRobinPolicy {
    fn clone_box(&self) -> Option<Box<dyn TaskAllocationPolicy>> {
        Some(Box::new(self.clone()))
    }

    fn allocate(&self, ctx: &PolicyContext, _task_id: TaskId) -> Option<RobotId> {
        let mut available: Vec<_> = ctx.robots.values().filter(|r| r.is_available()).collect();

        if available.is_empty() {
            return None;
        }

        // Sort by robot ID for deterministic ordering
        available.sort_by_key(|r| r.id.0);

        let idx = self.last_index.fetch_add(1, Ordering::Relaxed) % available.len();

        Some(available[idx].id)
    }

    fn name(&self) -> &'static str {
        "round_robin"
    }
}

/// Allocate tasks to the robot with the smallest task queue
#[derive(Clone)]
pub struct LeastBusyPolicy;

impl LeastBusyPolicy {
    pub fn new() -> Self {
        Self
    }
}

impl Default for LeastBusyPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl TaskAllocationPolicy for LeastBusyPolicy {
    fn clone_box(&self) -> Option<Box<dyn TaskAllocationPolicy>> {
        Some(Box::new(self.clone()))
    }

    fn allocate(&self, ctx: &PolicyContext, _task_id: TaskId) -> Option<RobotId> {
        ctx.robots
            .values()
            .filter(|r| r.is_available())
            .min_by_key(|r| (r.task_queue.len(), r.id.0))
            .map(|r| r.id)
    }

    fn name(&self) -> &'static str {
        "least_busy"
    }
}

// === v1: Additional Task Allocation Policies ===

/// Auction-based task allocation
/// Each robot "bids" based on estimated completion cost
#[derive(Clone)]
pub struct AuctionPolicy {
    /// Weight for travel distance in bid calculation
    travel_weight: f64,
    /// Weight for current queue size
    queue_weight: f64,
    /// Bid with busy robots too (see `TaskAllocationConfig::consider_busy`).
    consider_busy: bool,
}

impl AuctionPolicy {
    pub fn new(travel_weight: f64, queue_weight: f64) -> Self {
        Self {
            travel_weight,
            queue_weight,
            consider_busy: false,
        }
    }

    /// Let busy robots bid: a robot's bid is
    /// `travel_weight * (estimated seconds until it can reach the pickup)`
    /// plus `queue_weight * 60 s` if it is busy. If a busy robot wins, the task
    /// is left pending for it.
    pub fn considering_busy(mut self, on: bool) -> Self {
        self.consider_busy = on;
        self
    }
}

impl Default for AuctionPolicy {
    fn default() -> Self {
        Self::new(1.0, 0.5)
    }
}

impl TaskAllocationPolicy for AuctionPolicy {
    fn clone_box(&self) -> Option<Box<dyn TaskAllocationPolicy>> {
        Some(Box::new(self.clone()))
    }

    fn allocate(&self, ctx: &PolicyContext, task_id: TaskId) -> Option<RobotId> {
        let task = ctx.tasks.get(&task_id)?;
        let pickup_node = task.source.access_node;

        if self.consider_busy {
            let bids = ctx
                .robots
                .values()
                .filter_map(|r| {
                    let (eta, busy) = estimated_time_to_pickup(ctx, r, pickup_node)?;
                    let penalty = if busy {
                        self.queue_weight * BUSY_PENALTY_S
                    } else {
                        0.0
                    };
                    Some((r.id, self.travel_weight * eta + penalty, busy))
                })
                .collect();
            return best_including_busy(bids);
        }

        // Each robot "bids" - lower bid wins
        let mut candidates: Vec<(RobotId, f64)> = ctx
            .robots
            .values()
            .filter(|r| r.is_available())
            .map(|r| {
                let travel_dist = ctx.map.euclidean_distance(r.current_node, pickup_node);
                let queue_size = r.task_queue.len() as f64;

                // Calculate bid: weighted sum of distance and queue
                let bid =
                    (travel_dist * self.travel_weight) + (queue_size * self.queue_weight * 100.0);
                (r.id, bid)
            })
            .collect();

        // Sort by bid (lowest first), tie-broken by robot id for determinism.
        candidates.sort_by(|a, b| {
            a.1.partial_cmp(&b.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0 .0.cmp(&b.0 .0))
        });

        candidates.first().map(|(id, _)| *id)
    }

    fn name(&self) -> &'static str {
        "auction"
    }
}

/// Workload-balanced allocation policy
/// Aims to equalize total estimated work across robots
#[derive(Clone)]
pub struct WorkloadBalancedPolicy {
    /// Consider travel time in workload estimation
    include_travel: bool,
    /// Balance over busy robots too (see `TaskAllocationConfig::consider_busy`).
    consider_busy: bool,
}

impl WorkloadBalancedPolicy {
    pub fn new(include_travel: bool) -> Self {
        Self {
            include_travel,
            consider_busy: false,
        }
    }

    /// Balance accumulated work across the whole fleet: a robot's cost is its
    /// estimated seconds until it can reach the pickup (including the work it
    /// is committed to) plus 0.25 x its accumulated working time (moving and
    /// servicing) above the fleet mean. If a busy robot has the lowest cost,
    /// the task is left pending for it.
    pub fn considering_busy(mut self, on: bool) -> Self {
        self.consider_busy = on;
        self
    }
}

impl Default for WorkloadBalancedPolicy {
    fn default() -> Self {
        Self::new(true)
    }
}

impl TaskAllocationPolicy for WorkloadBalancedPolicy {
    fn clone_box(&self) -> Option<Box<dyn TaskAllocationPolicy>> {
        Some(Box::new(self.clone()))
    }

    fn allocate(&self, ctx: &PolicyContext, task_id: TaskId) -> Option<RobotId> {
        let task = ctx.tasks.get(&task_id)?;
        let pickup_node = task.source.access_node;

        if self.consider_busy {
            let work =
                |r: &Robot| r.total_move_time.as_seconds() + r.total_service_time.as_seconds();
            let mut robots: Vec<&Robot> = ctx.robots.values().collect();
            robots.sort_by_key(|r| r.id.0);
            let mean = robots.iter().map(|r| work(r)).sum::<f64>() / robots.len().max(1) as f64;
            let costs = robots
                .iter()
                .filter_map(|r| {
                    let (eta, busy) = estimated_time_to_pickup(ctx, r, pickup_node)?;
                    Some((r.id, eta + BALANCE_WEIGHT * (work(r) - mean), busy))
                })
                .collect();
            return best_including_busy(costs);
        }

        // Calculate current workload per robot
        let mut candidates: Vec<(RobotId, f64, f64)> = ctx
            .robots
            .values()
            .filter(|r| r.is_available())
            .map(|r| {
                // Estimate current workload from queue size
                let current_workload = r.task_queue.len() as f64;

                // Estimate new workload if assigned
                let travel_penalty = if self.include_travel {
                    ctx.map.euclidean_distance(r.current_node, pickup_node) / r.max_speed_mps
                } else {
                    0.0
                };

                let new_workload = current_workload + 1.0 + (travel_penalty / 60.0); // Normalize travel time

                (r.id, new_workload, current_workload)
            })
            .collect();

        if candidates.is_empty() {
            return None;
        }

        // Find max workload across fleet if this task were assigned to each robot
        // Select robot that minimizes the max workload
        let max_current: f64 = candidates
            .iter()
            .map(|(_, _, cur)| *cur)
            .fold(0.0, f64::max);

        candidates.sort_by(|a, b| {
            // Primary: minimize new workload
            // Secondary: prefer robot that increases fleet imbalance the least
            let a_impact = a.1 - max_current;
            let b_impact = b.1 - max_current;
            a_impact
                .partial_cmp(&b_impact)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0 .0.cmp(&b.0 .0))
        });

        candidates.first().map(|(id, _, _)| *id)
    }

    fn name(&self) -> &'static str {
        "workload_balanced"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use waremax_core::{NodeId, OrderId, SimTime, StationId};
    use waremax_entities::{BinLocation, Order, Robot, Station, Task};
    use waremax_map::WarehouseMap;
    use waremax_storage::BinAddress;

    fn test_context<'a>(
        map: &'a WarehouseMap,
        robots: &'a HashMap<RobotId, Robot>,
        tasks: &'a HashMap<TaskId, Task>,
        stations: &'a HashMap<StationId, Station>,
        orders: &'a HashMap<OrderId, Order>,
    ) -> PolicyContext<'a> {
        PolicyContext {
            current_time: SimTime::ZERO,
            map,
            robots,
            tasks,
            stations,
            orders,
            attribution: None,
        }
    }

    fn make_robot(id: u32, node: u32) -> Robot {
        Robot::new(RobotId(id), NodeId(node), 1.5, 25.0)
    }

    fn make_task(id: u32, node: u32) -> Task {
        Task::new_pick(
            TaskId(id),
            OrderId(0),
            waremax_core::SkuId(0),
            1,
            BinLocation::new(BinAddress::new(waremax_core::RackId(0), 0, 0), NodeId(node)),
            StationId(0),
            SimTime::ZERO,
        )
    }

    #[test]
    fn test_round_robin_cycles() {
        let map = WarehouseMap::new();
        let mut robots = HashMap::new();
        robots.insert(RobotId(0), make_robot(0, 0));
        robots.insert(RobotId(1), make_robot(1, 1));
        robots.insert(RobotId(2), make_robot(2, 2));

        let mut tasks = HashMap::new();
        tasks.insert(TaskId(0), make_task(0, 5));

        let stations = HashMap::new();
        let orders = HashMap::new();

        let policy = RoundRobinPolicy::new();
        let ctx = test_context(&map, &robots, &tasks, &stations, &orders);

        // Should cycle through robots 0, 1, 2, 0, 1, 2...
        let r1 = policy.allocate(&ctx, TaskId(0));
        let r2 = policy.allocate(&ctx, TaskId(0));
        let r3 = policy.allocate(&ctx, TaskId(0));
        let r4 = policy.allocate(&ctx, TaskId(0));

        assert_eq!(r1, Some(RobotId(0)));
        assert_eq!(r2, Some(RobotId(1)));
        assert_eq!(r3, Some(RobotId(2)));
        assert_eq!(r4, Some(RobotId(0))); // Wraps around
    }

    #[test]
    fn test_round_robin_no_available() {
        let map = WarehouseMap::new();
        let mut robots = HashMap::new();
        let mut robot = make_robot(0, 0);
        robot.start_task(TaskId(99)); // Make busy
        robots.insert(RobotId(0), robot);

        let tasks = HashMap::new();
        let stations = HashMap::new();
        let orders = HashMap::new();

        let policy = RoundRobinPolicy::new();
        let ctx = test_context(&map, &robots, &tasks, &stations, &orders);

        assert_eq!(policy.allocate(&ctx, TaskId(0)), None);
    }

    #[test]
    fn test_least_busy_selects_smallest_queue() {
        let map = WarehouseMap::new();
        let mut robots = HashMap::new();

        let mut robot0 = make_robot(0, 0);
        robot0.assign_task(TaskId(10));
        robot0.assign_task(TaskId(11));
        robots.insert(RobotId(0), robot0);

        let mut robot1 = make_robot(1, 1);
        robot1.assign_task(TaskId(12));
        robots.insert(RobotId(1), robot1);

        let robot2 = make_robot(2, 2); // Empty queue
        robots.insert(RobotId(2), robot2);

        let tasks = HashMap::new();
        let stations = HashMap::new();
        let orders = HashMap::new();

        let policy = LeastBusyPolicy::new();
        let ctx = test_context(&map, &robots, &tasks, &stations, &orders);

        // Should select robot 2 with empty queue
        assert_eq!(policy.allocate(&ctx, TaskId(0)), Some(RobotId(2)));
    }

    #[test]
    fn test_policy_names() {
        assert_eq!(NearestRobotPolicy::new().name(), "nearest_robot");
        assert_eq!(RoundRobinPolicy::new().name(), "round_robin");
        assert_eq!(LeastBusyPolicy::new().name(), "least_busy");
    }
}
