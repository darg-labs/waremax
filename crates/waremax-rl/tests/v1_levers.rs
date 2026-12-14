//! Scenario levers added for the v1 scenarios: mixed robot speeds, urgent
//! orders and busy-aware `auction` / `workload_balanced`.

use waremax_config::{DueTimeConfig, ScenarioConfig, UrgentOrdersConfig};
use waremax_rl::{ActionMsg, Heuristic, RewardConfig, RlEnv};
use waremax_testing::runner::{build_world_from_config, run_simulation_from_config};
use waremax_testing::ScenarioPreset;

fn base() -> ScenarioConfig {
    let mut cfg = ScenarioPreset::Standard.config();
    cfg.simulation.duration_minutes = 10.0;
    cfg.simulation.warmup_minutes = 0.0;
    cfg.orders.arrival_process.rate_per_min = 2.5;
    cfg.orders.due_times = Some(DueTimeConfig {
        due_type: "fixed".to_string(),
        minutes: 4.0,
    });
    cfg
}

fn levers() -> ScenarioConfig {
    let mut cfg = base();
    cfg.robots.speed_profile = Some(vec![0.5, 2.0]);
    cfg.orders.urgent = Some(UrgentOrdersConfig {
        fraction: 0.3,
        due_minutes: 1.0,
    });
    cfg.policies.priority.priority_type = "due_time".to_string();
    cfg.policies.task_allocation.consider_busy = true;
    cfg
}

fn pure(cfg: &ScenarioConfig, h: Heuristic, seed: u64) -> (u64, u32, u32) {
    let mut c = cfg.clone();
    c.seed = seed;
    c.policies.task_allocation.alloc_type = h.name().to_string();
    let r = run_simulation_from_config(&c);
    (r.events_processed, r.orders_completed, r.orders_late)
}

#[test]
fn speed_profile_is_applied_cyclically() {
    let world = build_world_from_config(&levers());
    let mut speeds: Vec<(u32, f64)> = world
        .robots
        .values()
        .map(|r| (r.id.0, r.max_speed_mps))
        .collect();
    speeds.sort_by_key(|s| s.0);
    for (id, v) in speeds {
        assert_eq!(v, if id % 2 == 0 { 0.5 } else { 2.0 });
    }
}

#[test]
fn urgent_orders_get_the_short_due_time() {
    let mut cfg = levers();
    cfg.seed = 4;
    let world = build_world_from_config(&cfg);
    let mut runner = waremax_sim::SimulationRunner::new(world, 10.0, 0.0);
    runner.run();
    let mut urgent = 0;
    let mut normal = 0;
    for o in runner.world().orders.values() {
        let slack = o.due_time.unwrap().as_seconds() - o.arrival_time.as_seconds();
        if (slack - 60.0).abs() < 1e-6 {
            urgent += 1;
        } else {
            assert!(
                (slack - 240.0).abs() < 1e-6,
                "unexpected due offset {slack}"
            );
            normal += 1;
        }
    }
    assert!(
        urgent > 0 && normal > urgent,
        "urgent {urgent} normal {normal}"
    );
}

#[test]
fn levers_are_deterministic_and_delegation_matches_pure_runs() {
    for h in Heuristic::ALL {
        for seed in [1u64, 2] {
            let a = pure(&levers(), h, seed);
            assert_eq!(a, pure(&levers(), h, seed), "{h:?} seed {seed}");

            let mut env = RlEnv::new(
                {
                    let mut c = levers();
                    c.seed = seed;
                    c
                },
                RewardConfig::default(),
            );
            env.reset(seed);
            while !env.step(ActionMsg::Heuristic(h)).done {}
            let r = env.last_report().unwrap();
            assert_eq!(
                (r.events_processed, r.orders_completed, r.orders_late),
                a,
                "{h:?} seed {seed}: delegated run diverged from the pure run"
            );
        }
    }
}

#[test]
fn busy_aware_heuristics_no_longer_reduce_to_nearest_robot() {
    // Without consider_busy (and with a uniform fleet, where travel time is
    // proportional to distance), auction and workload_balanced reproduce
    // nearest_robot exactly; with it, they make different decisions.
    let mut plain = levers();
    plain.policies.task_allocation.consider_busy = false;
    plain.robots.speed_profile = None;
    let differs = |cfg: &ScenarioConfig, h| {
        (0..4u64).any(|s| pure(cfg, h, s) != pure(cfg, Heuristic::NearestRobot, s))
    };
    for h in [Heuristic::Auction, Heuristic::WorkloadBalanced] {
        assert!(!differs(&plain, h), "{h:?} without consider_busy");
        assert!(differs(&levers(), h), "{h:?} with consider_busy");
    }
}

#[test]
fn default_config_leaves_the_levers_off() {
    let cfg = base();
    assert!(cfg.robots.speed_profile.is_none());
    assert!(cfg.orders.urgent.is_none());
    assert!(!cfg.policies.task_allocation.consider_busy);
}
