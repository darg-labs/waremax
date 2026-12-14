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

#[test]
fn v1_observation_appends_speed_eta_and_slack() {
    use waremax_rl::{ObsVersion, ROBOT_FEATS, ROBOT_FEATS_V1, TASK_FEATS, TASK_FEATS_V1};
    let mut cfg = levers();
    cfg.seed = 3;
    let mut v0 = RlEnv::new(cfg.clone(), RewardConfig::default());
    let mut v1 = RlEnv::new(cfg, RewardConfig::default()).with_obs_version(ObsVersion::V1);
    let (mut a, mut b) = (v0.reset(3), v1.reset(3));
    for _ in 0..30 {
        assert_eq!(a.robot_feats.len(), 64 * ROBOT_FEATS);
        assert_eq!(b.robot_feats.len(), 64 * ROBOT_FEATS_V1);
        assert_eq!(b.task_feats.len(), TASK_FEATS_V1);
        // The v0 features are unchanged, row by row.
        assert_eq!(&b.task_feats[..TASK_FEATS], &a.task_feats[..]);
        for (row, cand) in b.context.candidates.iter().enumerate() {
            let (r0, r1) = (row * ROBOT_FEATS, row * ROBOT_FEATS_V1);
            assert_eq!(
                &b.robot_feats[r1..r1 + ROBOT_FEATS],
                &a.robot_feats[r0..r0 + ROBOT_FEATS]
            );
            let speed = b.robot_feats[r1 + ROBOT_FEATS] as f64 * 3.0;
            assert!((speed - 0.5).abs() < 1e-6 || (speed - 2.0).abs() < 1e-6);
            let eta = (cand.est_travel_s / 120.0).clamp(0.0, 1.0) as f32;
            assert_eq!(b.robot_feats[r1 + ROBOT_FEATS + 1], eta);
        }
        let slack = b.context.due_s.unwrap() - b.context.sim_time_s;
        assert_eq!(
            b.task_feats[TASK_FEATS],
            (slack / 300.0).clamp(-1.0, 1.0) as f32
        );
        let (ra, rb) = (v0.step(ActionMsg::Choose(0)), v1.step(ActionMsg::Choose(0)));
        assert_eq!(
            ra.reward, rb.reward,
            "the layout must not change the dynamics"
        );
        if ra.done {
            break;
        }
        (a, b) = (ra.obs, rb.obs);
    }
}
