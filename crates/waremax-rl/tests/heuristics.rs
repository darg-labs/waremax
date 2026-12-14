//! Heuristic delegation and decision-context tests.
//!
//! `ActionMsg::Heuristic` lets an agent hand a decision to a built-in
//! dispatcher. Delegating *every* decision must reproduce the pure heuristic
//! run (same seed, no RL seam) exactly; this is what makes "the agent decides
//! some steps, a heuristic decides the rest" a well-defined, replayable episode.

use waremax_config::{DueTimeConfig, ScenarioConfig};
use waremax_rl::{ActionMsg, Heuristic, RewardConfig, RlEnv, MAX_OPEN_ORDERS};
use waremax_testing::runner::run_simulation_from_config;
use waremax_testing::ScenarioPreset;

fn scenario() -> ScenarioConfig {
    let mut cfg = ScenarioPreset::Standard.config();
    cfg.simulation.duration_minutes = 10.0;
    cfg.simulation.warmup_minutes = 0.0;
    cfg.orders.due_times = Some(DueTimeConfig {
        due_type: "fixed".to_string(),
        minutes: 2.0,
    });
    cfg
}

#[test]
fn delegating_every_decision_reproduces_the_pure_heuristic_run() {
    for h in Heuristic::ALL {
        for seed in [3u64, 1001] {
            let cfg = scenario();
            let mut env = RlEnv::new(cfg.clone(), RewardConfig::default());
            env.reset(seed);
            let mut steps = 0u32;
            while !env.step(ActionMsg::Heuristic(h)).done {
                steps += 1;
                assert!(steps < 1_000_000, "episode did not terminate");
            }
            let via_seam = env.last_report().expect("report");

            let mut pure_cfg = cfg.clone();
            pure_cfg.seed = seed;
            pure_cfg.policies.task_allocation.alloc_type = h.name().to_string();
            let pure = run_simulation_from_config(&pure_cfg);

            assert_eq!(
                (
                    via_seam.events_processed,
                    via_seam.orders_completed,
                    via_seam.orders_late,
                    via_seam.p95_cycle_time_s.to_bits(),
                ),
                (
                    pure.events_processed,
                    pure.orders_completed,
                    pure.orders_late,
                    pure.p95_cycle_time_s.to_bits(),
                ),
                "{} seed {seed}: delegated run diverged from the pure heuristic run",
                h.name()
            );
        }
    }
}

#[test]
fn heuristic_names_round_trip() {
    for h in Heuristic::ALL {
        assert_eq!(Heuristic::from_name(h.name()), Some(h));
    }
    assert_eq!(Heuristic::from_name("not_a_policy"), None);
}

#[test]
fn decision_context_matches_the_numeric_observation() {
    let mut env = RlEnv::new(scenario(), RewardConfig::default());
    let (mut obs, mut info) = env.reset_with_info(11);
    let mut decisions = 0;
    while !env.is_done() {
        let c = &obs.context;
        // Candidate rows line up with the mask and the decoded robot ids.
        let n_valid = obs.action_mask.iter().filter(|m| **m).count();
        assert!(n_valid > 0);
        assert_eq!(c.candidates.len(), n_valid);
        assert_eq!(c.candidates.len(), obs.candidate_robot_ids.len());
        for (k, id) in c.candidates.iter().zip(&obs.candidate_robot_ids) {
            assert_eq!(k.robot_id, id.0);
            assert!(k.distance_m >= 0.0 && k.est_travel_s >= 0.0);
        }
        // Sim time agrees between the info and the context, and never goes back.
        assert_eq!(c.sim_time_s, info.sim_time_s);
        // Open orders: bounded, earliest due first.
        assert!(c.open_orders.len() <= MAX_OPEN_ORDERS);
        assert!(c.open_orders_total >= c.open_orders.len());
        for w in c.open_orders.windows(2) {
            let (a, b) = (
                w[0].due_s.unwrap_or(f64::INFINITY),
                w[1].due_s.unwrap_or(f64::INFINITY),
            );
            assert!(a < b || (a == b && w[0].order_id < w[1].order_id));
        }
        let t = c.sim_time_s;
        let res = env.step(ActionMsg::Choose(0));
        assert!(res.info.sim_time_s >= t);
        assert_eq!(res.info.prev_choice, Some(c.candidates[0].robot_id));
        obs = res.obs;
        info = res.info;
        decisions += 1;
    }
    assert!(decisions > 0);
}

#[test]
fn noop_leaves_the_task_pending_and_the_episode_terminates() {
    let mut env = RlEnv::new(scenario(), RewardConfig::default());
    env.reset(5);
    let mut steps = 0u32;
    loop {
        let res = env.step(ActionMsg::NoOp);
        if res.done {
            assert!(res.info.final_metrics.is_some());
            assert_eq!(res.info.prev_choice, None);
            break;
        }
        assert_eq!(res.info.prev_choice, None);
        steps += 1;
        assert!(steps < 1_000_000, "episode did not terminate");
    }
    // With nothing ever dispatched, no order can complete.
    assert_eq!(env.last_report().unwrap().orders_completed, 0);
}
