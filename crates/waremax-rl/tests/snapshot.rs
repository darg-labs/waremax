//! Snapshot / restore and rollout tests.
//!
//! A snapshot taken at any decision, restored and continued with the same
//! actions, must reproduce the original continuation exactly. A rollout
//! evaluation of the base heuristic's own action, with the oracle future and
//! no horizon cut, must equal the service level the env reports when the
//! episode is actually continued with that heuristic.

use waremax_config::{DueTimeConfig, ScenarioConfig};
use waremax_rl::{
    ActionMsg, Heuristic, RewardConfig, RewardMode, RlEnv, RolloutConfig, SnapshotError, StepResult,
};
use waremax_testing::ScenarioPreset;

fn scenario(minutes: f64) -> ScenarioConfig {
    let mut cfg = ScenarioPreset::Standard.config();
    cfg.simulation.duration_minutes = minutes;
    cfg.simulation.warmup_minutes = 0.0;
    cfg.orders.due_times = Some(DueTimeConfig {
        due_type: "fixed".to_string(),
        minutes: 2.0,
    });
    cfg
}

fn routed() -> RewardConfig {
    RewardConfig {
        mode: RewardMode::Routed,
        ..RewardConfig::default()
    }
}

/// A fixed, state-dependent action sequence: mixes explicit choices, a no-op
/// and heuristic delegation (whose internal state must also be restored).
fn action_at(k: usize, n_candidates: usize) -> ActionMsg {
    match k % 5 {
        0 => ActionMsg::Heuristic(Heuristic::RoundRobin),
        1 => ActionMsg::Choose(n_candidates.saturating_sub(1)),
        2 => ActionMsg::Heuristic(Heuristic::NearestRobot),
        3 if k % 7 == 3 => ActionMsg::NoOp,
        _ => ActionMsg::Choose(0),
    }
}

/// Everything observable about one step: observation bits, mask, reward bits,
/// done flag and the `Debug` rendering of `info`.
type StepTrace = (Vec<u32>, Vec<bool>, Vec<u32>, u32, bool, String);

#[derive(Debug, PartialEq)]
struct Trace {
    steps: Vec<StepTrace>,
    report: (u64, u32, u32, u64),
}

/// Continue from the env's current decision (number `k0`, with
/// `n` candidates) to the end, recording everything observable.
fn continue_to_end(env: &mut RlEnv, k0: usize, mut n: usize) -> Trace {
    let mut steps = Vec::new();
    let mut k = k0;
    loop {
        let res: StepResult = env.step(action_at(k, n));
        n = res.obs.candidate_robot_ids.len();
        steps.push((
            res.obs.robot_feats.iter().map(|x| x.to_bits()).collect(),
            res.obs.action_mask.clone(),
            res.obs.task_feats.iter().map(|x| x.to_bits()).collect(),
            res.reward.to_bits(),
            res.done,
            format!("{:?}", res.info),
        ));
        k += 1;
        if res.done {
            break;
        }
        assert!(k < 1_000_000, "episode did not terminate");
    }
    let r = env.last_report().expect("report");
    Trace {
        steps,
        report: (
            r.events_processed,
            r.orders_completed,
            r.orders_late,
            r.p95_cycle_time_s.to_bits(),
        ),
    }
}

/// Advance a fresh episode to decision `k` and return the candidate count.
fn advance(env: &mut RlEnv, seed: u64, k: usize) -> usize {
    let mut n = env.reset(seed).candidate_robot_ids.len();
    for i in 0..k {
        let res = env.step(action_at(i, n));
        assert!(!res.done, "episode ended before decision {k}");
        n = res.obs.candidate_robot_ids.len();
    }
    n
}

#[test]
fn restore_reproduces_the_continuation_exactly() {
    // Several snapshot points, including the first decision and decisions in
    // the middle of multi-decision dispatch rounds.
    for (seed, k) in [(11u64, 0usize), (11, 7), (12, 23), (13, 31)] {
        let mut env = RlEnv::new(scenario(10.0), routed()).with_snapshots(true);
        let n = advance(&mut env, seed, k);
        let snap = env.snapshot().expect("snapshot");
        let original = continue_to_end(&mut env, k, n);

        // Restore into the same env, twice, and into a fresh one.
        for _ in 0..2 {
            let (obs, _) = env.restore(&snap).expect("restore");
            assert_eq!(obs.candidate_robot_ids.len(), n);
            assert_eq!(
                continue_to_end(&mut env, k, n),
                original,
                "seed {seed} k {k}"
            );
        }
        let mut other = RlEnv::new(scenario(10.0), routed()).with_snapshots(true);
        other.restore(&snap).expect("restore");
        assert_eq!(continue_to_end(&mut other, k, n), original);
    }
}

#[test]
fn snapshots_do_not_change_trajectories() {
    let mut plain = RlEnv::new(scenario(10.0), routed());
    let mut snap = RlEnv::new(scenario(10.0), routed()).with_snapshots(true);
    let n1 = advance(&mut plain, 5, 0);
    let n2 = advance(&mut snap, 5, 0);
    assert_eq!(n1, n2);
    assert_eq!(
        continue_to_end(&mut plain, 0, n1),
        continue_to_end(&mut snap, 0, n2)
    );
}

#[test]
fn fork_leaves_the_original_untouched() {
    let mut env = RlEnv::new(scenario(10.0), routed()).with_snapshots(true);
    let n = advance(&mut env, 21, 15);
    let (mut fork, obs, _) = env.fork().expect("fork");
    assert_eq!(obs.candidate_robot_ids.len(), n);
    let from_fork = continue_to_end(&mut fork, 15, n);
    let from_env = continue_to_end(&mut env, 15, n);
    assert_eq!(from_fork, from_env);
}

#[test]
fn snapshot_errors() {
    let mut env = RlEnv::new(scenario(3.0), routed());
    env.reset(1);
    assert_eq!(env.snapshot().err(), Some(SnapshotError::Disabled));

    let mut env = RlEnv::new(scenario(3.0), routed()).with_snapshots(true);
    assert_eq!(env.snapshot().err(), Some(SnapshotError::NoDecision));
    env.reset(1);
    let snap = env.snapshot().expect("snapshot");
    while !env.step(ActionMsg::Choose(0)).done {}
    assert_eq!(env.snapshot().err(), Some(SnapshotError::NoDecision));

    let mut dense = RlEnv::new(scenario(3.0), RewardConfig::default()).with_snapshots(true);
    assert_eq!(
        dense.restore(&snap).err(),
        Some(SnapshotError::RewardModeMismatch)
    );
}

#[test]
fn oracle_rollout_value_matches_the_actual_continuation() {
    for (seed, k) in [(31u64, 3usize), (32, 12)] {
        for base in [Heuristic::NearestRobot, Heuristic::RoundRobin] {
            let mut env = RlEnv::new(scenario(6.0), routed()).with_snapshots(true);
            let n = advance(&mut env, seed, k);
            let cfg = RolloutConfig {
                base,
                horizon_s: None,
                samples: 0,
                sample_seed: 0,
                candidates: None,
            };
            let scores = env.rollout(&cfg).expect("rollout");
            assert_eq!(scores.scores.len(), n);
            for (i, &value) in scores.scores.iter().enumerate() {
                let (mut fork, _, _) = env.fork().expect("fork");
                let mut res = fork.step(ActionMsg::Choose(i));
                while !res.done {
                    res = fork.step(ActionMsg::Heuristic(base));
                }
                let actual = res.info.final_metrics.expect("final metrics").service_level;
                assert_eq!(
                    value.to_bits(),
                    actual.to_bits(),
                    "seed {seed} k {k} base {base:?} action {i}"
                );
            }
            // Delegating to the base heuristic is valued exactly too.
            let (mut fork, _, _) = env.fork().expect("fork");
            let mut res = fork.step(ActionMsg::Heuristic(base));
            while !res.done {
                res = fork.step(ActionMsg::Heuristic(base));
            }
            let actual = res.info.final_metrics.expect("final metrics").service_level;
            assert_eq!(scores.base_score.to_bits(), actual.to_bits());
            assert!(scores.base_action.is_none_or(|b| b < n));
            match scores.best_action() {
                ActionMsg::Choose(i) => assert!(i < n && scores.scores[i] > scores.base_score),
                ActionMsg::Heuristic(h) => assert_eq!(h, base),
                other => panic!("unexpected rollout action {other:?}"),
            }
        }
    }
}

#[test]
fn rollout_is_deterministic_and_sampled_futures_are_seeded() {
    let mut env = RlEnv::new(scenario(10.0), routed()).with_snapshots(true);
    advance(&mut env, 41, 10);
    let cfg = RolloutConfig {
        base: Heuristic::NearestRobot,
        horizon_s: Some(120.0),
        samples: 2,
        sample_seed: 99,
        candidates: None,
    };
    let a = env.rollout(&cfg).expect("rollout");
    let b = env.rollout(&cfg).expect("rollout");
    assert_eq!(a.scores, b.scores);
    assert_eq!(a.base_action, b.base_action);
    for s in &a.scores {
        assert!((0.0..=1.0).contains(s));
    }
}

/// Regression test: with a mixed action sequence, two envs must agree on every
/// step *and* on the last bit of every end-of-episode metric (fleet
/// utilisation used to be summed in HashMap order).
#[test]
fn mixed_actions_are_deterministic_including_the_report() {
    for seed in 0..20u64 {
        let mut a = RlEnv::new(scenario(10.0), routed());
        let mut b = RlEnv::new(scenario(10.0), routed());
        let n1 = advance(&mut a, seed, 0);
        let n2 = advance(&mut b, seed, 0);
        assert_eq!(
            continue_to_end(&mut a, 0, n1),
            continue_to_end(&mut b, 0, n2),
            "seed {seed}"
        );
    }
}
