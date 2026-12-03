#![forbid(unsafe_code)]
//! T13 — C3/HTN Hierarchical Planner & Causal `do(X)` (`T13.1`–`T13.5`).

use std::collections::BTreeMap;

use vveslin_c3::{GoalStack, GoalStatus};
use vveslin_causal::{CausalDag, CausalError};

#[test]
fn t13_1_5_layer_htn_decomposition() {
    let mut stack = GoalStack::new();
    let ids = stack
        .decompose_5_layers("PlanetarySync", 50)
        .expect("5-layer decomposition");
    assert_eq!(ids.len(), 5);
    for (expected_layer, &id) in ids.iter().enumerate() {
        let node = stack.get(id).expect("goal exists");
        assert_eq!(node.layer as usize, expected_layer);
        if expected_layer > 0 {
            assert_eq!(node.parent, Some(ids[expected_layer - 1]));
        } else {
            assert_eq!(node.parent, None);
        }
    }
}

#[test]
fn t13_2_mid_flight_partial_replanning() {
    let mut stack = GoalStack::new();
    let mission = stack.push_goal(0, 80, None, "RootMission").unwrap();
    let branch_a = stack.push_goal(1, 80, Some(mission), "BranchA").unwrap();
    let branch_b = stack.push_goal(1, 80, Some(mission), "BranchB").unwrap();
    let leaf_b = stack.push_goal(2, 80, Some(branch_b), "LeafB").unwrap();

    stack.complete_goal(branch_a).unwrap();
    stack.fail_goal(branch_b).unwrap();

    let replacement = stack.replan_subtree(branch_b, "BranchB_Retry").unwrap();

    // Sibling branch_a remains Completed; failed subtree marked Replanned.
    assert_eq!(stack.get(branch_a).unwrap().status, GoalStatus::Completed);
    assert_eq!(stack.get(branch_b).unwrap().status, GoalStatus::Replanned);
    assert_eq!(stack.get(leaf_b).unwrap().status, GoalStatus::Replanned);
    let rep = stack.get(replacement).unwrap();
    assert_eq!(rep.status, GoalStatus::Pending);
    assert_eq!(rep.parent, Some(mission));
}

#[test]
fn t13_3_causal_do_x_vs_confounder_separation() {
    let mut dag = CausalDag::new();
    dag.add_node("season", 0.0).unwrap();
    dag.add_node("ice_cream", 0.0).unwrap();
    dag.add_node("drowning", 0.0).unwrap();

    // Confounder "season" drives both ice_cream and drowning.
    dag.add_edge("season", "ice_cream", 2.0).unwrap();
    dag.add_edge("season", "drowning", 1.5).unwrap();
    // Observationally correlated, but zero causal link ice_cream -> drowning.

    let samples: Vec<_> = [1.0, 2.0, 3.0, 4.0]
        .into_iter()
        .map(|s| BTreeMap::from([("season".to_string(), s)]))
        .collect();

    // Observational correlation check: higher season -> higher both.
    let obs_low = dag.evaluate(&samples[0], &BTreeMap::new()).unwrap();
    let obs_high = dag.evaluate(&samples[3], &BTreeMap::new()).unwrap();
    assert!(obs_high["ice_cream"] > obs_low["ice_cream"]);
    assert!(obs_high["drowning"] > obs_low["drowning"]);

    // Causal intervention do(ice_cream = 10) vs do(ice_cream = 0) yields ACE == 0.
    let ace = dag
        .average_causal_effect("ice_cream", "drowning", 0.0, 10.0, &samples)
        .unwrap();
    assert!(
        ace.abs() < 1e-12,
        "spurious confounder leaked into ACE: {ace}"
    );
}

#[test]
fn t13_4_counterfactual_dag_acyclicity() {
    let mut dag = CausalDag::new();
    dag.add_node("x", 1.0).unwrap();
    dag.add_node("y", 2.0).unwrap();
    dag.add_node("z", 0.0).unwrap();
    dag.add_edge("x", "y", 2.0).unwrap();
    dag.add_edge("y", "z", 3.0).unwrap();

    // Back-edge creating cycle x -> y -> z -> x must be rejected.
    assert!(matches!(
        dag.add_edge("z", "x", 1.0),
        Err(CausalError::WouldCreateCycle { .. })
    ));

    // Counterfactual query: observed x=2, y=6, z=19 -> what if do(x=4)?
    let obs = BTreeMap::from([
        ("x".to_string(), 2.0),
        ("y".to_string(), 6.0),
        ("z".to_string(), 19.0),
    ]);
    let cf = dag
        .counterfactual(&obs, &BTreeMap::from([("x".to_string(), 4.0)]))
        .unwrap();
    // y shifts by +2*(4-2)=+4 -> 10; z shifts by +3*4=+12 -> 31.
    assert!((cf["y"] - 10.0).abs() < 1e-12);
    assert!((cf["z"] - 31.0).abs() < 1e-12);
}

#[test]
fn t13_5_priority_inversion_guard() {
    let mut stack = GoalStack::new();
    // High-priority mission (prio 100) depends on a child created with low priority (10).
    let high_mission = stack.push_goal(0, 100, None, "CriticalMission").unwrap();
    let child_blocker = stack
        .push_goal(4, 10, Some(high_mission), "CriticalPrimitive")
        .unwrap();

    // Medium-priority unrelated background task (prio 50).
    let _bg_task = stack.push_goal(4, 50, None, "BackgroundTask").unwrap();

    // Because CriticalPrimitive inherits priority 100 from CriticalMission, it must run before BackgroundTask (50).
    let next = stack.next_ready_goal().expect("ready goal");
    assert_eq!(
        next.id, child_blocker,
        "priority inversion guard must elevate child_blocker above background task"
    );
}
