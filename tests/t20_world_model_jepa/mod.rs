#![forbid(unsafe_code)]
//! T20 — 4D Latent World Model (JEPA) & Imagine-Before-Act (`T20.1`–`T20.6`).

use std::time::Duration;

use vveslin_actuator::ActionBus;
use vveslin_world::{MultiModalFrame, WorldError, WorldModel};

#[test]
fn t20_1_100_step_rollout_numerical_stability() {
    let wm = WorldModel::new(4, 0.95).unwrap();
    let init = [0.4, -0.2, 0.3, -0.1];
    let action = [0.05, -0.05, 0.02, 0.01];
    let rollout = wm.imagine_rollout(&init, &action, 100).unwrap();
    assert_eq!(rollout.len(), 100);
    for step in &rollout {
        assert!(step.latent.iter().all(|v| v.is_finite()));
        let norm: f32 = step.latent.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(
            norm > 0.1 && norm < 10.0,
            "latent collapsed or exploded: {norm}"
        );
    }
}

#[test]
fn t20_2_pre_action_hazard_prevention() {
    let wm = WorldModel::new(4, 0.25).unwrap();
    let mut bus = ActionBus::new(Duration::from_millis(50), 512);
    bus.allow_tool("motor", 5);

    let dangerous_init = [0.9, 0.8, 0.7, 0.6];
    let dangerous_action = [1.0, 1.0, 1.0, 1.0];
    let res = wm.imagine_and_act(
        &mut bus,
        "motor",
        &dangerous_init,
        &dangerous_action,
        5,
        || ("executed".to_string(), vec![1.0], 1.0),
    );
    assert!(matches!(res, Err(WorldError::HazardBlocked { .. })));
    assert_eq!(
        bus.receipts().len(),
        0,
        "blocked hazard must prevent actuator invocation completely"
    );
}

#[test]
fn t20_3_reality_correction_surprise_trigger() {
    let mut wm = WorldModel::new(4, 0.9).unwrap();
    let predicted = [0.1, 0.1, 0.1, 0.1];
    let actual = [0.8, -0.6, 0.7, -0.5];
    let surprise = wm.reality_correct(&predicted, &actual, 0.1).unwrap();
    assert!(
        surprise > 0.5,
        "divergent reality must emit high surprise: {surprise}"
    );
}

#[test]
fn t20_4_missing_modality_graceful_degradation() {
    let wm = WorldModel::new(4, 0.9).unwrap();
    let partial = MultiModalFrame {
        vision: None, // sensor dropped mid-run
        audio: Some(vec![0.3, -0.4, 0.2, 0.1]),
        telemetry: Some(vec![0.1, 0.2, 0.3, 0.4]),
    };
    let latent = wm.encode_multimodal(&partial).unwrap();
    assert!(latent.iter().all(|v| v.is_finite()));
    let rollout = wm.imagine_rollout(&latent, &[0.0; 4], 5).unwrap();
    assert_eq!(rollout.len(), 5);
}

#[test]
fn t20_5_latent_representation_collapse_guard() {
    let wm = WorldModel::new(4, 0.9).unwrap();
    let f1 = MultiModalFrame {
        vision: Some(vec![1.0, 0.0, 0.0, 0.0]),
        audio: None,
        telemetry: None,
    };
    let f2 = MultiModalFrame {
        vision: Some(vec![-1.0, 0.5, -0.5, 0.8]),
        audio: None,
        telemetry: None,
    };
    let l1 = wm.encode_multimodal(&f1).unwrap();
    let l2 = wm.encode_multimodal(&f2).unwrap();
    assert!(
        wm.latent_variance(&[l1, l2]) > 0.01,
        "distinct inputs must not collapse to a single latent point"
    );
}

#[test]
fn t20_6_urgency_rollout_horizon_cutoff() {
    let wm = WorldModel::new(4, 0.9).unwrap();
    let low = wm.horizon_for_urgency(20, 0.0);
    let high = wm.horizon_for_urgency(20, 0.95);
    assert!(
        high < low && high <= 5,
        "high urgency must cut rollout horizon: low={low}, high={high}"
    );
}
