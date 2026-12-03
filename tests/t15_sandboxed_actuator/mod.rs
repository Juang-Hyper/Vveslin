#![forbid(unsafe_code)]
//! T15 — Sandboxed Tool & Sensor Actuator (`T15.1`–`T15.5`).

use std::time::Duration;

use vveslin_actuator::{ActionBus, ActuatorError};
use vveslin_bridge::BridgeError;

#[test]
fn t15_1_capability_allowlist_and_quota_block() {
    let mut bus = ActionBus::new(Duration::from_millis(50), 512);
    bus.allow_tool("read_sensor", 1);

    // Unlisted tool blocked.
    let denied = bus
        .execute_tool("rm_rf", || ("nope".to_string(), vec![], 0.0))
        .unwrap_err();
    assert!(matches!(denied, ActuatorError::CapabilityDenied(_)));

    // First allowed call succeeds; second hits quota.
    assert!(
        bus.execute_tool("read_sensor", || ("ok".to_string(), vec![1.0], 0.5))
            .is_ok()
    );
    let over = bus
        .execute_tool("read_sensor", || ("ok".to_string(), vec![1.0], 0.5))
        .unwrap_err();
    assert!(matches!(over, ActuatorError::QuotaExceeded(_)));
}

#[test]
fn t15_2_external_tool_timeout_isolation() {
    let mut bus = ActionBus::new(Duration::from_millis(5), 512);
    bus.allow_tool("slow_api", 4);

    let res = bus.execute_tool("slow_api", || {
        std::thread::sleep(Duration::from_millis(20));
        ("late".to_string(), vec![0.0], 0.0)
    });
    assert!(matches!(
        res,
        Err(ActuatorError::Bridge(BridgeError::TimeoutExceeded { .. }))
    ));
}

#[test]
fn t15_3_malformed_observation_sanitization() {
    let mut bus = ActionBus::new(Duration::from_millis(50), 64);
    bus.allow_tool("sensor", 5);

    // Control byte injection blocked.
    let ctrl = bus
        .execute_tool("sensor", || ("bad\x07payload".to_string(), vec![1.0], 0.0))
        .unwrap_err();
    assert!(matches!(ctrl, ActuatorError::MalformedObservation(_)));

    // NaN signal blocked.
    let nan = bus
        .execute_tool("sensor", || ("ok".to_string(), vec![f32::NAN], 0.0))
        .unwrap_err();
    assert!(matches!(nan, ActuatorError::MalformedObservation(_)));
}

#[test]
fn t15_4_closed_loop_learning_update() {
    let mut bus = ActionBus::new(Duration::from_millis(50), 512);
    bus.allow_tool("probe", 3);
    let before = bus.policy_bias();

    bus.execute_tool("probe", || ("reading".to_string(), vec![0.4], 0.8))
        .unwrap();
    assert!(
        bus.policy_bias() > before,
        "positive reward must update closed-loop policy bias"
    );
}

#[test]
fn t15_5_100_percent_action_audit_receipt() {
    let mut bus = ActionBus::new(Duration::from_millis(50), 512);
    bus.allow_tool("ok_tool", 1);

    let _ = bus.execute_tool("forbidden", || ("x".to_string(), vec![], 0.0));
    let _ = bus.execute_tool("ok_tool", || ("y".to_string(), vec![1.0], 0.2));
    let _ = bus.execute_tool("ok_tool", || ("z".to_string(), vec![1.0], 0.2));

    let receipts = bus.receipts();
    assert_eq!(
        receipts.len(),
        3,
        "every attempt must emit an audit receipt"
    );
    assert!(!receipts[0].succeeded);
    assert!(receipts[1].succeeded);
    assert!(!receipts[2].succeeded);
}
