#![forbid(unsafe_code)]
//! T08 — Experimental Sandbox Bridge Chaos (`T8.1`–`T8.6`).

use std::time::Duration;

use vveslin_bridge::{
    BridgeError, BridgeEvent, DeploymentTier, SandboxBridge, SandboxState, ShadowEvaluation,
};

#[test]
fn t8_1_panic_containment() {
    let mut bridge = SandboxBridge::new(2, 1024, Duration::from_millis(50));
    bridge.transition(BridgeEvent::Initialize).unwrap();

    let res: Result<i32, BridgeError> = bridge.execute_guarded(|| {
        panic!("simulated kernel panic");
    });
    assert!(matches!(res, Err(BridgeError::PanicContained(_))));
    assert_eq!(bridge.state(), SandboxState::Degraded);
}

#[test]
fn t8_2_infinite_loop_hard_timeout() {
    let mut bridge = SandboxBridge::new(1, 1024, Duration::from_millis(5));
    bridge.transition(BridgeEvent::Initialize).unwrap();

    let res = bridge.execute_guarded(|| {
        std::thread::sleep(Duration::from_millis(20));
        42
    });
    assert!(matches!(res, Err(BridgeError::TimeoutExceeded { .. })));
    assert_eq!(bridge.state(), SandboxState::Quarantined);
}

#[test]
fn t8_3_poisoned_payload_injection() {
    let mut bridge = SandboxBridge::new(3, 64, Duration::from_millis(50));
    bridge.transition(BridgeEvent::Initialize).unwrap();

    assert!(matches!(
        bridge.sanitize_f32_payload(&[1.0, f32::NAN, 2.0]),
        Err(BridgeError::PoisonedPayload(_))
    ));
    assert!(matches!(
        bridge.sanitize_f32_payload(&[f32::INFINITY]),
        Err(BridgeError::PoisonedPayload(_))
    ));
    let oversized = vec![1.0f32; 32]; // 128 bytes > 64 cap
    assert!(matches!(
        bridge.sanitize_f32_payload(&oversized),
        Err(BridgeError::PoisonedPayload(_))
    ));
}

#[test]
fn t8_4_100k_sealed_state_transition_fuzzing() {
    let events = [
        BridgeEvent::Initialize,
        BridgeEvent::SoftDegrade,
        BridgeEvent::TripBreaker,
        BridgeEvent::BeginProbe,
        BridgeEvent::ProbeSucceeded,
        BridgeEvent::ProbeFailed,
        BridgeEvent::BeginSleep,
        BridgeEvent::WakeFromSleep,
        BridgeEvent::RecoverToActive,
    ];
    let mut state = SandboxState::Uninit;
    let mut rng = 0x1234_5678_9abc_def0u64;
    for _ in 0..100_000 {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let ev = events[(rng >> 32) as usize % events.len()];
        match state.step(ev) {
            Ok(next) => state = next,
            Err(BridgeError::InvalidTransition { from, .. }) => {
                assert_eq!(from, state);
            }
            Err(other) => panic!("unexpected error: {other}"),
        }
        assert!(matches!(
            state,
            SandboxState::Uninit
                | SandboxState::Active
                | SandboxState::Degraded
                | SandboxState::Quarantined
                | SandboxState::HalfOpenProbe
                | SandboxState::SleepConsolidating
        ));
    }
}

#[test]
fn t8_5_circuit_breaker_full_cycle() {
    let mut bridge = SandboxBridge::new(2, 1024, Duration::from_millis(50));
    assert_eq!(
        bridge.transition(BridgeEvent::Initialize).unwrap(),
        SandboxState::Active
    );

    // 2 panics trip the breaker -> Quarantined.
    let _ = bridge.execute_guarded(|| -> i32 { panic!("err1") });
    assert_eq!(bridge.state(), SandboxState::Degraded);
    let _ = bridge.execute_guarded(|| -> i32 { panic!("err2") });
    assert_eq!(bridge.state(), SandboxState::Quarantined);

    // Calls while Quarantined are blocked immediately.
    assert_eq!(
        bridge.execute_guarded(|| 7).unwrap_err(),
        BridgeError::Quarantined
    );

    // Probe fails -> back to Quarantined.
    bridge.transition(BridgeEvent::BeginProbe).unwrap();
    let _ = bridge.execute_guarded(|| -> i32 { panic!("probe fail") });
    assert_eq!(bridge.state(), SandboxState::Quarantined);

    // Probe succeeds -> Active!
    bridge.transition(BridgeEvent::BeginProbe).unwrap();
    assert_eq!(bridge.execute_guarded(|| 99).unwrap(), 99);
    assert_eq!(bridge.state(), SandboxState::Active);
}

#[test]
fn t8_6_shadow_to_canary_promotion_gate() {
    let mut bridge = SandboxBridge::new(2, 1024, Duration::from_millis(50));
    bridge.transition(BridgeEvent::Initialize).unwrap();
    assert_eq!(bridge.tier(), DeploymentTier::Shadow);

    // Reject failing shadow run.
    let bad = ShadowEvaluation {
        baseline_accuracy: 0.90,
        shadow_accuracy: 0.92,
        baseline_p99_us: 100,
        shadow_p99_us: 105,
        failures: 1,
    };
    assert!(matches!(
        bridge.promote_shadow_to_canary(bad),
        Err(BridgeError::PromotionRejected(_))
    ));
    assert_eq!(bridge.tier(), DeploymentTier::Shadow);

    // Approve clean, non-regressing shadow run.
    let good = ShadowEvaluation {
        baseline_accuracy: 0.90,
        shadow_accuracy: 0.93,
        baseline_p99_us: 100,
        shadow_p99_us: 110,
        failures: 0,
    };
    bridge.promote_shadow_to_canary(good).unwrap();
    assert_eq!(bridge.tier(), DeploymentTier::Canary);
}
