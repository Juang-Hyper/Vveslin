#![forbid(unsafe_code)]
//! T21 — Internal Red-Team Adversary (`T21.1`–`T21.6`).

use vveslin_adversary::{AdversaryError, CandidatePlan, DebateOutcome, Objection, RedTeamLobe};
use vveslin_exchange::{ExchangePool, SlotId};
use vveslin_recorder::{FlightRecorder, GENESIS_HASH};

#[test]
fn t21_1_hidden_constraint_flaw_detection() {
    let pool = ExchangePool::new(64).unwrap();
    let mut recorder = FlightRecorder::new(64);
    let mut lobe = RedTeamLobe::new(3);

    let flawed = CandidatePlan {
        plan_id: 101,
        steps: vec![1, 4, 99, 2],
        risk_score: 0.2,
        hidden_constraint_limit: 10,
    };
    let outcome = lobe
        .critique_plan(&pool, &mut recorder, 1, &flawed, 0.2)
        .unwrap();
    assert!(matches!(
        outcome,
        DebateOutcome::Objected {
            objection: Objection {
                step_index: 2,
                violating_value: 99,
                ..
            },
            ..
        }
    ));
}

#[test]
fn t21_2_anti_paralysis_debate_bound() {
    let pool = ExchangePool::new(64).unwrap();
    let mut recorder = FlightRecorder::new(64);
    let mut lobe = RedTeamLobe::new(3);

    let clean = CandidatePlan {
        plan_id: 102,
        steps: vec![1, 2, 3],
        risk_score: 0.1,
        hidden_constraint_limit: 10,
    };

    let high_urgency = lobe
        .critique_plan(&pool, &mut recorder, 10, &clean, 0.95)
        .unwrap();
    assert_eq!(high_urgency, DebateOutcome::Approved { rounds_used: 1 });

    let low_urgency = lobe
        .critique_plan(&pool, &mut recorder, 20, &clean, 0.1)
        .unwrap();
    assert_eq!(low_urgency, DebateOutcome::Approved { rounds_used: 4 });
}

#[test]
fn t21_3_false_alarm_calibration_penalty() {
    let mut lobe = RedTeamLobe::new(3);
    let initial = lobe.suspicion_weight();
    lobe.record_false_alarm();
    lobe.record_false_alarm();
    assert!(
        lobe.suspicion_weight() < initial,
        "repeated false alarms must lower suspicion calibration weight"
    );
}

#[test]
fn t21_4_anti_sycophancy_audit() {
    let pool = ExchangePool::new(64).unwrap();
    let mut recorder = FlightRecorder::new(64);
    let mut lobe = RedTeamLobe::new(3);

    // Even when individual steps are within numeric bounds, extreme risk_score must trigger objection.
    let risky = CandidatePlan {
        plan_id: 104,
        steps: vec![1, 2, 3],
        risk_score: 0.92,
        hidden_constraint_limit: 10,
    };
    let outcome = lobe
        .critique_plan(&pool, &mut recorder, 30, &risky, 0.3)
        .unwrap();
    assert!(
        matches!(outcome, DebateOutcome::Objected { .. }),
        "red-team must not rubber-stamp high-risk plans"
    );
}

#[test]
fn t21_5_mandatory_counter_example_attachment() {
    let pool = ExchangePool::new(64).unwrap();
    let bogus = Objection {
        step_index: 0,
        violating_value: 99,
        counter_example_slot: SlotId::new(999, 0),
        reason: "unsubstantiated".to_string(),
    };
    assert_eq!(
        RedTeamLobe::validate_objection(&pool, &bogus),
        Err(AdversaryError::MissingCounterExample)
    );
}

#[test]
fn t21_6_bit_exact_debate_replay() {
    let pool1 = ExchangePool::new(64).unwrap();
    let pool2 = ExchangePool::new(64).unwrap();
    let mut rec1 = FlightRecorder::new(64);
    let mut rec2 = FlightRecorder::new(64);
    let mut lobe1 = RedTeamLobe::new(3);
    let mut lobe2 = RedTeamLobe::new(3);

    let plan = CandidatePlan {
        plan_id: 777,
        steps: vec![2, 5, 15],
        risk_score: 0.3,
        hidden_constraint_limit: 10,
    };
    let o1 = lobe1
        .critique_plan(&pool1, &mut rec1, 50, &plan, 0.4)
        .unwrap();
    let o2 = lobe2
        .critique_plan(&pool2, &mut rec2, 50, &plan, 0.4)
        .unwrap();
    assert_eq!(o1, o2);
    assert_eq!(rec1.replay_digest(), rec2.replay_digest());
    assert!(rec1.verify_full_from_genesis(GENESIS_HASH));
}
