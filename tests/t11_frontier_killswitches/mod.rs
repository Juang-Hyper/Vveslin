#![forbid(unsafe_code)]
//! T11 — Frontier Labs Empirical Kill Switches (`T11.1`–`T11.6`).

use std::time::Duration;

use vveslin_bridge::{
    ActiveInferenceEfeLab, CounterfactualDreamingLab, FractalSubBrainLab, LabVerdict, SandboxState,
};

#[test]
fn t11_1_active_inference_ab_passes_within_budget() {
    let mut lab = ActiveInferenceEfeLab::new(Duration::from_millis(50));
    assert_eq!(lab.evaluate_ab(1000, 1100), LabVerdict::Active);
    assert_eq!(lab.state(), SandboxState::Active);
}

#[test]
fn t11_2_active_inference_15_percent_latency_kill_switch() {
    let mut lab = ActiveInferenceEfeLab::new(Duration::from_millis(50));
    assert_eq!(lab.evaluate_ab(1000, 1200), LabVerdict::TrippedKillSwitch);
    assert_eq!(lab.state(), SandboxState::Quarantined);
}

#[test]
fn t11_3_counterfactual_dreaming_holdout_passes() {
    let mut lab = CounterfactualDreamingLab::new(Duration::from_millis(50));
    assert_eq!(lab.evaluate_holdout(0.92, 0.91), LabVerdict::Active);
    assert_eq!(lab.state(), SandboxState::Active);
}

#[test]
fn t11_4_counterfactual_dreaming_2_percent_forgetting_kill_switch() {
    let mut lab = CounterfactualDreamingLab::new(Duration::from_millis(50));
    assert_eq!(
        lab.evaluate_holdout(0.92, 0.88),
        LabVerdict::TrippedKillSwitch
    );
    assert_eq!(lab.state(), SandboxState::Quarantined);
}

#[test]
fn t11_5_fractal_sub_brains_passes_within_30_percent() {
    let mut lab = FractalSubBrainLab::new(Duration::from_millis(50));
    assert_eq!(lab.evaluate_overhead(100, 125), LabVerdict::Active);
    assert_eq!(lab.state(), SandboxState::Active);
}

#[test]
fn t11_6_fractal_30_percent_overhead_kill_switch() {
    let mut lab = FractalSubBrainLab::new(Duration::from_millis(50));
    assert_eq!(
        lab.evaluate_overhead(100, 145),
        LabVerdict::TrippedKillSwitch
    );
    assert_eq!(lab.state(), SandboxState::Quarantined);
}
