#![forbid(unsafe_code)]
//! T05 — Affective Neuromodulators & Rolling ECE Calibration (`T5.1`–`T5.5`).

use vveslin_affect::AffectEngine;

#[test]
fn t5_1_overconfidence_ece_correction() {
    let mut engine = AffectEngine::new(64);
    let initial_caution = engine.modulators().cortisol_caution;

    // Repeatedly overconfident (0.95 confidence, always wrong).
    for _ in 0..40 {
        engine.record_outcome(0.95, false);
    }

    assert!(engine.ece() > 0.5, "ECE should spike under overconfidence");
    assert!(
        engine.modulators().cortisol_caution > initial_caution,
        "cortisol caution should rise"
    );
    let effective = engine.effective_confidence(0.95);
    assert!(
        effective < 0.6,
        "effective confidence must be damped under high ECE + caution, got {effective}"
    );
}

#[test]
fn t5_2_urgency_anytime_cutoff() {
    let mut engine = AffectEngine::new(32);
    engine.modulators_mut().norepinephrine_urgency = 0.05;
    let relaxed_budget = engine.anytime_step_budget(100);

    engine.modulators_mut().norepinephrine_urgency = 0.95;
    let urgent_budget = engine.anytime_step_budget(100);

    assert!(
        urgent_budget < relaxed_budget && urgent_budget >= 10,
        "high urgency must trigger anytime cutoff: urgent={urgent_budget}, relaxed={relaxed_budget}"
    );
}

#[test]
fn t5_3_curiosity_exploration() {
    let mut engine = AffectEngine::new(32);
    engine.modulators_mut().acetylcholine_curiosity = 0.2;
    let low = engine.curiosity_bonus(0.8);

    engine.modulators_mut().acetylcholine_curiosity = 0.9;
    let high = engine.curiosity_bonus(0.8);

    assert!(
        high > low,
        "higher acetylcholine curiosity must increase exploration bonus"
    );
    assert_eq!(engine.curiosity_bonus(-0.5), 0.0);
}

#[test]
fn t5_4_cognitive_load_shedding() {
    let mut engine = AffectEngine::new(32);
    engine.modulators_mut().cortisol_caution = 0.9;
    engine.modulators_mut().serotonin = 0.1;
    // With high caution and low patience, shedding threshold drops toward 50%.
    assert!(engine.should_shed_load(60, 100));
    assert!(!engine.should_shed_load(30, 100));
}

#[test]
fn t5_5_homeostatic_anti_oscillation() {
    let mut engine = AffectEngine::new(32);
    engine.modulators_mut().serotonin = 0.5;
    let mut prev = engine.modulators().serotonin;
    for tick in 0..200 {
        // Feed alternating extreme +/-100 stimuli to try to induce 0 <-> 1 oscillation.
        let stim = if tick % 2 == 0 { 100.0 } else { -100.0 };
        engine.homeostatic_step(stim);
        let cur = engine.modulators().serotonin;
        assert!(
            (cur - prev).abs() < 0.15,
            "single-tick jump too large (oscillation hazard): {prev} -> {cur}"
        );
        assert!(
            (0.1..=0.9).contains(&cur),
            "serotonin escaped homeostatic band: {cur}"
        );
        prev = cur;
    }
}
