#![forbid(unsafe_code)]
//! T07 — Sparse Liquid Router, Predictive Prefetch & Neurogenesis (`T7.1`–`T7.5`).

use vveslin_bridge::ShadowEvaluation;
use vveslin_experts::{ExpertError, SparseRouter};

#[test]
fn t7_1_anti_routing_collapse_entropy_floor() {
    let mut router = SparseRouter::new(4, 2, 0.5).unwrap();
    for id in 0..8u32 {
        let mut sig = vec![0.2f32; 4];
        sig[(id as usize) % 4] = 0.7;
        router
            .register_active_expert(id, sig, vec![0.1 * id as f32; 4])
            .unwrap();
    }

    let query = [0.8f32, 0.2, 0.2, 0.2];
    let mut seen_primary = std::collections::BTreeSet::new();
    for tick in 1..=32u64 {
        let decision = router.route(&query, tick).unwrap();
        assert!(
            decision.routing_entropy >= 0.5,
            "entropy collapsed below floor at tick {tick}: {}",
            decision.routing_entropy
        );
        seen_primary.insert(decision.selected_ids[0]);
    }
    assert!(
        seen_primary.len() >= 2,
        "load balancing must rotate experts to prevent collapse"
    );
}

#[test]
fn t7_2_topk_compute_ceiling_256_experts() {
    let mut router = SparseRouter::new(4, 4, 0.1).unwrap();
    for id in 0..256u32 {
        let sig = vec![((id % 7) as f32) * 0.1; 4];
        router
            .register_active_expert(id, sig, vec![1.0; 4])
            .unwrap();
    }
    assert_eq!(router.active_count(), 256);

    let decision = router.route(&[1.0, 0.5, 0.25, 0.1], 1).unwrap();
    assert_eq!(
        decision.selected_ids.len(),
        4,
        "sparse compute ceiling must stay <= top_k (4) out of 256 experts"
    );
}

#[test]
fn t7_3_predictive_prefetch_hit_rate() {
    let mut router = SparseRouter::new(4, 2, 0.0).unwrap();
    router
        .register_active_expert(1, vec![1.0, 0.0, 0.0, 0.0], vec![1.0; 4])
        .unwrap();
    router
        .register_active_expert(2, vec![0.0, 1.0, 0.0, 0.0], vec![2.0; 4])
        .unwrap();

    for tick in 1..=20u64 {
        let _ = router.route(&[1.0, 0.0, 0.0, 0.0], tick).unwrap();
    }
    assert!(
        router.prefetch_hit_rate() > 0.85,
        "predictive prefetch hit rate too low: {}",
        router.prefetch_hit_rate()
    );
}

#[test]
fn t7_4_neurogenesis_shadow_quarantine_and_promotion() {
    let mut router = SparseRouter::new(4, 2, 0.1).unwrap();
    router
        .register_active_expert(1, vec![0.1, 0.1, 0.1, 0.1], vec![0.0; 4])
        .unwrap();
    // Spawn new expert in shadow quarantine with dominant signature.
    router
        .spawn_neurogenesis_shadow(99, vec![10.0, 10.0, 10.0, 10.0], vec![5.0; 4])
        .unwrap();
    assert_eq!(router.shadow_count(), 1);

    // Must NOT be selected before promotion.
    let pre = router.route(&[1.0, 1.0, 1.0, 1.0], 1).unwrap();
    assert!(!pre.selected_ids.contains(&99));

    // Reject failing shadow eval.
    let bad_eval = ShadowEvaluation {
        baseline_accuracy: 0.9,
        shadow_accuracy: 0.85,
        baseline_p99_us: 100,
        shadow_p99_us: 100,
        failures: 0,
    };
    assert!(matches!(
        router.promote_shadow_expert(99, bad_eval),
        Err(ExpertError::Bridge(_))
    ));

    // Passing eval promotes expert into active routing.
    let good_eval = ShadowEvaluation {
        baseline_accuracy: 0.9,
        shadow_accuracy: 0.95,
        baseline_p99_us: 100,
        shadow_p99_us: 105,
        failures: 0,
    };
    router.promote_shadow_expert(99, good_eval).unwrap();
    assert_eq!(router.shadow_count(), 0);
    let post = router.route(&[1.0, 1.0, 1.0, 1.0], 2).unwrap();
    assert!(post.selected_ids.contains(&99));
}

#[test]
fn t7_5_dead_expert_cold_archival() {
    let mut router = SparseRouter::new(4, 1, 0.0).unwrap();
    router
        .register_active_expert(1, vec![1.0, 0.0, 0.0, 0.0], vec![1.0; 4])
        .unwrap();
    router
        .register_active_expert(2, vec![0.0, 0.0, 0.0, 1.0], vec![1.0; 4])
        .unwrap();

    for tick in 1..=50u64 {
        let _ = router.route(&[1.0, 0.0, 0.0, 0.0], tick).unwrap();
    }
    let archived = router.archive_dead_experts(50, 25);
    assert_eq!(archived, 1);
    assert_eq!(router.archived_count(), 1);
    assert_eq!(router.active_count(), 1);
}
