#![forbid(unsafe_code)]
//! T04 — Dual-Hemisphere Verification & Speculative Drafting (`T4.1`–`T4.5`).
//!
//! Exercises `vveslin_neural` (Right Hemisphere) and `vveslin_symbolic`
//! (Left Hemisphere) coordinating through `vveslin_exchange::ExchangePool`.

use vveslin_exchange::ExchangePool;
use vveslin_neural::NeuralDrafter;
use vveslin_symbolic::{
    BloomGate64, COUNTER_EXAMPLE_SLOT_KIND, ConstraintRule, SymbolicVerifier, VerifyVerdict,
    hash_sequence,
};

fn build_drafter() -> NeuralDrafter {
    let dim = 4usize;
    let weights = vec![
        0.5, -0.2, 0.1, 0.3, 0.4, 0.6, -0.3, 0.1, -0.2, 0.3, 0.7, -0.4, 0.1, 0.2, -0.1, 0.8,
    ];
    let bias = vec![0.05, -0.05, 0.1, 0.0];
    NeuralDrafter::new(dim, &weights, &bias).expect("valid drafter")
}

#[test]
fn t4_1_hallucination_interception() {
    let pool = ExchangePool::new(64).expect("pool");
    let drafter = build_drafter();
    let state = [0.6f32, -0.3, 0.2, 0.5];
    let draft = drafter
        .draft_into_pool(&pool, 1, &state, 6)
        .expect("draft into pool");
    assert!(draft.quantized_used);
    assert!(draft.slot_id.is_some());

    let tokens: Vec<u32> = draft.steps.iter().map(|s| s.token_id).collect();
    // Force an impossible constraint at step 2 so the hallucinated draft is caught.
    let impossible_token = tokens[2].wrapping_add(1);
    let mut verifier = SymbolicVerifier::new(vec![ConstraintRule::MustEqualAt {
        step: 2,
        token: impossible_token,
    }]);

    let (verdict, cex_slot) = verifier
        .verify_and_record_counter_example(&pool, 2, &tokens, true)
        .expect("verify should succeed");

    assert!(matches!(
        verdict,
        VerifyVerdict::Rejected {
            step_index: 2,
            counter_example_token,
            ..
        } if counter_example_token == impossible_token
    ));
    let cex_id = cex_slot.expect("counter-example slot must be published");
    let slot = pool.read(cex_id).expect("read counter-example slot");
    assert_eq!(slot.kind, COUNTER_EXAMPLE_SLOT_KIND);
    assert_eq!(slot.payload.len(), 12);
}

#[test]
fn t4_2_bloom_gate_fast_reject_zero_fn() {
    let mut bloom = BloomGate64::new(64, 4);
    let inserted: Vec<u64> = (1..=1_000u64)
        .map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15))
        .collect();
    for &key in &inserted {
        bloom.insert(key);
    }

    // 0% false negatives: every inserted key MUST be reported as may_contain == true.
    for &key in &inserted {
        assert!(
            bloom.may_contain(key),
            "Bloom gate produced false negative for key {key}"
        );
    }

    // Uninserted keys should mostly be fast-rejected.
    let mut rejected = 0usize;
    for i in 10_001..=11_000u64 {
        let absent = i.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        if !bloom.may_contain(absent) {
            rejected += 1;
        }
    }
    assert!(
        rejected > 800,
        "expected >80% fast reject rate on absent keys, got {rejected}/1000"
    );
}

#[test]
fn t4_3_subproof_o1_hit() {
    let mut verifier = SymbolicVerifier::new(vec![ConstraintRule::MaxTokenValue(10_000)]);
    let seq = [10u32, 20, 30, 40];
    let h = hash_sequence(&seq);

    let first = verifier.verify_steps(&seq, true);
    assert_eq!(
        first,
        VerifyVerdict::Verified {
            proof_hash: h,
            cached_hit: false
        }
    );

    let second = verifier.verify_steps(&seq, true);
    assert_eq!(
        second,
        VerifyVerdict::Verified {
            proof_hash: h,
            cached_hit: true
        }
    );
}

#[test]
fn t4_4_ambiguous_grounding_honesty() {
    let mut verifier = SymbolicVerifier::new(vec![]);
    let verdict = verifier.verify_steps(&[1, 2, 3, 4], false);
    assert!(
        matches!(verdict, VerifyVerdict::AbstainedUnknown { .. }),
        "ungrounded input must abstain rather than fabricate verification: {verdict:?}"
    );
}

#[test]
fn t4_5_self_play_pruning_speedup() {
    let verifier = SymbolicVerifier::new(vec![]);
    let (unpruned_nodes, unpruned_best) = verifier.self_play_prune_score(5, false);
    let (pruned_nodes, pruned_best) = verifier.self_play_prune_score(5, true);

    assert_eq!(
        pruned_best, unpruned_best,
        "alpha-beta pruning must choose identical optimal action"
    );
    assert!(
        pruned_nodes < unpruned_nodes / 2,
        "pruning must reduce visited nodes significantly: pruned={pruned_nodes}, unpruned={unpruned_nodes}"
    );
}

#[test]
fn t4_6_speculative_draft_bit_exact_equivalence() {
    let drafter = build_drafter();
    let state = [0.25f32, -0.4, 0.7, -0.15];

    let d1 = drafter.draft_steps(&state, 6).expect("draft 1");
    let d2 = drafter.draft_steps(&state, 6).expect("draft 2");
    assert_eq!(d1, d2, "speculative draft must be bit-exact across runs");

    // Step-by-step single rollout must match multi-step draft prefix token-for-token.
    let prefix = drafter.draft_steps(&state, 3).expect("prefix");
    assert_eq!(&d1[..3], prefix.as_slice());
}

#[test]
fn t4_7_partial_rollback_at_step_k() {
    let drafter = build_drafter();
    let state = [0.35f32, 0.15, -0.55, 0.45];

    let original = drafter.draft_steps(&state, 6).expect("original draft");
    let k = 3usize;
    let rolled_back = drafter
        .redraft_from_step(&state, k, 999, 6)
        .expect("partial rollback draft");

    assert_eq!(rolled_back.len(), 6);
    assert_eq!(
        &rolled_back[..k],
        &original[..k],
        "prefix 0..k must be preserved verbatim during partial rollback"
    );
    assert_ne!(
        rolled_back[k..],
        original[k..],
        "tail k.. must diverge after correction hint"
    );
}
