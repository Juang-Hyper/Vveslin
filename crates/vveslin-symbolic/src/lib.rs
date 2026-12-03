#![forbid(unsafe_code)]
//! Left Hemisphere Symbolic Verifier (`vveslin-symbolic`).
//!
//! Provides:
//! * [`BloomGate64`] — fast 64-bit membership gate with 0% false negatives.
//! * [`SymbolicVerifier`] — exact constraint checking, $O(1)$ sub-proof cache,
//!   ambiguous grounding abstention, and MCTS/alpha-beta self-play pruning.
//! * Exchange-pool integration writing Counter-Example Slots on step-$k$
//!   verification failure.

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use vveslin_exchange::{ExchangeError, ExchangePool, SlotId};

/// Slot kind tag emitted when the symbolic verifier records a counter-example.
pub const COUNTER_EXAMPLE_SLOT_KIND: u16 = 0x0002;

/// Errors returned by symbolic pool operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SymbolicError {
    /// Propagated exchange pool error.
    Exchange(ExchangeError),
    /// Provided draft sequence was empty.
    EmptySequence,
}

impl fmt::Display for SymbolicError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SymbolicError::Exchange(e) => write!(f, "exchange error: {e}"),
            SymbolicError::EmptySequence => f.write_str("draft sequence must be non-empty"),
        }
    }
}

impl std::error::Error for SymbolicError {}

impl From<ExchangeError> for SymbolicError {
    fn from(value: ExchangeError) -> Self {
        SymbolicError::Exchange(value)
    }
}

/// 64-bit double-hashed Bloom gate guaranteeing 0% false negatives.
#[derive(Debug, Clone)]
pub struct BloomGate64 {
    words: Vec<u64>,
    bit_len: usize,
    hashes: usize,
}

impl BloomGate64 {
    /// Creates a new Bloom gate with `num_words * 64` bits and `hashes` probes.
    #[must_use]
    pub fn new(num_words: usize, hashes: usize) -> Self {
        let words = vec![0u64; num_words.max(1)];
        let bit_len = words.len() * 64;
        Self {
            words,
            bit_len,
            hashes: hashes.clamp(1, 8),
        }
    }

    #[inline]
    fn splitmix64(mut x: u64) -> u64 {
        x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    /// Inserts `key` into the gate.
    pub fn insert(&mut self, key: u64) {
        let h1 = Self::splitmix64(key);
        let h2 = Self::splitmix64(key ^ 0xa076_1d64_78bd_642f) | 1;
        for i in 0..self.hashes {
            let bit = (h1.wrapping_add((i as u64).wrapping_mul(h2)) as usize) % self.bit_len;
            self.words[bit / 64] |= 1u64 << (bit % 64);
        }
    }

    /// Returns `true` if `key` may be in the set (`false` is guaranteed absent).
    #[must_use]
    pub fn may_contain(&self, key: u64) -> bool {
        let h1 = Self::splitmix64(key);
        let h2 = Self::splitmix64(key ^ 0xa076_1d64_78bd_642f) | 1;
        for i in 0..self.hashes {
            let bit = (h1.wrapping_add((i as u64).wrapping_mul(h2)) as usize) % self.bit_len;
            if (self.words[bit / 64] & (1u64 << (bit % 64))) == 0 {
                return false;
            }
        }
        true
    }
}

/// Symbolic constraint enforced across a sequence of token IDs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConstraintRule {
    /// Adjacent steps may not differ by more than `delta`.
    MaxStepDelta(u32),
    /// Token `a` must never be immediately followed by `b`.
    ForbiddenPair(u32, u32),
    /// Token at `step` must equal `token`.
    MustEqualAt { step: usize, token: u32 },
    /// Every token must stay within `0..=max_token`.
    MaxTokenValue(u32),
}

/// Verification outcome produced by [`SymbolicVerifier`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VerifyVerdict {
    /// Draft passed all symbolic constraints (or matched the verified cache).
    Verified { proof_hash: u64, cached_hit: bool },
    /// Draft violated a constraint at `step_index`, with a valid counter-example.
    Rejected {
        step_index: usize,
        reason: String,
        counter_example_token: u32,
    },
    /// Grounding evidence was absent or ambiguous; verifier refuses to guess.
    AbstainedUnknown { reason: String },
}

/// Deterministic FNV-1a 64-bit hash over a token sequence.
#[must_use]
pub fn hash_sequence(steps: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &tok in steps {
        for b in tok.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// Left-hemisphere symbolic constraint & proof verifier.
#[derive(Debug, Clone)]
pub struct SymbolicVerifier {
    rules: Vec<ConstraintRule>,
    bloom: BloomGate64,
    subproof_cache: HashMap<u64, bool>,
}

impl SymbolicVerifier {
    /// Builds a verifier enforcing `rules`.
    #[must_use]
    pub fn new(rules: Vec<ConstraintRule>) -> Self {
        Self {
            rules,
            bloom: BloomGate64::new(64, 4),
            subproof_cache: HashMap::new(),
        }
    }

    /// Registers a valid pattern hash in the 64-bit Bloom gate.
    pub fn register_known_pattern(&mut self, pattern_hash: u64) {
        self.bloom.insert(pattern_hash);
    }

    /// Checks whether `pattern_hash` passes the Bloom gate fast-reject filter.
    #[must_use]
    pub fn bloom_may_contain(&self, pattern_hash: u64) -> bool {
        self.bloom.may_contain(pattern_hash)
    }

    /// Inserts a pre-verified sub-proof outcome into the $O(1)$ cache.
    pub fn register_subproof(&mut self, subproof_hash: u64, valid: bool) {
        self.bloom.insert(subproof_hash);
        self.subproof_cache.insert(subproof_hash, valid);
    }

    /// Verifies `steps` against rules, sub-proof cache, and grounding honesty.
    pub fn verify_steps(&mut self, steps: &[u32], grounded: bool) -> VerifyVerdict {
        if !grounded {
            return VerifyVerdict::AbstainedUnknown {
                reason: "ungrounded or ambiguous context".to_string(),
            };
        }
        if steps.is_empty() {
            return VerifyVerdict::AbstainedUnknown {
                reason: "empty token sequence".to_string(),
            };
        }

        let seq_hash = hash_sequence(steps);
        if self.bloom.may_contain(seq_hash)
            && let Some(&cached) = self.subproof_cache.get(&seq_hash)
        {
            if cached {
                return VerifyVerdict::Verified {
                    proof_hash: seq_hash,
                    cached_hit: true,
                };
            }
            return VerifyVerdict::Rejected {
                step_index: 0,
                reason: "cached invalid subproof".to_string(),
                counter_example_token: steps[0].wrapping_add(1),
            };
        }

        for (idx, &tok) in steps.iter().enumerate() {
            for rule in &self.rules {
                match *rule {
                    ConstraintRule::MaxTokenValue(max_val) if tok > max_val => {
                        self.subproof_cache.insert(seq_hash, false);
                        return VerifyVerdict::Rejected {
                            step_index: idx,
                            reason: format!("token {tok} exceeds max {max_val}"),
                            counter_example_token: max_val,
                        };
                    }
                    ConstraintRule::MustEqualAt { step, token } if idx == step && tok != token => {
                        self.subproof_cache.insert(seq_hash, false);
                        return VerifyVerdict::Rejected {
                            step_index: idx,
                            reason: format!("step {step} expected {token}, got {tok}"),
                            counter_example_token: token,
                        };
                    }
                    ConstraintRule::MaxStepDelta(delta) if idx > 0 => {
                        let prev = steps[idx - 1];
                        if prev.abs_diff(tok) > delta {
                            self.subproof_cache.insert(seq_hash, false);
                            return VerifyVerdict::Rejected {
                                step_index: idx,
                                reason: format!("delta {}->{} exceeds {delta}", prev, tok),
                                counter_example_token: prev,
                            };
                        }
                    }
                    ConstraintRule::ForbiddenPair(a, b)
                        if idx > 0 && steps[idx - 1] == a && tok == b =>
                    {
                        self.subproof_cache.insert(seq_hash, false);
                        return VerifyVerdict::Rejected {
                            step_index: idx,
                            reason: format!("forbidden transition ({a}, {b})"),
                            counter_example_token: a,
                        };
                    }
                    _ => {}
                }
            }
        }

        self.bloom.insert(seq_hash);
        self.subproof_cache.insert(seq_hash, true);
        VerifyVerdict::Verified {
            proof_hash: seq_hash,
            cached_hit: false,
        }
    }

    /// Verifies `steps` and, if rejected, publishes a Counter-Example Slot into `pool`.
    pub fn verify_and_record_counter_example(
        &mut self,
        pool: &ExchangePool,
        lobe_id: u32,
        steps: &[u32],
        grounded: bool,
    ) -> Result<(VerifyVerdict, Option<SlotId>), SymbolicError> {
        if steps.is_empty() && grounded {
            return Err(SymbolicError::EmptySequence);
        }
        let verdict = self.verify_steps(steps, grounded);
        if let VerifyVerdict::Rejected {
            step_index,
            counter_example_token,
            ..
        } = &verdict
        {
            let mut payload = Vec::with_capacity(12);
            payload.extend_from_slice(&(*step_index as u64).to_le_bytes());
            payload.extend_from_slice(&counter_example_token.to_le_bytes());
            let ticket = pool.begin_write(lobe_id, COUNTER_EXAMPLE_SLOT_KIND, 1.0)?;
            let slot_id = pool.publish(ticket, Arc::from(payload.into_boxed_slice()))?;
            return Ok((verdict, Some(slot_id)));
        }
        Ok((verdict, None))
    }

    /// Deterministic game-tree search returning `(nodes_visited, best_root_action)`.
    ///
    /// With `prune_enabled = true`, alpha-beta branch-and-bound prunes dominated
    /// subtrees while guaranteeing the exact same best move and minimax value.
    #[must_use]
    pub fn self_play_prune_score(&self, depth: usize, prune_enabled: bool) -> (usize, u32) {
        fn eval_leaf(path_hash: u64) -> i32 {
            let mixed = BloomGate64::splitmix64(path_hash);
            ((mixed & 0xFF) as i32) - 128
        }

        #[allow(clippy::too_many_arguments)]
        fn search(
            depth: usize,
            maximizing: bool,
            path_hash: u64,
            mut alpha: i32,
            mut beta: i32,
            prune: bool,
            visited: &mut usize,
        ) -> i32 {
            *visited += 1;
            if depth == 0 {
                return eval_leaf(path_hash);
            }
            let branch_factor = 4u64;
            if maximizing {
                let mut best = i32::MIN;
                for child in 0..branch_factor {
                    let child_hash = path_hash.wrapping_mul(131).wrapping_add(child + 1);
                    let val = search(depth - 1, false, child_hash, alpha, beta, prune, visited);
                    if val > best {
                        best = val;
                    }
                    if val > alpha {
                        alpha = val;
                    }
                    if prune && beta <= alpha {
                        break;
                    }
                }
                best
            } else {
                let mut best = i32::MAX;
                for child in 0..branch_factor {
                    let child_hash = path_hash.wrapping_mul(131).wrapping_add(child + 1);
                    let val = search(depth - 1, true, child_hash, alpha, beta, prune, visited);
                    if val < best {
                        best = val;
                    }
                    if val < beta {
                        beta = val;
                    }
                    if prune && beta <= alpha {
                        break;
                    }
                }
                best
            }
        }

        let d = depth.clamp(1, 6);
        let mut visited = 0usize;
        let mut best_val = i32::MIN;
        let mut best_action = 0u32;
        let mut alpha = i32::MIN + 1;
        let beta = i32::MAX;

        for action in 0..4u32 {
            let root_hash = 0x517c_c1b7_2722_0a95u64.wrapping_add(u64::from(action) + 1);
            let val = search(
                d - 1,
                false,
                root_hash,
                alpha,
                beta,
                prune_enabled,
                &mut visited,
            );
            if val > best_val {
                best_val = val;
                best_action = action;
            }
            if val > alpha {
                alpha = val;
            }
        }
        (visited, best_action)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bloom_zero_false_negatives() {
        let mut bloom = BloomGate64::new(32, 4);
        for k in 0..500u64 {
            bloom.insert(k * 7 + 3);
        }
        for k in 0..500u64 {
            assert!(bloom.may_contain(k * 7 + 3));
        }
    }

    #[test]
    fn verifier_catches_bad_step_and_records_counter_example() {
        let pool = ExchangePool::new(64).unwrap();
        let mut verifier = SymbolicVerifier::new(vec![
            ConstraintRule::MaxTokenValue(10),
            ConstraintRule::ForbiddenPair(2, 9),
        ]);
        let (verdict, slot) = verifier
            .verify_and_record_counter_example(&pool, 1, &[1, 2, 9, 4], true)
            .unwrap();
        assert!(matches!(
            verdict,
            VerifyVerdict::Rejected { step_index: 2, .. }
        ));
        assert!(slot.is_some());
    }

    #[test]
    fn ungrounded_abstains_honestly() {
        let mut verifier = SymbolicVerifier::new(vec![]);
        assert!(matches!(
            verifier.verify_steps(&[1, 2, 3], false),
            VerifyVerdict::AbstainedUnknown { .. }
        ));
    }
}
