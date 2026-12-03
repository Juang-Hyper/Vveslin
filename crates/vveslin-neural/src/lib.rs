#![forbid(unsafe_code)]

//! Right hemisphere: quantized neural intuition and speculative drafting.
//!
//! The drafter maintains a small deterministic hidden state, advances it with a
//! quantized weight matrix, and emits a sequence of speculative tokens that can
//! be published into an [`ExchangePool`] for other lobes to consume. Partial
//! rollback allows a caller to reuse a confident prefix and re-run only the
//! uncertain tail with a deterministic correction hint.

use std::fmt;
use std::sync::Arc;

use vveslin_exchange::{ExchangeError, ExchangePool, SlotId};
use vveslin_tensor::{QuantizedI8Matrix, TensorError};

/// Errors produced by the neural drafter.
#[derive(Debug)]
pub enum NeuralError {
    /// The supplied configuration is structurally invalid.
    InvalidConfig(&'static str),
    /// The requested number of draft steps is outside the supported range.
    InvalidSteps(usize),
    /// An input slice contained a NaN or infinite value.
    NonFiniteInput,
    /// A tensor operation failed.
    Tensor(TensorError),
    /// Publishing to the exchange pool failed.
    Exchange(ExchangeError),
}

impl fmt::Display for NeuralError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NeuralError::InvalidConfig(msg) => {
                write!(f, "invalid neural drafter configuration: {msg}")
            }
            NeuralError::InvalidSteps(steps) => {
                write!(f, "invalid number of draft steps: {steps}")
            }
            NeuralError::NonFiniteInput => {
                write!(f, "input contains non-finite values")
            }
            NeuralError::Tensor(err) => write!(f, "tensor error: {err}"),
            NeuralError::Exchange(err) => write!(f, "exchange error: {err}"),
        }
    }
}

impl std::error::Error for NeuralError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            NeuralError::Tensor(err) => Some(err),
            NeuralError::Exchange(err) => Some(err),
            _ => None,
        }
    }
}

impl From<TensorError> for NeuralError {
    fn from(err: TensorError) -> Self {
        NeuralError::Tensor(err)
    }
}

impl From<ExchangeError> for NeuralError {
    fn from(err: ExchangeError) -> Self {
        NeuralError::Exchange(err)
    }
}

/// A single speculative drafting step.
#[derive(Clone, Debug, PartialEq)]
pub struct DraftStep {
    /// Zero-based index of this step within the draft.
    pub step_index: usize,
    /// Deterministically derived token identifier.
    pub token_id: u32,
    /// Confidence in `[0.0, 1.0]` for this step.
    pub confidence: f32,
    /// FNV-1a hash of the hidden state that produced this step.
    pub state_hash: u64,
}

/// A full speculative draft, optionally published to an exchange slot.
#[derive(Debug)]
pub struct SpeculativeDraft {
    /// The drafted steps.
    pub steps: Vec<DraftStep>,
    /// Exchange slot identifier when the draft was published.
    pub slot_id: Option<SlotId>,
    /// Whether quantized weights were used to produce the draft.
    pub quantized_used: bool,
}

/// Deterministic, quantized neural drafter for the right hemisphere.
pub struct NeuralDrafter {
    dim: usize,
    weights: QuantizedI8Matrix,
    bias: Vec<f32>,
}

impl NeuralDrafter {
    /// Create a drafter with a `dim x dim` weight matrix and `dim` bias values.
    ///
    /// The weights are quantized once at construction time.
    pub fn new(dim: usize, weights: &[f32], bias: &[f32]) -> Result<Self, NeuralError> {
        if dim == 0 {
            return Err(NeuralError::InvalidConfig("dim must be greater than zero"));
        }

        let expected_weights = dim
            .checked_mul(dim)
            .ok_or(NeuralError::InvalidConfig("dim * dim overflows usize"))?;

        if weights.len() != expected_weights {
            return Err(NeuralError::InvalidConfig(
                "weights length must equal dim * dim",
            ));
        }
        if bias.len() != dim {
            return Err(NeuralError::InvalidConfig("bias length must equal dim"));
        }
        if !weights.iter().all(|value| value.is_finite())
            || !bias.iter().all(|value| value.is_finite())
        {
            return Err(NeuralError::NonFiniteInput);
        }

        let quantized = QuantizedI8Matrix::quantize(weights, dim, dim)?;

        Ok(Self {
            dim,
            weights: quantized,
            bias: bias.to_vec(),
        })
    }

    /// Draft between 1 and 8 speculative steps from `state`.
    ///
    /// The update is fully deterministic: each step computes
    /// `tanh(W * h + b)`, derives a token id and confidence from the resulting
    /// hidden state, and records a FNV-1a hash of that state.
    pub fn draft_steps(
        &self,
        state: &[f32],
        num_steps: usize,
    ) -> Result<Vec<DraftStep>, NeuralError> {
        self.validate_input(state, num_steps)?;

        let mut cur = state.to_vec();
        let mut steps = Vec::with_capacity(num_steps);

        for step_index in 0..num_steps {
            let (next, step) = self.advance(&cur, step_index)?;
            steps.push(step);
            cur = next;
        }

        Ok(steps)
    }

    /// Draft steps and publish the serialized result into `pool`.
    ///
    /// Steps are serialized in little-endian byte order. The publication uses
    /// `kind = 1` and a surprise value of `1.0 - average_confidence`.
    pub fn draft_into_pool(
        &self,
        pool: &ExchangePool,
        lobe_id: u32,
        state: &[f32],
        num_steps: usize,
    ) -> Result<SpeculativeDraft, NeuralError> {
        let steps = self.draft_steps(state, num_steps)?;

        let avg_confidence = if steps.is_empty() {
            0.0
        } else {
            let total: f32 = steps.iter().map(|step| step.confidence).sum();
            total / steps.len() as f32
        };
        let surprise = (1.0 - avg_confidence).clamp(0.0, 1.0);

        let payload = serialize_steps(&steps);
        let ticket = pool.begin_write(lobe_id, 1, surprise)?;
        let slot_id = pool.publish(ticket, Arc::from(payload.into_boxed_slice()))?;

        Ok(SpeculativeDraft {
            steps,
            slot_id: Some(slot_id),
            quantized_used: true,
        })
    }

    /// Reuse the prefix `0..rollback_step`, perturb the state at
    /// `rollback_step` using `correction_hint`, and redraft the tail.
    ///
    /// Steps before `rollback_step` are bit-identical to a fresh draft. The
    /// perturbed step and all following steps are recomputed deterministically.
    pub fn redraft_from_step(
        &self,
        state: &[f32],
        rollback_step: usize,
        correction_hint: u32,
        num_steps: usize,
    ) -> Result<Vec<DraftStep>, NeuralError> {
        self.validate_input(state, num_steps)?;

        if rollback_step > num_steps {
            return Err(NeuralError::InvalidConfig(
                "rollback_step must not exceed num_steps",
            ));
        }

        let mut cur = state.to_vec();
        let mut steps = Vec::with_capacity(num_steps);

        for step_index in 0..rollback_step {
            let (next, step) = self.advance(&cur, step_index)?;
            steps.push(step);
            cur = next;
        }

        if rollback_step < num_steps {
            self.perturb(&mut cur, rollback_step, correction_hint);

            for step_index in rollback_step..num_steps {
                let (next, step) = self.advance(&cur, step_index)?;
                steps.push(step);
                cur = next;
            }
        }

        Ok(steps)
    }

    fn validate_input(&self, state: &[f32], num_steps: usize) -> Result<(), NeuralError> {
        if state.len() != self.dim {
            return Err(NeuralError::InvalidConfig("state length must equal dim"));
        }
        if !state.iter().all(|value| value.is_finite()) {
            return Err(NeuralError::NonFiniteInput);
        }
        if num_steps == 0 || num_steps > 8 {
            return Err(NeuralError::InvalidSteps(num_steps));
        }
        Ok(())
    }

    fn advance(
        &self,
        cur: &[f32],
        step_index: usize,
    ) -> Result<(Vec<f32>, DraftStep), NeuralError> {
        let projected = self.weights.matmul_f32(cur, 1)?;
        if projected.len() != self.dim {
            return Err(NeuralError::InvalidConfig(
                "matmul returned unexpected output length",
            ));
        }

        let mut next = Vec::with_capacity(self.dim);
        let mut abs_sum = 0.0f32;

        for i in 0..self.dim {
            let value = (projected[i] + self.bias[i]).tanh();
            abs_sum += value.abs();
            next.push(value);
        }

        let state_hash = fnv1a_state(&next);
        let token_id = derive_token_id(state_hash);
        let confidence = (abs_sum / self.dim as f32).clamp(0.0, 1.0);

        let step = DraftStep {
            step_index,
            token_id,
            confidence,
            state_hash,
        };

        Ok((next, step))
    }

    fn perturb(&self, state: &mut [f32], rollback_step: usize, hint: u32) {
        if self.dim == 0 {
            return;
        }

        let index = (hint as usize) % self.dim;
        let mixed = (hint as usize).wrapping_add(rollback_step);
        let amplitude = 0.05 + (mixed % 32) as f32 * 0.01;

        // Move toward zero so the perturbation always changes the component,
        // even when it sits exactly on a tanh boundary.
        let sign = if state[index] >= 0.0 { -1.0f32 } else { 1.0f32 };
        state[index] = (state[index] + sign * amplitude).clamp(-1.0, 1.0);
    }
}

fn fnv1a_state(state: &[f32]) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x100_0000_01b3;

    let mut hash = OFFSET_BASIS;
    for value in state {
        for byte in value.to_bits().to_le_bytes() {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(PRIME);
        }
    }
    hash
}

fn derive_token_id(hash: u64) -> u32 {
    let mut mixed = hash ^ (hash >> 33);
    mixed = mixed.wrapping_mul(0xff51_afd7_ed55_8ccd);
    mixed ^= mixed >> 33;
    (mixed & 0xFFFF_FFFF) as u32
}

fn serialize_steps(steps: &[DraftStep]) -> Vec<u8> {
    // 8 bytes step index + 4 bytes token id + 4 bytes confidence + 8 bytes hash.
    const STEP_BYTES: usize = 24;

    let mut bytes = Vec::with_capacity(steps.len() * STEP_BYTES);
    for step in steps {
        bytes.extend_from_slice(&(step.step_index as u64).to_le_bytes());
        bytes.extend_from_slice(&step.token_id.to_le_bytes());
        bytes.extend_from_slice(&step.confidence.to_bits().to_le_bytes());
        bytes.extend_from_slice(&step.state_hash.to_le_bytes());
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity_weights(dim: usize) -> Vec<f32> {
        let mut weights = vec![0.0f32; dim * dim];
        for i in 0..dim {
            weights[i * dim + i] = 1.0;
        }
        weights
    }

    fn drafter(dim: usize) -> NeuralDrafter {
        let weights = identity_weights(dim);
        let bias = vec![0.0f32; dim];
        NeuralDrafter::new(dim, &weights, &bias).expect("valid drafter")
    }

    fn sample_state(dim: usize) -> Vec<f32> {
        (0..dim).map(|i| ((i as f32) * 0.37 - 0.5).tanh()).collect()
    }

    #[test]
    fn new_rejects_invalid_configurations() {
        assert!(matches!(
            NeuralDrafter::new(0, &[], &[]),
            Err(NeuralError::InvalidConfig(_))
        ));
        assert!(matches!(
            NeuralDrafter::new(2, &[1.0, 0.0, 0.0], &[0.0, 0.0]),
            Err(NeuralError::InvalidConfig(_))
        ));
        assert!(matches!(
            NeuralDrafter::new(2, &[1.0, 0.0, 0.0, 1.0], &[0.0]),
            Err(NeuralError::InvalidConfig(_))
        ));
        assert!(matches!(
            NeuralDrafter::new(2, &[1.0, f32::NAN, 0.0, 1.0], &[0.0, 0.0]),
            Err(NeuralError::NonFiniteInput)
        ));
        assert!(matches!(
            NeuralDrafter::new(2, &[1.0, 0.0, 0.0, 1.0], &[0.0, f32::INFINITY]),
            Err(NeuralError::NonFiniteInput)
        ));
    }

    #[test]
    fn rejects_non_finite_and_mismatched_state() {
        let drafter = drafter(3);
        let mut state = vec![0.1, 0.2, 0.3];
        state[1] = f32::INFINITY;
        assert!(matches!(
            drafter.draft_steps(&state, 4),
            Err(NeuralError::NonFiniteInput)
        ));
        assert!(matches!(
            drafter.draft_steps(&[0.0f32; 2], 4),
            Err(NeuralError::InvalidConfig(_))
        ));
    }

    #[test]
    fn quantizes_weights_at_construction() {
        let drafter = drafter(4);
        let state = sample_state(4);
        let steps = drafter.draft_steps(&state, 4).expect("draft");
        assert_eq!(steps.len(), 4);
        // Quantized weights are used internally; drafting must still work and
        // produce bounded, finite outputs.
        for step in &steps {
            assert!(step.confidence.is_finite());
            assert!((0.0..=1.0).contains(&step.confidence));
        }
    }

    #[test]
    fn drafts_four_to_eight_steps() {
        let drafter = drafter(4);
        let state = sample_state(4);

        for num_steps in 4..=8 {
            let steps = drafter
                .draft_steps(&state, num_steps)
                .expect("draft within supported range");
            assert_eq!(steps.len(), num_steps);
            for (index, step) in steps.iter().enumerate() {
                assert_eq!(step.step_index, index);
                assert!((0.0..=1.0).contains(&step.confidence));
            }
        }

        assert!(matches!(
            drafter.draft_steps(&state, 0),
            Err(NeuralError::InvalidSteps(0))
        ));
        assert!(matches!(
            drafter.draft_steps(&state, 9),
            Err(NeuralError::InvalidSteps(9))
        ));
    }

    #[test]
    fn drafting_is_bit_exact_deterministic() {
        let first = drafter(4);
        let second = drafter(4);
        let state = sample_state(4);

        let a = first.draft_steps(&state, 6).expect("first draft");
        let b = first.draft_steps(&state, 6).expect("repeat draft");
        let c = second.draft_steps(&state, 6).expect("independent draft");

        assert_eq!(a, b);
        assert_eq!(a, c);

        for (left, right) in a.iter().zip(c.iter()) {
            assert_eq!(left.state_hash, right.state_hash);
            assert_eq!(left.token_id, right.token_id);
            assert_eq!(left.confidence.to_bits(), right.confidence.to_bits());
        }
    }

    #[test]
    fn publishes_speculative_draft_to_pool() {
        let drafter = drafter(4);
        let pool = ExchangePool::new(256).expect("exchange pool");
        let state = sample_state(4);

        let draft = drafter
            .draft_into_pool(&pool, 42, &state, 5)
            .expect("publish draft");

        assert_eq!(draft.steps.len(), 5);
        assert!(draft.quantized_used);
        assert!(draft.slot_id.is_some());

        let second = drafter
            .draft_into_pool(&pool, 42, &state, 5)
            .expect("publish second draft");
        assert!(second.slot_id.is_some());
    }

    #[test]
    fn partial_rollback_reuses_prefix_and_diverges_at_k() {
        let drafter = drafter(5);
        let state = sample_state(5);
        let num_steps = 7;
        let base = drafter.draft_steps(&state, num_steps).expect("base draft");

        for rollback_step in 1..num_steps {
            let hint = 0x1234_5678u32 ^ (rollback_step as u32);
            let redrafted = drafter
                .redraft_from_step(&state, rollback_step, hint, num_steps)
                .expect("redraft");

            assert_eq!(redrafted.len(), num_steps);
            assert_eq!(
                &redrafted[..rollback_step],
                &base[..rollback_step],
                "steps before rollback must be reused (k={rollback_step})"
            );
            assert_ne!(
                redrafted[rollback_step], base[rollback_step],
                "rollback must change the step at k={rollback_step}"
            );
            assert_ne!(
                redrafted[rollback_step].state_hash, base[rollback_step].state_hash,
                "rollback must perturb the hidden state at k={rollback_step}"
            );
        }
    }

    #[test]
    fn rollback_at_zero_redrafts_whole_sequence_deterministically() {
        let drafter = drafter(4);
        let state = sample_state(4);
        let num_steps = 6;

        let first = drafter
            .redraft_from_step(&state, 0, 99, num_steps)
            .expect("rollback to zero");
        let second = drafter
            .redraft_from_step(&state, 0, 99, num_steps)
            .expect("repeat rollback to zero");

        assert_eq!(first, second);
        assert_eq!(first.len(), num_steps);
        for (index, step) in first.iter().enumerate() {
            assert_eq!(step.step_index, index);
        }

        assert!(matches!(
            drafter.redraft_from_step(&state, num_steps + 1, 1, num_steps),
            Err(NeuralError::InvalidConfig(_))
        ));
    }
}
