#![forbid(unsafe_code)]
//! Fast-weight associative memory: normalized delta-rule ("test-time training")
//! updates, EWC anchoring, and preemptible sleep consolidation.

pub mod wal;

pub use wal::{InvariantGate, MemoryError, WalMmapStore, crc32};

/// Dense `dim x dim` fast weights with decay and EWC pull toward an anchor.
#[derive(Debug, Clone)]
pub struct FastWeightMemory {
    dim: usize,
    weights: Vec<f32>,
    anchor_weights: Vec<f32>,
    lr: f32,
    decay: f32,
    ewc_lambda: f32,
}

impl FastWeightMemory {
    pub fn new(dim: usize, lr: f32, decay: f32, ewc_lambda: f32) -> Result<Self, MemoryError> {
        if dim == 0 {
            return Err(MemoryError::InvalidInvariant("dim must be non-zero".into()));
        }
        if !lr.is_finite() || !decay.is_finite() || !ewc_lambda.is_finite() {
            return Err(MemoryError::InvalidInvariant(
                "hyperparameters must be finite".into(),
            ));
        }
        let n = dim.checked_mul(dim).ok_or(MemoryError::CapacityExceeded {
            needed: usize::MAX,
            capacity: 0,
        })?;
        Ok(Self {
            dim,
            weights: vec![0.0; n],
            anchor_weights: vec![0.0; n],
            lr,
            decay,
            ewc_lambda,
        })
    }

    /// One normalized Hebbian/delta step with decay + EWC; returns MSE loss.
    pub fn update_ttt(
        &mut self,
        key: &[f32],
        target: &[f32],
        gate: &InvariantGate,
    ) -> Result<f32, MemoryError> {
        if key.len() != self.dim || target.len() != self.dim {
            return Err(MemoryError::InvalidInvariant(format!(
                "expected length {}, got key={}, target={}",
                self.dim,
                key.len(),
                target.len()
            )));
        }
        gate.check_vector(key)?;
        gate.check_vector(target)?;

        let d = self.dim;
        let norm_sq: f64 = key.iter().map(|&k| f64::from(k) * f64::from(k)).sum();
        let scale = self.lr / ((norm_sq as f32) + 1e-6);
        let mut err = vec![0.0f32; d];
        let mut loss = 0.0f32;
        for i in 0..d {
            let base = i * d;
            let mut y = 0.0f32;
            for j in 0..d {
                y += self.weights[base + j] * key[j];
            }
            err[i] = target[i] - y;
            loss += err[i] * err[i];
        }
        for (i, row) in self.weights.chunks_exact_mut(d).enumerate() {
            for (j, w) in row.iter_mut().enumerate() {
                let a = self.anchor_weights[i * d + j];
                *w = *w * self.decay + scale * err[i] * key[j] - self.ewc_lambda * (*w - a);
            }
        }
        Ok(loss / d as f32)
    }

    /// `y = W * key`.
    pub fn recall(&self, key: &[f32]) -> Result<Vec<f32>, MemoryError> {
        if key.len() != self.dim {
            return Err(MemoryError::InvalidInvariant(format!(
                "expected key length {}, got {}",
                self.dim,
                key.len()
            )));
        }
        let d = self.dim;
        let mut out = vec![0.0f32; d];
        for (i, out_i) in out.iter_mut().enumerate() {
            let base = i * d;
            for (j, k) in key.iter().enumerate() {
                *out_i += self.weights[base + j] * k;
            }
        }
        Ok(out)
    }

    /// Snapshot current weights as the EWC anchor.
    pub fn consolidate_anchor(&mut self) {
        self.anchor_weights.copy_from_slice(&self.weights);
    }

    pub fn set_ewc_lambda(&mut self, ewc_lambda: f32) {
        self.ewc_lambda = ewc_lambda;
    }

    pub fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }

    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[must_use]
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }

    /// Restores fast weights from a snapshot slice after validating length and finiteness.
    pub fn restore_weights(&mut self, weights: &[f32]) -> Result<(), MemoryError> {
        if weights.len() != self.weights.len() {
            return Err(MemoryError::InvalidInvariant(format!(
                "expected {} fast weights, got {}",
                self.weights.len(),
                weights.len()
            )));
        }
        if weights.iter().any(|w| !w.is_finite()) {
            return Err(MemoryError::InvalidInvariant(
                "fast weights must be finite".into(),
            ));
        }
        self.weights.copy_from_slice(weights);
        Ok(())
    }
}

/// Replays stored episodes during an offline "sleep" phase.
#[derive(Debug, Default, Clone, Copy)]
pub struct SleepConsolidator;

impl SleepConsolidator {
    /// Replays episodes, stopping as soon as `preempt` is observed set.
    /// Returns the number of episodes applied.
    pub fn consolidate_episodes(
        &self,
        memory: &mut FastWeightMemory,
        episodes: &[(Vec<f32>, Vec<f32>)],
        gate: &InvariantGate,
        preempt: &std::sync::atomic::AtomicBool,
    ) -> Result<usize, MemoryError> {
        use std::sync::atomic::Ordering;
        let mut applied = 0usize;
        for (key, target) in episodes {
            if preempt.load(Ordering::Acquire) {
                return Ok(applied);
            }
            memory.update_ttt(key, target, gate)?;
            applied += 1;
        }
        if !preempt.load(Ordering::Acquire) {
            memory.consolidate_anchor();
        }
        Ok(applied)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    fn mse(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>() / a.len() as f32
    }

    #[test]
    fn ttt_learns_multiple_pairs_over_10k_ticks() {
        let mut mem = FastWeightMemory::new(4, 0.5, 1.0, 0.0).unwrap();
        let gate = InvariantGate::new(100.0);
        let pairs = vec![
            (vec![1.0, 0.0, 0.5, 0.0], vec![0.5, -0.5, 0.0, 1.0]),
            (vec![0.0, 1.0, 0.0, 0.5], vec![0.25, 0.0, 1.0, -1.0]),
        ];
        let mut last = 0.0f32;
        for tick in 0..10_000usize {
            let (k, t) = &pairs[tick % pairs.len()];
            last = mem.update_ttt(k, t, &gate).unwrap();
        }
        assert!(last < 1e-3, "final loss too large: {last}");
        for (k, t) in &pairs {
            let err = mse(&mem.recall(k).unwrap(), t);
            assert!(err < 1e-3, "recall mse {err} too large");
        }
    }

    #[test]
    fn anchor_bounds_forgetting_of_old_pair() {
        let mut mem = FastWeightMemory::new(4, 0.2, 1.0, 0.0).unwrap();
        let gate = InvariantGate::new(100.0);
        let a_key = vec![1.0, 1.0, 0.0, 0.0];
        let a_tgt = vec![1.0, 0.0, 0.0, 0.0];
        for _ in 0..2_000 {
            mem.update_ttt(&a_key, &a_tgt, &gate).unwrap();
        }
        let before = mse(&mem.recall(&a_key).unwrap(), &a_tgt);
        assert!(before < 1e-4, "failed to learn anchor pair: {before}");

        mem.consolidate_anchor();
        mem.set_ewc_lambda(0.9);
        mem.set_lr(0.05);
        let anchor = mem.weights().to_vec();
        let b_key = vec![1.0, 0.0, 0.0, 0.0];
        let b_tgt = vec![0.0, 1.0, 0.0, 0.0];
        for _ in 0..2_000 {
            mem.update_ttt(&b_key, &b_tgt, &gate).unwrap();
        }
        let drift = mem
            .weights()
            .iter()
            .zip(&anchor)
            .map(|(w, a)| (w - a).abs())
            .fold(0.0f32, f32::max);
        assert!(drift <= 0.1, "anchor drift {drift} exceeded bound");
        let after = mse(&mem.recall(&a_key).unwrap(), &a_tgt);
        assert!(after < 0.05, "forgetting bound violated: {after}");
    }

    #[test]
    fn sleep_consolidation_respects_preemption() {
        let mut mem = FastWeightMemory::new(2, 0.5, 1.0, 0.0).unwrap();
        let gate = InvariantGate::new(100.0);
        let episodes = vec![(vec![1.0, 0.0], vec![1.0, 0.0]); 64];

        let preempt = AtomicBool::new(true);
        let applied = SleepConsolidator
            .consolidate_episodes(&mut mem, &episodes, &gate, &preempt)
            .unwrap();
        assert_eq!(applied, 0);
        assert!(mem.weights().iter().all(|w| *w == 0.0));

        preempt.store(false, Ordering::Release);
        let applied = SleepConsolidator
            .consolidate_episodes(&mut mem, &episodes, &gate, &preempt)
            .unwrap();
        assert_eq!(applied, 64);
        assert!(mem.weights().iter().any(|w| *w != 0.0));
    }

    #[test]
    fn wal_mmap_store_recovery_roundtrip() {
        let mut path = std::env::temp_dir();
        path.push(format!("vveslin-wal-{}.log", std::process::id()));
        let _ = std::fs::remove_file(&path);
        {
            let mut store = WalMmapStore::open(&path, 1 << 16).unwrap();
            store.append(b"alpha").unwrap();
            store.append(b"beta").unwrap();
            store.flush().unwrap();
            assert!(store.write_offset() > 0);
            assert!(store.record_count() >= 2);
        }
        let store = WalMmapStore::open(&path, 1 << 16).unwrap();
        let records = store.recover_valid_records();
        assert_eq!(records.len(), 2);
        assert_eq!(store.record_count(), 2);
        assert!(store.next_seq() >= 2);
        assert!(store.write_offset() > 0);
        let _ = std::fs::remove_file(&path);
    }
}
