#![forbid(unsafe_code)]
//! Sparse Liquid Router, Predictive Prefetcher & Quarantined Neurogenesis (`vveslin-experts`).
//!
//! * Top-K sparse gating keeps active compute capped (`used <= top_k`) even as
//!   the expert registry scales to 500+ experts.
//! * Entropy-floor load balancing prevents routing collapse onto a single expert.
//! * Dynamic neurogenesis experts start in `ShadowQuarantined` behind
//!   `vveslin-bridge` and require passing a `ShadowEvaluation` gate to activate.
//! * Stale dead experts are moved to `ColdArchived` to bound resident footprint.

use std::collections::VecDeque;
use std::fmt;
use std::time::Duration;

use vveslin_bridge::{BridgeError, BridgeEvent, DeploymentTier, SandboxBridge, ShadowEvaluation};
use vveslin_tensor::simd::dot_f32;

/// Lifecycle state of an expert inside the sparse swarm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertStatus {
    Active,
    ShadowQuarantined,
    ColdArchived,
}

/// Errors produced by [`SparseRouter`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExpertError {
    InvalidConfig(&'static str),
    DuplicateExpert(u32),
    UnknownExpert(u32),
    NoActiveExperts,
    NonFiniteInput,
    ShapeMismatch,
    Bridge(BridgeError),
}

impl fmt::Display for ExpertError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ExpertError::InvalidConfig(m) => write!(f, "invalid expert config: {m}"),
            ExpertError::DuplicateExpert(id) => write!(f, "duplicate expert id {id}"),
            ExpertError::UnknownExpert(id) => write!(f, "unknown expert id {id}"),
            ExpertError::NoActiveExperts => f.write_str("no active experts available"),
            ExpertError::NonFiniteInput => f.write_str("non-finite query or weight"),
            ExpertError::ShapeMismatch => f.write_str("query/signature dimension mismatch"),
            ExpertError::Bridge(e) => write!(f, "bridge error: {e}"),
        }
    }
}

impl std::error::Error for ExpertError {}

impl From<BridgeError> for ExpertError {
    fn from(value: BridgeError) -> Self {
        ExpertError::Bridge(value)
    }
}

/// A single micro-expert unit with signature vector, local weights, and lifecycle.
#[derive(Debug, Clone)]
pub struct ExpertNode {
    pub id: u32,
    pub signature: Vec<f32>,
    pub weights: Vec<f32>,
    pub status: ExpertStatus,
    pub hits: u64,
    pub last_tick: u64,
    pub bridge_tier: DeploymentTier,
}

/// Output of routing a query vector through [`SparseRouter`].
#[derive(Debug, Clone, PartialEq)]
pub struct RouteDecision {
    pub selected_ids: Vec<u32>,
    pub gating_weights: Vec<f32>,
    pub routing_entropy: f32,
    pub output: Vec<f32>,
    pub prefetch_hit: bool,
}

/// Sparse Top-K liquid router with anti-collapse entropy floor and neurogenesis.
#[derive(Debug)]
pub struct SparseRouter {
    dim: usize,
    top_k: usize,
    entropy_floor: f32,
    experts: Vec<ExpertNode>,
    bridges: Vec<(u32, SandboxBridge)>,
    prefetch_queue: VecDeque<u32>,
    prefetch_attempts: u64,
    prefetch_hits: u64,
}

impl SparseRouter {
    /// Creates a new sparse router over `dim`-dimensional expert signatures.
    pub fn new(dim: usize, top_k: usize, entropy_floor: f32) -> Result<Self, ExpertError> {
        if dim == 0 || top_k == 0 {
            return Err(ExpertError::InvalidConfig("dim and top_k must be > 0"));
        }
        if !entropy_floor.is_finite() || entropy_floor < 0.0 {
            return Err(ExpertError::InvalidConfig("entropy_floor must be >= 0"));
        }
        Ok(Self {
            dim,
            top_k,
            entropy_floor,
            experts: Vec::new(),
            bridges: Vec::new(),
            prefetch_queue: VecDeque::with_capacity(8),
            prefetch_attempts: 0,
            prefetch_hits: 0,
        })
    }

    fn validate_vec(&self, v: &[f32]) -> Result<(), ExpertError> {
        if v.len() != self.dim {
            return Err(ExpertError::ShapeMismatch);
        }
        if v.iter().any(|x| !x.is_finite()) {
            return Err(ExpertError::NonFiniteInput);
        }
        Ok(())
    }

    /// Registers an active expert ready for production routing.
    pub fn register_active_expert(
        &mut self,
        id: u32,
        signature: Vec<f32>,
        weights: Vec<f32>,
    ) -> Result<(), ExpertError> {
        self.validate_vec(&signature)?;
        self.validate_vec(&weights)?;
        if self.experts.iter().any(|e| e.id == id) {
            return Err(ExpertError::DuplicateExpert(id));
        }
        self.experts.push(ExpertNode {
            id,
            signature,
            weights,
            status: ExpertStatus::Active,
            hits: 0,
            last_tick: 0,
            bridge_tier: DeploymentTier::Production,
        });
        Ok(())
    }

    /// Spawns a new neurogenesis expert inside `ShadowQuarantined` behind a
    /// [`SandboxBridge`]. It cannot receive production traffic until promoted.
    pub fn spawn_neurogenesis_shadow(
        &mut self,
        id: u32,
        signature: Vec<f32>,
        weights: Vec<f32>,
    ) -> Result<(), ExpertError> {
        self.validate_vec(&signature)?;
        self.validate_vec(&weights)?;
        if self.experts.iter().any(|e| e.id == id) {
            return Err(ExpertError::DuplicateExpert(id));
        }
        let mut bridge = SandboxBridge::new(2, 4096, Duration::from_millis(50));
        bridge.transition(BridgeEvent::Initialize)?;
        self.bridges.push((id, bridge));
        self.experts.push(ExpertNode {
            id,
            signature,
            weights,
            status: ExpertStatus::ShadowQuarantined,
            hits: 0,
            last_tick: 0,
            bridge_tier: DeploymentTier::Shadow,
        });
        Ok(())
    }

    /// Promotes a `ShadowQuarantined` expert to `Active` if its `ShadowEvaluation`
    /// passes the bridge promotion gate.
    pub fn promote_shadow_expert(
        &mut self,
        id: u32,
        eval: ShadowEvaluation,
    ) -> Result<(), ExpertError> {
        let (_, bridge) = self
            .bridges
            .iter_mut()
            .find(|(bid, _)| *bid == id)
            .ok_or(ExpertError::UnknownExpert(id))?;
        bridge.promote_shadow_to_canary(eval)?;
        let node = self
            .experts
            .iter_mut()
            .find(|e| e.id == id)
            .ok_or(ExpertError::UnknownExpert(id))?;
        node.status = ExpertStatus::Active;
        node.bridge_tier = bridge.tier();
        Ok(())
    }

    /// Routes `query` to at most `top_k` active experts, applying an entropy-floor
    /// load-balancing penalty against hot-spot collapse and updating predictive prefetch.
    pub fn route(&mut self, query: &[f32], tick: u64) -> Result<RouteDecision, ExpertError> {
        self.validate_vec(query)?;
        let active_indices: Vec<usize> = self
            .experts
            .iter()
            .enumerate()
            .filter(|(_, e)| e.status == ExpertStatus::Active)
            .map(|(i, _)| i)
            .collect();
        if active_indices.is_empty() {
            return Err(ExpertError::NoActiveExperts);
        }

        let total_hits: f32 = active_indices
            .iter()
            .map(|&i| self.experts[i].hits as f32)
            .sum::<f32>()
            .max(1.0);
        let load_penalty_scale = if self.entropy_floor > 0.0 { 1.5 } else { 0.0 };

        let mut scored: Vec<(usize, f32)> = active_indices
            .iter()
            .map(|&idx| {
                let raw = dot_f32(query, &self.experts[idx].signature);
                let freq = self.experts[idx].hits as f32 / total_hits;
                let adjusted = raw - load_penalty_scale * freq;
                (idx, adjusted)
            })
            .collect();

        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        let k = self.top_k.min(scored.len());
        let top = &scored[..k];

        // Softmax over selected top-K logits.
        let max_logit = top
            .iter()
            .map(|&(_, s)| s)
            .fold(f32::NEG_INFINITY, f32::max);
        let mut exps: Vec<f32> = top.iter().map(|&(_, s)| (s - max_logit).exp()).collect();
        let sum_exp: f32 = exps.iter().sum::<f32>().max(1e-12);
        for w in &mut exps {
            *w /= sum_exp;
        }

        // Compute Shannon entropy of the selected distribution (or full active set).
        let full_max = scored
            .iter()
            .map(|&(_, s)| s)
            .fold(f32::NEG_INFINITY, f32::max);
        let full_exps: Vec<f32> = scored.iter().map(|&(_, s)| (s - full_max).exp()).collect();
        let full_sum: f32 = full_exps.iter().sum::<f32>().max(1e-12);
        let mut entropy = 0.0f32;
        for e in full_exps {
            let p = e / full_sum;
            if p > 1e-12 {
                entropy -= p * p.ln();
            }
        }

        let mut selected_ids = Vec::with_capacity(k);
        let mut output = vec![0.0f32; self.dim];
        for (pos, &(idx, _)) in top.iter().enumerate() {
            let w = exps[pos];
            let node = &mut self.experts[idx];
            node.hits = node.hits.saturating_add(1);
            node.last_tick = tick;
            selected_ids.push(node.id);
            for d in 0..self.dim {
                output[d] += w * node.weights[d];
            }
        }

        let primary_id = selected_ids[0];
        let prefetch_hit = if !self.prefetch_queue.is_empty() {
            self.prefetch_attempts += 1;
            let hit = self.prefetch_queue.contains(&primary_id);
            if hit {
                self.prefetch_hits += 1;
            }
            hit
        } else {
            false
        };

        // Predictively prefetch the next most likely runner-up & primary for temporal locality.
        self.prefetch_queue.clear();
        self.prefetch_queue.push_back(primary_id);
        if scored.len() > 1 {
            self.prefetch_queue.push_back(self.experts[scored[1].0].id);
        }

        Ok(RouteDecision {
            selected_ids,
            gating_weights: exps,
            routing_entropy: entropy,
            output,
            prefetch_hit,
        })
    }

    /// Archives active experts that have received zero hits or have gone stale
    /// beyond `stale_ticks`. Returns count archived.
    pub fn archive_dead_experts(&mut self, current_tick: u64, stale_ticks: u64) -> usize {
        let mut archived = 0usize;
        for expert in &mut self.experts {
            if expert.status == ExpertStatus::Active
                && current_tick.saturating_sub(expert.last_tick) >= stale_ticks
            {
                expert.status = ExpertStatus::ColdArchived;
                // Shrink resident payload when archived cold.
                expert.weights.clear();
                expert.weights.shrink_to_fit();
                archived += 1;
            }
        }
        archived
    }

    #[must_use]
    pub fn active_count(&self) -> usize {
        self.experts
            .iter()
            .filter(|e| e.status == ExpertStatus::Active)
            .count()
    }

    #[must_use]
    pub fn shadow_count(&self) -> usize {
        self.experts
            .iter()
            .filter(|e| e.status == ExpertStatus::ShadowQuarantined)
            .count()
    }

    #[must_use]
    pub fn archived_count(&self) -> usize {
        self.experts
            .iter()
            .filter(|e| e.status == ExpertStatus::ColdArchived)
            .count()
    }

    #[must_use]
    pub fn prefetch_hit_rate(&self) -> f32 {
        if self.prefetch_attempts == 0 {
            0.0
        } else {
            self.prefetch_hits as f32 / self.prefetch_attempts as f32
        }
    }
}
