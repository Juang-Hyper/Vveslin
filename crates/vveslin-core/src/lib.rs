#![forbid(unsafe_code)]
//! Master Brain OS Runtime (`vveslin-core`).
//!
//! Integrates the cognitive workspace:
//! * Shared Zero-Copy Exchange Pool (`vveslin-exchange`) + Epoch Recycler
//! * 4-Tier Surprise-LRU & Fast-Weight TTT (`vveslin-cache`, `vveslin-memory`)
//! * Tri-Hemisphere Verification: Neural Drafter + Symbolic Bloom/Verifier +
//!   Causal `do(X)` + Red-Team Adversary
//! * C3/HTN Goal Stack + 5-Axis Affective ECE + Sparse Liquid Experts
//! * Dynamic GPU/SIMD Compute + E-Graph Fusion + Sandbox Bridge & Actuator
//! * Out-of-Band Heartbeat Watchdog + Bit-Exact Flight Recorder + `.vveslin` Snapshots

use std::fmt;
use std::path::Path;
use std::time::{Duration, Instant};

use vveslin_actuator::ActionBus;
use vveslin_adversary::{CandidatePlan, DebateOutcome, RedTeamLobe};
use vveslin_affect::AffectEngine;
use vveslin_autograd::Tape;
use vveslin_bridge::{BridgeEvent, SandboxBridge};
use vveslin_c3::GoalStack;
use vveslin_cache::{
    CentralSurpriseCache, DEFAULT_ALPHA, DEFAULT_BETA, DEFAULT_LAMBDA, LocalLobeCache,
};
use vveslin_causal::CausalDag;
use vveslin_compiler::{ActivationKind, EGraphOptimizer, KernelGraph};
use vveslin_exchange::{ExchangeError, ExchangePool, SlotId, VerificationProof};
use vveslin_experts::SparseRouter;
use vveslin_gpu::GpuComputeBackend;
use vveslin_heartbeat::{HeartbeatBus, LobeHealthState, LobePulse, WatchdogThresholds};
use vveslin_memory::{FastWeightMemory, InvariantGate, MemoryError};
use vveslin_neural::NeuralDrafter;
use vveslin_noodle::{NoodleMesh, NoodleMessage, SLOT_BYTES};
use vveslin_recorder::{EventKind, FlightRecorder};
use vveslin_snapshot::{BrainSnapshot, LoraAdapter, SnapshotError, apply_lora_view};
use vveslin_symbolic::{ConstraintRule, SymbolicVerifier, VerifyVerdict, hash_sequence};
use vveslin_tensor::Tensor;

const LOBE_CORE: u32 = 1;
const LOBE_SYMBOLIC: u32 = 2;

/// Errors returned by [`BrainRuntime`].
#[derive(Debug)]
pub enum CoreError {
    InvalidConfig(&'static str),
    NonFiniteInput,
    ShapeMismatch,
    Exchange(ExchangeError),
    Memory(MemoryError),
    Snapshot(SnapshotError),
    Internal(String),
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CoreError::InvalidConfig(m) => write!(f, "invalid brain config: {m}"),
            CoreError::NonFiniteInput => f.write_str("input vector contains NaN or infinity"),
            CoreError::ShapeMismatch => f.write_str("input dimension mismatch"),
            CoreError::Exchange(e) => write!(f, "exchange error: {e}"),
            CoreError::Memory(e) => write!(f, "memory error: {e}"),
            CoreError::Snapshot(e) => write!(f, "snapshot error: {e}"),
            CoreError::Internal(m) => write!(f, "internal runtime error: {m}"),
        }
    }
}

impl std::error::Error for CoreError {}

impl From<ExchangeError> for CoreError {
    fn from(value: ExchangeError) -> Self {
        CoreError::Exchange(value)
    }
}

impl From<MemoryError> for CoreError {
    fn from(value: MemoryError) -> Self {
        CoreError::Memory(value)
    }
}

impl From<SnapshotError> for CoreError {
    fn from(value: SnapshotError) -> Self {
        CoreError::Snapshot(value)
    }
}

/// Summary of one full cognitive tick.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrainTickReport {
    pub tick: u64,
    pub slot_id: u64,
    pub replay_digest: u64,
    pub confidence: f32,
    pub surprise: f32,
    pub verified: bool,
    pub used_fast_path: bool,
    pub rollback_count: u16,
    pub active_experts: u32,
}

/// Out-of-band telemetry snapshot for C-ABI / Python inspection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrainTelemetry {
    pub tick: u64,
    pub epoch: u64,
    pub free_slots: usize,
    pub total_slots: usize,
    pub recorder_len: usize,
    pub replay_digest: u64,
    pub ece: f32,
    pub cortisol_caution: f32,
    pub urgency: f32,
    pub gpu_driver_detected: bool,
    pub healthy: bool,
}

/// Master Brain OS Runtime coordinating all subsystems.
pub struct BrainRuntime {
    dim: usize,
    tick: u64,
    base_weights: Vec<f32>,
    bias: Vec<f32>,
    pool: ExchangePool,
    central_cache: CentralSurpriseCache,
    local_cache: LocalLobeCache,
    fast_memory: FastWeightMemory,
    invariant_gate: InvariantGate,
    noodle: NoodleMesh,
    affect: AffectEngine,
    goals: GoalStack,
    drafter: NeuralDrafter,
    symbolic: SymbolicVerifier,
    causal: CausalDag,
    adversary: RedTeamLobe,
    experts: SparseRouter,
    gpu: GpuComputeBackend,
    bridge: SandboxBridge,
    actuator: ActionBus,
    heartbeat: HeartbeatBus,
    recorder: FlightRecorder,
    loras: Vec<LoraAdapter>,
    last_slot_id: Option<SlotId>,
}

impl BrainRuntime {
    /// Boots a complete `v0.0.0` Brain OS runtime with deterministic initialization.
    pub fn new(dim: usize, pool_capacity: usize) -> Result<Self, CoreError> {
        if dim == 0 {
            return Err(CoreError::InvalidConfig("dim must be > 0"));
        }
        if pool_capacity == 0 || !pool_capacity.is_multiple_of(64) {
            return Err(CoreError::InvalidConfig(
                "pool_capacity must be a non-zero multiple of 64",
            ));
        }

        let mut base_weights = vec![0.0f32; dim * dim];
        let mut bias = vec![0.0f32; dim];
        for (i, b_slot) in bias.iter_mut().enumerate() {
            for j in 0..dim {
                let idx = i * dim + j;
                base_weights[idx] = if i == j {
                    0.5
                } else {
                    ((idx as f32 * 0.17).sin()) * 0.2
                };
            }
            *b_slot = 0.05 * ((i as f32) + 1.0) / (dim as f32);
        }

        let pool = ExchangePool::new(pool_capacity)?;
        let central_cache =
            CentralSurpriseCache::new(64, DEFAULT_ALPHA, DEFAULT_BETA, DEFAULT_LAMBDA)
                .map_err(|e| CoreError::Internal(e.to_string()))?;
        let local_cache =
            LocalLobeCache::new(16).map_err(|e| CoreError::Internal(e.to_string()))?;
        let fast_memory = FastWeightMemory::new(dim, 0.25, 0.99, 0.05)?;
        let invariant_gate = InvariantGate::new(64.0);

        let mut noodle = NoodleMesh::new();
        noodle.register_terminal(LOBE_CORE);
        noodle.register_terminal(LOBE_SYMBOLIC);
        noodle
            .connect(LOBE_CORE, LOBE_SYMBOLIC, 64, 64 * SLOT_BYTES)
            .map_err(|e| CoreError::Internal(e.to_string()))?;

        let affect = AffectEngine::default();
        let goals = GoalStack::new();
        let drafter = NeuralDrafter::new(dim, &base_weights, &bias)
            .map_err(|e| CoreError::Internal(e.to_string()))?;
        let symbolic = SymbolicVerifier::new(vec![ConstraintRule::MaxTokenValue(u32::MAX)]);
        let mut causal = CausalDag::new();
        let _ = causal.add_node("stimulus", 0.0);
        let _ = causal.add_node("response", 0.0);
        let _ = causal.add_edge("stimulus", "response", 1.0);

        let adversary = RedTeamLobe::new(3);
        let mut experts =
            SparseRouter::new(dim, 2, 0.1).map_err(|e| CoreError::Internal(e.to_string()))?;
        for eid in 0..4u32 {
            let mut sig = vec![0.1f32; dim];
            sig[eid as usize % dim] = 0.8;
            let w = vec![0.25f32; dim];
            experts
                .register_active_expert(eid, sig, w)
                .map_err(|e| CoreError::Internal(e.to_string()))?;
        }

        let gpu = GpuComputeBackend::probe_and_init();
        let mut bridge = SandboxBridge::new(3, 4096, Duration::from_millis(50));
        let _ = bridge.transition(BridgeEvent::Initialize);
        let actuator = ActionBus::new(Duration::from_millis(50), 1024);
        let heartbeat = HeartbeatBus::new(WatchdogThresholds::default());
        let recorder = FlightRecorder::new(1024);

        Ok(Self {
            dim,
            tick: 0,
            base_weights,
            bias,
            pool,
            central_cache,
            local_cache,
            fast_memory,
            invariant_gate,
            noodle,
            affect,
            goals,
            drafter,
            symbolic,
            causal,
            adversary,
            experts,
            gpu,
            bridge,
            actuator,
            heartbeat,
            recorder,
            loras: Vec::new(),
            last_slot_id: None,
        })
    }

    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[must_use]
    pub fn tick(&self) -> u64 {
        self.tick
    }

    /// Adds and decomposes a 5-layer C3 goal mission. Returns root goal ID.
    pub fn add_mission(&mut self, mission: &str, priority: u32) -> Result<u64, CoreError> {
        let ids = self
            .goals
            .decompose_5_layers(mission, priority)
            .map_err(|e| CoreError::Internal(e.to_string()))?;
        Ok(ids[0])
    }

    /// Hot-swaps an additive LoRA adapter without mutating base weights.
    pub fn attach_lora(&mut self, lora: LoraAdapter) -> Result<Vec<f32>, CoreError> {
        let view = apply_lora_view(&self.base_weights, &lora)?;
        self.loras.push(lora);
        Ok(view)
    }

    /// Executes one full Tri-Hemisphere cognitive tick on `input`.
    pub fn step_tick(
        &mut self,
        input: &[f32],
        grounded: bool,
    ) -> Result<BrainTickReport, CoreError> {
        if input.len() != self.dim {
            return Err(CoreError::ShapeMismatch);
        }
        if input.iter().any(|x| !x.is_finite()) {
            return Err(CoreError::NonFiniteInput);
        }
        self.invariant_gate.check_vector(input)?;

        let started = Instant::now();
        self.tick = self.tick.saturating_add(1);
        let cur_tick = self.tick;

        // Retire previous slot safely after advancing epoch.
        self.pool.advance_epoch();
        if let Some(prev) = self.last_slot_id.take() {
            let _ = self.pool.retire(prev);
            let _ = self.pool.reclaim_retired();
        }

        // Compute input signature key & check Bloom + Central Surprise-LRU fast path.
        let quant_tokens: Vec<u32> = input
            .iter()
            .map(|&v| ((v.clamp(-10.0, 10.0) + 10.0) * 100.0) as u32)
            .collect();
        let key = hash_sequence(&quant_tokens);
        let low_caution =
            self.affect.modulators().cortisol_caution < 0.65 && self.affect.ece() < 0.25;
        let cache_hit = grounded
            && self.symbolic.bloom_may_contain(key)
            && self.central_cache.get(key, cur_tick).is_some()
            && low_caution;

        // Exercise E-Graph fusion & GPU/SIMD compute path on input.
        let mut graph = KernelGraph::new();
        let a_id = graph.add_input(1, self.dim);
        let b_id = graph.add_input(self.dim, self.dim);
        let bias_id = graph.add_input(1, self.dim);
        let mm = graph
            .add_matmul(a_id, b_id)
            .map_err(|e| CoreError::Internal(e.to_string()))?;
        let ab = graph
            .add_bias(mm, bias_id)
            .map_err(|e| CoreError::Internal(e.to_string()))?;
        let act = graph
            .add_activation(ab, ActivationKind::Tanh)
            .map_err(|e| CoreError::Internal(e.to_string()))?;
        let plan = EGraphOptimizer::optimize(&graph, act)
            .map_err(|e| CoreError::Internal(e.to_string()))?;
        let fused_out = plan
            .execute(&[input])
            .map_err(|e| CoreError::Internal(e.to_string()))?;

        // GPU/SIMD dot product check for surprise gradient via Autograd tape.
        let _gpu_dot = self
            .gpu
            .dot_f32(input, &fused_out.f32_values)
            .map_err(|e| CoreError::Internal(e.to_string()))?;
        let mut tape = Tape::new();
        let tv_in = tape
            .input(
                Tensor::from_vec(input.to_vec(), vec![1, self.dim])
                    .map_err(|e| CoreError::Internal(e.to_string()))?,
            )
            .map_err(|e| CoreError::Internal(e.to_string()))?;
        let tv_tgt = tape
            .input(
                Tensor::from_vec(fused_out.f32_values.clone(), vec![1, self.dim])
                    .map_err(|e| CoreError::Internal(e.to_string()))?,
            )
            .map_err(|e| CoreError::Internal(e.to_string()))?;
        let loss = tape
            .mse_loss(tv_in, tv_tgt)
            .map_err(|e| CoreError::Internal(e.to_string()))?;
        let grads = tape
            .backward(loss)
            .map_err(|e| CoreError::Internal(e.to_string()))?;
        let surprise = grads.surprise(tv_in).unwrap_or(0.0).min(10.0);

        // Route sparse experts (Top-K).
        let route_decision = self
            .experts
            .route(input, cur_tick)
            .map_err(|e| CoreError::Internal(e.to_string()))?;

        // Right Hemisphere: speculative draft (4..=6 steps) into ExchangePool.
        let step_budget = self.affect.anytime_step_budget(6).clamp(4, 6);
        let mut draft = self
            .drafter
            .draft_into_pool(&self.pool, LOBE_CORE, input, step_budget)
            .map_err(|e| CoreError::Internal(e.to_string()))?;
        let mut draft_tokens: Vec<u32> = draft.steps.iter().map(|s| s.token_id).collect();
        let mut rollback_count = 0u16;

        // Left Hemisphere: symbolic verification + partial rollback retry if needed.
        let mut sym_verdict = self.symbolic.verify_steps(&draft_tokens, grounded);
        if let VerifyVerdict::Rejected { step_index, .. } = sym_verdict {
            rollback_count = 1;
            let redrafted = self
                .drafter
                .redraft_from_step(input, step_index, 1, step_budget)
                .map_err(|e| CoreError::Internal(e.to_string()))?;
            draft.steps = redrafted;
            draft_tokens = draft.steps.iter().map(|s| s.token_id).collect();
            sym_verdict = self.symbolic.verify_steps(&draft_tokens, grounded);
        }

        // 3rd Lobe: Red-Team critique bounded by urgency.
        let raw_conf = draft.steps.iter().map(|s| s.confidence).sum::<f32>()
            / (draft.steps.len().max(1) as f32);
        let adj_conf = self.affect.effective_confidence(raw_conf);
        let plan_steps: Vec<i64> = draft_tokens.iter().map(|&t| i64::from(t % 50)).collect();
        let candidate = CandidatePlan {
            plan_id: cur_tick,
            steps: plan_steps,
            risk_score: if grounded { 0.15 } else { 0.85 },
            hidden_constraint_limit: 100,
        };
        let urgency = self.affect.modulators().norepinephrine_urgency;
        let debate = self
            .adversary
            .critique_plan(
                &self.pool,
                &mut self.recorder,
                cur_tick,
                &candidate,
                urgency,
            )
            .map_err(|e| CoreError::Internal(e.to_string()))?;

        let verified = matches!(sym_verdict, VerifyVerdict::Verified { .. })
            && matches!(debate, DebateOutcome::Approved { .. })
            && self.causal.has_causal_path("stimulus", "response");

        let slot_id = draft.slot_id.unwrap_or_else(|| SlotId::new(0, 0));
        if verified {
            let proof = VerificationProof {
                symbolic_ok: true,
                causal_ok: true,
                adversary_ok: true,
                invariant_ok: true,
            };
            let _ = self.pool.promote_verified(slot_id, proof);
            self.symbolic.register_known_pattern(key);
            let route_bytes: Vec<u8> = route_decision
                .output
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            let _ = self
                .central_cache
                .insert_or_update(key, &route_bytes, surprise, cur_tick);
            let _ = self.local_cache.insert_with_promotion(
                key,
                route_bytes,
                surprise,
                cur_tick,
                &mut self.central_cache,
                0.5,
            );
            self.central_cache.decay_step(0.99);
            let _ = self
                .fast_memory
                .update_ttt(input, &fused_out.f32_values, &self.invariant_gate);
        } else {
            let _ = self.pool.quarantine(slot_id);
        }

        // Send Noodle notification and record Heartbeat + FlightRecorder.
        let mut msg = NoodleMessage::new(LOBE_CORE, LOBE_SYMBOLIC, 4).with_seq(cur_tick);
        msg.payload_hash = key;
        let _ = self.noodle.send(LOBE_CORE, LOBE_SYMBOLIC, msg);
        let _ = self.noodle.recv(LOBE_CORE, LOBE_SYMBOLIC);

        self.affect.record_outcome(adj_conf, verified);
        self.last_slot_id = Some(slot_id);

        let elapsed_us = started.elapsed().as_micros() as u64;
        self.heartbeat.advance_tick(cur_tick);
        self.heartbeat.record_pulse(
            LOBE_CORE,
            LobePulse {
                latency_us: elapsed_us,
                queue_depth: 0,
                error_rate: if verified { 0.0 } else { 0.02 },
                surprise_level: surprise.min(2.5),
                memory_bytes: (self.dim * self.dim * 4) as u64,
                last_tick: cur_tick,
            },
        );

        let kind = if verified {
            EventKind::SlotPromoted
        } else {
            EventKind::DraftRejected
        };
        self.recorder.record(
            cur_tick,
            LOBE_CORE,
            kind,
            slot_id.0,
            key,
            u64::from(surprise.to_bits()),
        );

        let replay_digest = self.recorder.replay_digest();
        Ok(BrainTickReport {
            tick: cur_tick,
            slot_id: slot_id.0,
            replay_digest,
            confidence: adj_conf,
            surprise,
            verified,
            used_fast_path: cache_hit,
            rollback_count,
            active_experts: self.experts.active_count() as u32,
        })
    }

    /// Returns a consistent out-of-band telemetry snapshot.
    #[must_use]
    pub fn telemetry(&self) -> BrainTelemetry {
        let mods = self.affect.modulators();
        let healthy = matches!(
            self.heartbeat.diagnose_lobe(LOBE_CORE),
            None | Some((LobeHealthState::Healthy, _))
        );
        BrainTelemetry {
            tick: self.tick,
            epoch: self.pool.current_epoch(),
            free_slots: self.pool.free_count(),
            total_slots: self.pool.capacity(),
            recorder_len: self.recorder.len(),
            replay_digest: self.recorder.replay_digest(),
            ece: self.affect.ece(),
            cortisol_caution: mods.cortisol_caution,
            urgency: mods.norepinephrine_urgency,
            gpu_driver_detected: self.gpu.driver_detected(),
            healthy,
        }
    }

    #[must_use]
    pub fn replay_digest(&self) -> u64 {
        self.recorder.replay_digest()
    }

    #[must_use]
    pub fn bridge_state(&self) -> vveslin_bridge::SandboxState {
        self.bridge.state()
    }

    #[must_use]
    pub fn actuator_receipt_count(&self) -> usize {
        self.actuator.receipts().len()
    }

    /// Saves the brain's base weights, fast weights, tick/epoch, and LoRAs to `.vveslin`.
    pub fn save_snapshot(&self, path: &Path) -> Result<(), CoreError> {
        let mut snap = BrainSnapshot::new(self.tick, self.pool.current_epoch());
        snap.base_weights = self.base_weights.clone();
        snap.fast_weights = self.fast_memory.weights().to_vec();
        snap.loras = self.loras.clone();
        snap.save_to_path(path)?;
        Ok(())
    }

    /// Loads a `.vveslin` snapshot from `path` and restores runtime weights and tick.
    pub fn load_snapshot(&mut self, path: &Path) -> Result<(), CoreError> {
        let snap = BrainSnapshot::load_from_path(path)?;
        if snap.base_weights.len() != self.dim * self.dim
            || snap.fast_weights.len() != self.dim * self.dim
        {
            return Err(CoreError::ShapeMismatch);
        }
        let restored_drafter = NeuralDrafter::new(self.dim, &snap.base_weights, &self.bias)
            .map_err(|e| CoreError::Internal(e.to_string()))?;
        self.fast_memory.restore_weights(&snap.fast_weights)?;
        self.tick = snap.tick;
        self.base_weights = snap.base_weights;
        self.drafter = restored_drafter;
        self.loras = snap.loras;
        self.last_slot_id = None;
        self.heartbeat.advance_tick(self.tick);
        Ok(())
    }
}
