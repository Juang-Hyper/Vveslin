#![forbid(unsafe_code)]
//! Experimental Sandbox Bridge (`vveslin-bridge`).
//!
//! Isolates experimental kernels, tool actuators, and Frontier Labs behind:
//! * A sealed 6-state lifecycle FSM ([`SandboxState`]) with zero ghost states.
//! * Circuit breaker, panic containment (`catch_unwind`), hard latency
//!   cutoffs, poisoned-payload (`NaN`/oversized) rejection, and Shadow->Canary
//!   promotion gates.

use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::{Duration, Instant};

pub mod labs;
pub use labs::{ActiveInferenceEfeLab, CounterfactualDreamingLab, FractalSubBrainLab, LabVerdict};

/// Sealed lifecycle state machine for sandboxed subsystems (zero ghost states).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SandboxState {
    Uninit,
    Active,
    Degraded,
    Quarantined,
    HalfOpenProbe,
    SleepConsolidating,
}

/// Transition triggers for [`SandboxState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BridgeEvent {
    Initialize,
    SoftDegrade,
    TripBreaker,
    BeginProbe,
    ProbeSucceeded,
    ProbeFailed,
    BeginSleep,
    WakeFromSleep,
    RecoverToActive,
}

/// Errors returned by [`SandboxBridge`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BridgeError {
    InvalidTransition {
        from: SandboxState,
        event: BridgeEvent,
    },
    Quarantined,
    PanicContained(String),
    TimeoutExceeded {
        elapsed_us: u64,
        limit_us: u64,
    },
    PoisonedPayload(&'static str),
    PromotionRejected(&'static str),
}

impl fmt::Display for BridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BridgeError::InvalidTransition { from, event } => {
                write!(f, "invalid bridge transition: {from:?} + {event:?}")
            }
            BridgeError::Quarantined => f.write_str("sandbox bridge is quarantined"),
            BridgeError::PanicContained(msg) => write!(f, "contained panic: {msg}"),
            BridgeError::TimeoutExceeded {
                elapsed_us,
                limit_us,
            } => write!(f, "sandbox timeout: {elapsed_us}us > {limit_us}us"),
            BridgeError::PoisonedPayload(reason) => write!(f, "poisoned payload: {reason}"),
            BridgeError::PromotionRejected(reason) => write!(f, "promotion rejected: {reason}"),
        }
    }
}

impl std::error::Error for BridgeError {}

impl SandboxState {
    /// Total deterministic transition function. Invalid transitions return `Err`
    /// without mutating state (zero ghost states).
    pub fn step(self, event: BridgeEvent) -> Result<Self, BridgeError> {
        use BridgeEvent::*;
        use SandboxState::*;
        let next = match (self, event) {
            (Uninit, Initialize) => Active,
            (Active, SoftDegrade) => Degraded,
            (Active | Degraded | HalfOpenProbe, TripBreaker) => Quarantined,
            (Degraded, RecoverToActive) => Active,
            (Quarantined, BeginProbe) => HalfOpenProbe,
            (HalfOpenProbe, ProbeSucceeded) => Active,
            (HalfOpenProbe, ProbeFailed) => Quarantined,
            (Active | Degraded, BeginSleep) => SleepConsolidating,
            (SleepConsolidating, WakeFromSleep) => Active,
            _ => {
                return Err(BridgeError::InvalidTransition { from: self, event });
            }
        };
        Ok(next)
    }
}

/// Promotion tier for experimental modules.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeploymentTier {
    Shadow,
    Canary,
    Production,
}

/// Empirical benchmark gate required to advance from Shadow to Canary.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShadowEvaluation {
    pub baseline_accuracy: f32,
    pub shadow_accuracy: f32,
    pub baseline_p99_us: u64,
    pub shadow_p99_us: u64,
    pub failures: u32,
}

/// Circuit-breaker configuration and sandbox enforcement bridge.
#[derive(Debug, Clone)]
pub struct SandboxBridge {
    state: SandboxState,
    failure_count: u32,
    failure_threshold: u32,
    max_payload_bytes: usize,
    timeout_limit: Duration,
    tier: DeploymentTier,
}

impl SandboxBridge {
    /// Creates an uninitialized bridge with explicit breaker and payload limits.
    #[must_use]
    pub fn new(failure_threshold: u32, max_payload_bytes: usize, timeout_limit: Duration) -> Self {
        Self {
            state: SandboxState::Uninit,
            failure_count: 0,
            failure_threshold: failure_threshold.max(1),
            max_payload_bytes: max_payload_bytes.max(64),
            timeout_limit,
            tier: DeploymentTier::Shadow,
        }
    }

    #[must_use]
    pub fn state(&self) -> SandboxState {
        self.state
    }

    #[must_use]
    pub fn tier(&self) -> DeploymentTier {
        self.tier
    }

    #[must_use]
    pub fn failure_count(&self) -> u32 {
        self.failure_count
    }

    /// Applies an explicit FSM transition.
    pub fn transition(&mut self, event: BridgeEvent) -> Result<SandboxState, BridgeError> {
        let next = self.state.step(event)?;
        self.state = next;
        if next == SandboxState::Active {
            self.failure_count = 0;
        }
        Ok(next)
    }

    /// Validates an external/experimental float vector against NaN/Inf/size poisoning.
    pub fn sanitize_f32_payload(&mut self, payload: &[f32]) -> Result<(), BridgeError> {
        if payload.len() * 4 > self.max_payload_bytes {
            self.record_failure();
            return Err(BridgeError::PoisonedPayload("payload exceeds byte cap"));
        }
        if payload.iter().any(|v| !v.is_finite()) {
            self.record_failure();
            return Err(BridgeError::PoisonedPayload(
                "payload contains NaN or infinity",
            ));
        }
        Ok(())
    }

    fn record_failure(&mut self) {
        self.failure_count = self.failure_count.saturating_add(1);
        match self.state {
            SandboxState::HalfOpenProbe => {
                let _ = self.transition(BridgeEvent::ProbeFailed);
            }
            SandboxState::Active if self.failure_count >= self.failure_threshold => {
                let _ = self.transition(BridgeEvent::TripBreaker);
            }
            SandboxState::Active => {
                let _ = self.transition(BridgeEvent::SoftDegrade);
            }
            SandboxState::Degraded if self.failure_count >= self.failure_threshold => {
                let _ = self.transition(BridgeEvent::TripBreaker);
            }
            _ => {}
        }
    }

    /// Executes `op` inside a panic-contained, timeout-guarded sandbox boundary.
    pub fn execute_guarded<T, F>(&mut self, op: F) -> Result<T, BridgeError>
    where
        F: FnOnce() -> T,
    {
        if self.state == SandboxState::Quarantined || self.state == SandboxState::Uninit {
            return Err(BridgeError::Quarantined);
        }
        let started = Instant::now();
        let outcome = catch_unwind(AssertUnwindSafe(op));
        let elapsed = started.elapsed();

        match outcome {
            Err(_) => {
                self.record_failure();
                Err(BridgeError::PanicContained(
                    "sandboxed closure panicked".to_string(),
                ))
            }
            Ok(val) => {
                if elapsed > self.timeout_limit {
                    self.record_failure();
                    return Err(BridgeError::TimeoutExceeded {
                        elapsed_us: elapsed.as_micros() as u64,
                        limit_us: self.timeout_limit.as_micros() as u64,
                    });
                }
                if self.state == SandboxState::HalfOpenProbe {
                    let _ = self.transition(BridgeEvent::ProbeSucceeded);
                } else if self.state == SandboxState::Degraded {
                    let _ = self.transition(BridgeEvent::RecoverToActive);
                } else {
                    self.failure_count = 0;
                }
                Ok(val)
            }
        }
    }

    /// Shadow-to-Canary promotion gate requiring zero failures, non-regressing
    /// accuracy, and bounded tail latency.
    pub fn promote_shadow_to_canary(&mut self, eval: ShadowEvaluation) -> Result<(), BridgeError> {
        if self.state == SandboxState::Quarantined {
            return Err(BridgeError::Quarantined);
        }
        if eval.failures > 0 {
            return Err(BridgeError::PromotionRejected("non-zero shadow failures"));
        }
        if !eval.shadow_accuracy.is_finite()
            || !eval.baseline_accuracy.is_finite()
            || eval.shadow_accuracy < eval.baseline_accuracy
        {
            return Err(BridgeError::PromotionRejected(
                "shadow accuracy regressed below baseline",
            ));
        }
        if eval.shadow_p99_us > eval.baseline_p99_us.saturating_mul(115) / 100 {
            return Err(BridgeError::PromotionRejected(
                "shadow p99 latency exceeded +15% ceiling",
            ));
        }
        if self.tier == DeploymentTier::Shadow {
            self.tier = DeploymentTier::Canary;
        }
        Ok(())
    }
}
