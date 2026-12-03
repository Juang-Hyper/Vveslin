//! Quarantined Frontier Labs with automatic empirical Kill Switches:
//! * Active Inference EFE (`15%` latency overhead kill switch)
//! * Counterfactual Dreaming (`2%` hold-out forgetting kill switch)
//! * Fractal Sub-Brains (`30%` overhead kill switch)

use crate::{BridgeEvent, SandboxBridge, SandboxState};

/// Outcome of evaluating a frontier lab step against its kill switch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LabVerdict {
    Active,
    TrippedKillSwitch,
}

/// Active Inference Expected Free Energy (EFE) lab with a 15% latency kill switch.
#[derive(Debug, Clone)]
pub struct ActiveInferenceEfeLab {
    bridge: SandboxBridge,
    max_latency_overhead_ratio: f32,
}

impl ActiveInferenceEfeLab {
    #[must_use]
    pub fn new(timeout_limit: std::time::Duration) -> Self {
        let mut bridge = SandboxBridge::new(1, 4096, timeout_limit);
        let _ = bridge.transition(BridgeEvent::Initialize);
        Self {
            bridge,
            max_latency_overhead_ratio: 0.15,
        }
    }

    #[must_use]
    pub fn state(&self) -> SandboxState {
        self.bridge.state()
    }

    /// Evaluates EFE policy latency against baseline; trips kill switch if >15% slower.
    pub fn evaluate_ab(&mut self, baseline_us: u64, efe_us: u64) -> LabVerdict {
        if self.bridge.state() == SandboxState::Quarantined {
            return LabVerdict::TrippedKillSwitch;
        }
        let base = baseline_us.max(1) as f32;
        let overhead = (efe_us as f32 - base) / base;
        if overhead > self.max_latency_overhead_ratio {
            let _ = self.bridge.transition(BridgeEvent::TripBreaker);
            return LabVerdict::TrippedKillSwitch;
        }
        LabVerdict::Active
    }
}

/// Counterfactual Dreaming lab with a 2% hold-out forgetting kill switch.
#[derive(Debug, Clone)]
pub struct CounterfactualDreamingLab {
    bridge: SandboxBridge,
    max_forgetting_drop: f32,
}

impl CounterfactualDreamingLab {
    #[must_use]
    pub fn new(timeout_limit: std::time::Duration) -> Self {
        let mut bridge = SandboxBridge::new(1, 4096, timeout_limit);
        let _ = bridge.transition(BridgeEvent::Initialize);
        Self {
            bridge,
            max_forgetting_drop: 0.02,
        }
    }

    #[must_use]
    pub fn state(&self) -> SandboxState {
        self.bridge.state()
    }

    /// Evaluates hold-out retention; trips kill switch if accuracy drops > 2%.
    pub fn evaluate_holdout(&mut self, pre_dream_acc: f32, post_dream_acc: f32) -> LabVerdict {
        if self.bridge.state() == SandboxState::Quarantined {
            return LabVerdict::TrippedKillSwitch;
        }
        if !pre_dream_acc.is_finite()
            || !post_dream_acc.is_finite()
            || (pre_dream_acc - post_dream_acc) > self.max_forgetting_drop
        {
            let _ = self.bridge.transition(BridgeEvent::TripBreaker);
            return LabVerdict::TrippedKillSwitch;
        }
        LabVerdict::Active
    }
}

/// Fractal 2-layer Sub-Brains lab with a 30% compute/memory overhead kill switch.
#[derive(Debug, Clone)]
pub struct FractalSubBrainLab {
    bridge: SandboxBridge,
    max_overhead_ratio: f32,
}

impl FractalSubBrainLab {
    #[must_use]
    pub fn new(timeout_limit: std::time::Duration) -> Self {
        let mut bridge = SandboxBridge::new(1, 4096, timeout_limit);
        let _ = bridge.transition(BridgeEvent::Initialize);
        Self {
            bridge,
            max_overhead_ratio: 0.30,
        }
    }

    #[must_use]
    pub fn state(&self) -> SandboxState {
        self.bridge.state()
    }

    /// Evaluates 2-layer sub-brain delegation cost; trips kill switch if >30% overhead.
    pub fn evaluate_overhead(&mut self, flat_cost: u64, fractal_cost: u64) -> LabVerdict {
        if self.bridge.state() == SandboxState::Quarantined {
            return LabVerdict::TrippedKillSwitch;
        }
        let base = flat_cost.max(1) as f32;
        let overhead = (fractal_cost as f32 - base) / base;
        if overhead > self.max_overhead_ratio {
            let _ = self.bridge.transition(BridgeEvent::TripBreaker);
            return LabVerdict::TrippedKillSwitch;
        }
        LabVerdict::Active
    }
}
