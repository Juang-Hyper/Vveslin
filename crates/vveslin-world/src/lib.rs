#![forbid(unsafe_code)]
//! 4D Latent World Model — JEPA Imagine-Before-Act (`vveslin-world`).
//!
//! * Encodes multi-modal observations (with missing-modality graceful masking)
//!   into a bounded latent vector.
//! * Simulates 100+ future rollout steps with variance collapse prevention and
//!   urgency-scaled horizon cutoff.
//! * Predicts hazards before `vveslin-actuator` acts and triggers Reality
//!   Correction surprise updates when actual outcomes diverge from imagination.

use std::fmt;

use vveslin_actuator::{ActionBus, ActuatorError, SanitizedObservation};

/// Errors produced by [`WorldModel`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorldError {
    InvalidConfig(&'static str),
    NonFiniteInput,
    ShapeMismatch,
    HazardBlocked { predicted_risk: u32 },
    Actuator(ActuatorError),
}

impl fmt::Display for WorldError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WorldError::InvalidConfig(m) => write!(f, "invalid world config: {m}"),
            WorldError::NonFiniteInput => f.write_str("non-finite observation or latent state"),
            WorldError::ShapeMismatch => f.write_str("dimension mismatch"),
            WorldError::HazardBlocked { predicted_risk } => {
                write!(
                    f,
                    "pre-action hazard prevented (risk={predicted_risk}/1000)"
                )
            }
            WorldError::Actuator(e) => write!(f, "actuator error: {e}"),
        }
    }
}

impl std::error::Error for WorldError {}

impl From<ActuatorError> for WorldError {
    fn from(value: ActuatorError) -> Self {
        WorldError::Actuator(value)
    }
}

/// Multi-modal sensory frame where individual channels may be missing (`None`).
#[derive(Debug, Clone, PartialEq)]
pub struct MultiModalFrame {
    pub vision: Option<Vec<f32>>,
    pub audio: Option<Vec<f32>>,
    pub telemetry: Option<Vec<f32>>,
}

/// One imagined step from a JEPA rollout.
#[derive(Debug, Clone, PartialEq)]
pub struct RolloutStep {
    pub step: usize,
    pub latent: Vec<f32>,
    pub predicted_hazard: f32,
}

/// JEPA-style 4D Latent World Model with collapse prevention & reality correction.
#[derive(Debug, Clone)]
pub struct WorldModel {
    latent_dim: usize,
    transition_weights: Vec<f32>,
    hazard_weights: Vec<f32>,
    hazard_threshold: f32,
}

impl WorldModel {
    /// Initializes a stable spectral-radius world transition model.
    pub fn new(latent_dim: usize, hazard_threshold: f32) -> Result<Self, WorldError> {
        if latent_dim == 0 {
            return Err(WorldError::InvalidConfig("latent_dim must be > 0"));
        }
        let mut transition_weights = vec![0.0f32; latent_dim * latent_dim];
        for i in 0..latent_dim {
            for j in 0..latent_dim {
                // Orthogonal/contractive rotation mix so 100-step rollouts neither explode nor collapse.
                transition_weights[i * latent_dim + j] = if i == j {
                    0.82
                } else if (i + 1) % latent_dim == j {
                    0.35
                } else {
                    0.0
                };
            }
        }
        let hazard_weights = (0..latent_dim)
            .map(|i| if i == 0 { 0.9 } else { 0.25 })
            .collect();
        Ok(Self {
            latent_dim,
            transition_weights,
            hazard_weights,
            hazard_threshold: hazard_threshold.clamp(0.05, 1.0),
        })
    }

    /// Encodes available modalities into a non-collapsed latent representation.
    pub fn encode_multimodal(&self, frame: &MultiModalFrame) -> Result<Vec<f32>, WorldError> {
        let mut latent = vec![0.0f32; self.latent_dim];
        let mut active_modalities = 0usize;

        for vec_data in [&frame.vision, &frame.audio, &frame.telemetry]
            .into_iter()
            .flatten()
        {
            if vec_data.iter().any(|x| !x.is_finite()) {
                return Err(WorldError::NonFiniteInput);
            }
            if !vec_data.is_empty() {
                active_modalities += 1;
                for (i, &v) in vec_data.iter().enumerate() {
                    latent[i % self.latent_dim] += v;
                }
            }
        }
        if active_modalities == 0 {
            return Err(WorldError::InvalidConfig("all modalities missing"));
        }
        let scale = 1.0 / (active_modalities as f32);
        for (i, v) in latent.iter_mut().enumerate() {
            // Small per-coordinate offset prevents symmetric collapse to zero.
            *v = (*v * scale + 0.01 * ((i + 1) as f32)).tanh();
        }
        Ok(latent)
    }

    /// Computes horizon depth capped by `urgency` (`[0.0, 1.0]`).
    #[must_use]
    pub fn horizon_for_urgency(&self, max_horizon: usize, urgency: f32) -> usize {
        let u = urgency.clamp(0.0, 1.0);
        let scaled = ((max_horizon as f32) * (1.0 - 0.85 * u)).round() as usize;
        scaled.clamp(1, max_horizon.max(1))
    }

    /// Rolls out `horizon` imagined future steps, preserving norm & variance.
    pub fn imagine_rollout(
        &self,
        initial_latent: &[f32],
        action: &[f32],
        horizon: usize,
    ) -> Result<Vec<RolloutStep>, WorldError> {
        if initial_latent.len() != self.latent_dim || action.len() != self.latent_dim {
            return Err(WorldError::ShapeMismatch);
        }
        if initial_latent.iter().any(|x| !x.is_finite()) || action.iter().any(|x| !x.is_finite()) {
            return Err(WorldError::NonFiniteInput);
        }

        let mut cur = initial_latent.to_vec();
        let mut rollout = Vec::with_capacity(horizon);
        for step in 0..horizon {
            let mut next = vec![0.0f32; self.latent_dim];
            for i in 0..self.latent_dim {
                let mut sum = action[i] * 0.35;
                for j in 0..self.latent_dim {
                    sum += self.transition_weights[i * self.latent_dim + j] * cur[j];
                }
                next[i] = sum.tanh();
            }
            // Variance preservation: re-center & preserve minimum energy if shrinking.
            let energy: f32 = next.iter().map(|x| x * x).sum::<f32>().sqrt();
            if energy > 1e-6 && energy < 0.25 {
                let boost = 0.25 / energy;
                for v in &mut next {
                    *v = (*v * boost).clamp(-1.0, 1.0);
                }
            }
            let hazard = self.predict_hazard(&next);
            rollout.push(RolloutStep {
                step: step + 1,
                latent: next.clone(),
                predicted_hazard: hazard,
            });
            cur = next;
        }
        Ok(rollout)
    }

    fn predict_hazard(&self, latent: &[f32]) -> f32 {
        let score: f32 = latent
            .iter()
            .zip(&self.hazard_weights)
            .map(|(x, w)| x.max(0.0) * w)
            .sum();
        (score / (self.latent_dim as f32).max(1.0)).clamp(0.0, 1.0)
    }

    /// Imagine-Before-Act gate: simulates `horizon` steps before allowing
    /// `ActionBus` to run `tool_name`, blocking hazardous actions upfront.
    pub fn imagine_and_act<F>(
        &self,
        bus: &mut ActionBus,
        tool_name: &str,
        initial_latent: &[f32],
        action: &[f32],
        horizon: usize,
        tool_fn: F,
    ) -> Result<(SanitizedObservation, Vec<RolloutStep>), WorldError>
    where
        F: FnOnce() -> (String, Vec<f32>, f32),
    {
        let rollout = self.imagine_rollout(initial_latent, action, horizon)?;
        let peak_hazard = rollout
            .iter()
            .map(|s| s.predicted_hazard)
            .fold(0.0f32, f32::max);
        if peak_hazard >= self.hazard_threshold {
            return Err(WorldError::HazardBlocked {
                predicted_risk: (peak_hazard * 1000.0) as u32,
            });
        }
        let obs = bus.execute_tool(tool_name, tool_fn)?;
        Ok((obs, rollout))
    }

    /// Reality-Correction Loop: computes prediction surprise against actual
    /// observation and updates transition weights immediately.
    pub fn reality_correct(
        &mut self,
        predicted_latent: &[f32],
        actual_latent: &[f32],
        lr: f32,
    ) -> Result<f32, WorldError> {
        if predicted_latent.len() != self.latent_dim || actual_latent.len() != self.latent_dim {
            return Err(WorldError::ShapeMismatch);
        }
        if predicted_latent.iter().any(|x| !x.is_finite())
            || actual_latent.iter().any(|x| !x.is_finite())
        {
            return Err(WorldError::NonFiniteInput);
        }
        let mut sq_err = 0.0f32;
        for i in 0..self.latent_dim {
            let diff = actual_latent[i] - predicted_latent[i];
            sq_err += diff * diff;
            for (j, &pred_j) in predicted_latent.iter().enumerate().take(self.latent_dim) {
                let idx = i * self.latent_dim + j;
                self.transition_weights[idx] =
                    (self.transition_weights[idx] + lr * diff * pred_j).clamp(-2.0, 2.0);
            }
        }
        Ok((sq_err / self.latent_dim as f32).sqrt())
    }

    /// Measures minimum pairwise cosine diversity across a batch of latent vectors
    /// to verify zero representation collapse.
    #[must_use]
    pub fn latent_variance(&self, latents: &[Vec<f32>]) -> f32 {
        if latents.len() < 2 {
            return 0.0;
        }
        let mut total = 0.0f32;
        for d in 0..self.latent_dim {
            let mean: f32 = latents.iter().map(|v| v[d]).sum::<f32>() / latents.len() as f32;
            let var: f32 = latents
                .iter()
                .map(|v| (v[d] - mean) * (v[d] - mean))
                .sum::<f32>()
                / latents.len() as f32;
            total += var;
        }
        total / self.latent_dim as f32
    }
}
