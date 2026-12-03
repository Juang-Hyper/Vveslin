#![forbid(unsafe_code)]
//! Sandboxed Tool & Sensor Action Bus (`vveslin-actuator`).
//!
//! Enforces capability allowlists, per-tool quotas, execution timeouts via
//! `vveslin-bridge`, malformed observation sanitization, closed-loop learning
//! feedback, and 100% immutable action audit receipts.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::time::Duration;

use vveslin_bridge::{BridgeError, BridgeEvent, SandboxBridge};

/// Errors produced by [`ActionBus`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ActuatorError {
    CapabilityDenied(String),
    QuotaExceeded(String),
    MalformedObservation(&'static str),
    Bridge(BridgeError),
}

impl fmt::Display for ActuatorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ActuatorError::CapabilityDenied(t) => write!(f, "tool not in allowlist: {t}"),
            ActuatorError::QuotaExceeded(t) => write!(f, "tool quota exceeded: {t}"),
            ActuatorError::MalformedObservation(r) => write!(f, "malformed observation: {r}"),
            ActuatorError::Bridge(e) => write!(f, "bridge error: {e}"),
        }
    }
}

impl std::error::Error for ActuatorError {}

impl From<BridgeError> for ActuatorError {
    fn from(value: BridgeError) -> Self {
        ActuatorError::Bridge(value)
    }
}

/// Immutable audit receipt emitted for every attempted action.
#[derive(Debug, Clone, PartialEq)]
pub struct ActionReceipt {
    pub sequence: u64,
    pub tool_name: String,
    pub succeeded: bool,
    pub reward_delta: f32,
    pub error_detail: Option<String>,
}

/// Clean, validated sensor/tool observation returned to the brain.
#[derive(Debug, Clone, PartialEq)]
pub struct SanitizedObservation {
    pub tool_name: String,
    pub summary: String,
    pub signal: Vec<f32>,
}

/// Sandboxed tool & sensor bus with capability allowlist, quotas, and closed-loop state.
#[derive(Debug)]
pub struct ActionBus {
    bridge: SandboxBridge,
    allowlist: BTreeSet<String>,
    quotas: BTreeMap<String, u32>,
    used: BTreeMap<String, u32>,
    receipts: Vec<ActionReceipt>,
    policy_bias: f32,
    max_obs_bytes: usize,
}

impl ActionBus {
    /// Creates an active action bus with explicit timeout and observation cap.
    #[must_use]
    pub fn new(timeout_limit: Duration, max_obs_bytes: usize) -> Self {
        let mut bridge = SandboxBridge::new(3, max_obs_bytes, timeout_limit);
        let _ = bridge.transition(BridgeEvent::Initialize);
        Self {
            bridge,
            allowlist: BTreeSet::new(),
            quotas: BTreeMap::new(),
            used: BTreeMap::new(),
            receipts: Vec::new(),
            policy_bias: 0.0,
            max_obs_bytes: max_obs_bytes.max(64),
        }
    }

    /// Authorizes `tool_name` with a hard call quota.
    pub fn allow_tool(&mut self, tool_name: &str, max_calls: u32) {
        self.allowlist.insert(tool_name.to_string());
        self.quotas.insert(tool_name.to_string(), max_calls);
    }

    #[must_use]
    pub fn receipts(&self) -> &[ActionReceipt] {
        &self.receipts
    }

    #[must_use]
    pub fn policy_bias(&self) -> f32 {
        self.policy_bias
    }

    /// Sanitizes raw text + telemetry vector coming back from an external tool/sensor.
    pub fn sanitize_observation(
        &mut self,
        tool_name: &str,
        raw_text: &str,
        signal: &[f32],
    ) -> Result<SanitizedObservation, ActuatorError> {
        if raw_text.len() > self.max_obs_bytes {
            return Err(ActuatorError::MalformedObservation(
                "observation text exceeds max bytes",
            ));
        }
        if raw_text
            .bytes()
            .any(|b| b < 0x20 && b != b'\n' && b != b'\t')
        {
            return Err(ActuatorError::MalformedObservation(
                "control characters in observation",
            ));
        }
        if signal.iter().any(|x| !x.is_finite()) {
            return Err(ActuatorError::MalformedObservation(
                "non-finite sensor reading",
            ));
        }
        Ok(SanitizedObservation {
            tool_name: tool_name.to_string(),
            summary: raw_text.to_string(),
            signal: signal.to_vec(),
        })
    }

    /// Executes `tool_fn` inside the sandboxed bus, updates closed-loop policy
    /// bias from the returned reward signal, and always records an audit receipt.
    pub fn execute_tool<F>(
        &mut self,
        tool_name: &str,
        tool_fn: F,
    ) -> Result<SanitizedObservation, ActuatorError>
    where
        F: FnOnce() -> (String, Vec<f32>, f32),
    {
        let seq = self.receipts.len() as u64;
        if !self.allowlist.contains(tool_name) {
            let err = ActuatorError::CapabilityDenied(tool_name.to_string());
            self.receipts.push(ActionReceipt {
                sequence: seq,
                tool_name: tool_name.to_string(),
                succeeded: false,
                reward_delta: 0.0,
                error_detail: Some(err.to_string()),
            });
            return Err(err);
        }

        let quota = self.quotas.get(tool_name).copied().unwrap_or(0);
        let count = self.used.get(tool_name).copied().unwrap_or(0);
        if count >= quota {
            let err = ActuatorError::QuotaExceeded(tool_name.to_string());
            self.receipts.push(ActionReceipt {
                sequence: seq,
                tool_name: tool_name.to_string(),
                succeeded: false,
                reward_delta: 0.0,
                error_detail: Some(err.to_string()),
            });
            return Err(err);
        }
        self.used.insert(tool_name.to_string(), count + 1);

        let result = self.bridge.execute_guarded(tool_fn);
        match result {
            Err(bridge_err) => {
                let err = ActuatorError::Bridge(bridge_err);
                self.receipts.push(ActionReceipt {
                    sequence: seq,
                    tool_name: tool_name.to_string(),
                    succeeded: false,
                    reward_delta: 0.0,
                    error_detail: Some(err.to_string()),
                });
                Err(err)
            }
            Ok((raw_text, signal, reward)) => {
                match self.sanitize_observation(tool_name, &raw_text, &signal) {
                    Ok(obs) => {
                        let safe_reward = if reward.is_finite() {
                            reward.clamp(-1.0, 1.0)
                        } else {
                            0.0
                        };
                        self.policy_bias += 0.1 * safe_reward;
                        self.receipts.push(ActionReceipt {
                            sequence: seq,
                            tool_name: tool_name.to_string(),
                            succeeded: true,
                            reward_delta: safe_reward,
                            error_detail: None,
                        });
                        Ok(obs)
                    }
                    Err(err) => {
                        self.receipts.push(ActionReceipt {
                            sequence: seq,
                            tool_name: tool_name.to_string(),
                            succeeded: false,
                            reward_delta: 0.0,
                            error_detail: Some(err.to_string()),
                        });
                        Err(err)
                    }
                }
            }
        }
    }
}
