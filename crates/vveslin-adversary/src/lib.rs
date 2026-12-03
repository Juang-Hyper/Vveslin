#![forbid(unsafe_code)]
//! 3rd Lobe: Internal Red-Team Adversary (`vveslin-adversary`).
//!
//! Acts as an adversarial critic inside the Tri-Hemisphere Core:
//! * Detects hidden constraint flaws and high-risk plans (anti-sycophancy).
//! * Requires every objection to carry a concrete counter-example slot in
//!   `ExchangePool` (ungrounded objections are rejected).
//! * Bounds debate rounds by `urgency` (anti-paralysis).
//! * Applies false-alarm calibration penalties when objecting to valid proofs.
//! * Logs debate steps to `FlightRecorder` for bit-exact replay.

use std::fmt;
use std::sync::Arc;

use vveslin_exchange::{ExchangeError, ExchangePool, SlotId};
use vveslin_recorder::{EventKind, FlightRecorder};

/// Slot kind tag emitted when the adversary files a counter-example objection.
pub const ADVERSARY_OBJECTION_KIND: u16 = 0x0003;

/// Errors returned by the red-team adversary lobe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AdversaryError {
    Exchange(ExchangeError),
    EmptyPlan,
    MissingCounterExample,
}

impl fmt::Display for AdversaryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AdversaryError::Exchange(e) => write!(f, "exchange error: {e}"),
            AdversaryError::EmptyPlan => f.write_str("plan cannot be empty"),
            AdversaryError::MissingCounterExample => {
                f.write_str("objection rejected: missing concrete counter-example")
            }
        }
    }
}

impl std::error::Error for AdversaryError {}

impl From<ExchangeError> for AdversaryError {
    fn from(value: ExchangeError) -> Self {
        AdversaryError::Exchange(value)
    }
}

/// A proposed plan or reasoning trace submitted to the adversary for review.
#[derive(Debug, Clone)]
pub struct CandidatePlan {
    pub plan_id: u64,
    pub steps: Vec<i64>,
    pub risk_score: f32,
    pub hidden_constraint_limit: i64,
}

/// Formal objection raised by the adversary, always backed by an ExchangePool slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Objection {
    pub step_index: usize,
    pub violating_value: i64,
    pub counter_example_slot: SlotId,
    pub reason: String,
}

/// Outcome of a bounded internal red-team debate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DebateOutcome {
    Approved {
        rounds_used: usize,
    },
    Objected {
        rounds_used: usize,
        objection: Objection,
    },
}

/// Internal red-team critic with urgency bounds and false-alarm calibration.
#[derive(Debug, Clone)]
pub struct RedTeamLobe {
    lobe_id: u32,
    suspicion_weight: f32,
    false_alarms: u32,
}

impl RedTeamLobe {
    /// Builds a red-team lobe with default neutral suspicion calibration.
    #[must_use]
    pub fn new(lobe_id: u32) -> Self {
        Self {
            lobe_id,
            suspicion_weight: 0.75,
            false_alarms: 0,
        }
    }

    /// Current suspicion calibration weight in `[0.1, 1.0]`.
    #[must_use]
    pub fn suspicion_weight(&self) -> f32 {
        self.suspicion_weight
    }

    /// Maximum debate rounds permitted under `urgency` (`[0.0, 1.0]`).
    ///
    /// Guarantees anti-paralysis: high urgency clamps debate to 1 round.
    #[must_use]
    pub fn max_rounds_for_urgency(urgency: f32) -> usize {
        let u = urgency.clamp(0.0, 1.0);
        if u >= 0.85 {
            1
        } else if u >= 0.5 {
            2
        } else {
            4
        }
    }

    /// Records a false-alarm verdict (the core proof was valid after all),
    /// lowering `suspicion_weight` so over-paranoid rejections decay.
    pub fn record_false_alarm(&mut self) {
        self.false_alarms = self.false_alarms.saturating_add(1);
        self.suspicion_weight = (self.suspicion_weight * 0.75).max(0.1);
    }

    /// Records a confirmed flaw catch, gently reinforcing vigilance.
    pub fn record_confirmed_catch(&mut self) {
        self.suspicion_weight = (self.suspicion_weight + 0.05).min(1.0);
    }

    /// Validates an externally constructed objection; refuses any objection
    /// whose counter-example slot does not exist or has empty payload.
    pub fn validate_objection(
        pool: &ExchangePool,
        objection: &Objection,
    ) -> Result<(), AdversaryError> {
        let slot = pool
            .read(objection.counter_example_slot)
            .map_err(|_| AdversaryError::MissingCounterExample)?;
        if slot.kind != ADVERSARY_OBJECTION_KIND || slot.payload.is_empty() {
            return Err(AdversaryError::MissingCounterExample);
        }
        Ok(())
    }

    /// Runs an urgency-bounded adversarial audit over `plan`, logging each round
    /// into `recorder` and publishing a concrete Counter-Example Slot if flawed.
    pub fn critique_plan(
        &mut self,
        pool: &ExchangePool,
        recorder: &mut FlightRecorder,
        tick: u64,
        plan: &CandidatePlan,
        urgency: f32,
    ) -> Result<DebateOutcome, AdversaryError> {
        if plan.steps.is_empty() {
            return Err(AdversaryError::EmptyPlan);
        }
        let max_rounds = Self::max_rounds_for_urgency(urgency);
        for round in 0..max_rounds {
            // Check 1: hidden constraint violation (e.g. step exceeds safety envelope).
            if let Some((idx, &val)) = plan
                .steps
                .iter()
                .enumerate()
                .find(|&(_, &v)| v > plan.hidden_constraint_limit || v < 0)
            {
                let mut payload = Vec::with_capacity(24);
                payload.extend_from_slice(&plan.plan_id.to_le_bytes());
                payload.extend_from_slice(&(idx as u64).to_le_bytes());
                payload.extend_from_slice(&val.to_le_bytes());
                let ticket = pool.begin_write(self.lobe_id, ADVERSARY_OBJECTION_KIND, 1.0)?;
                let slot_id = pool.publish(ticket, Arc::from(payload.into_boxed_slice()))?;

                recorder.record(
                    tick + round as u64,
                    self.lobe_id,
                    EventKind::CounterExample,
                    slot_id.0,
                    plan.plan_id ^ (idx as u64),
                    u64::from((val as f32).to_bits()),
                );

                return Ok(DebateOutcome::Objected {
                    rounds_used: round + 1,
                    objection: Objection {
                        step_index: idx,
                        violating_value: val,
                        counter_example_slot: slot_id,
                        reason: format!(
                            "step {idx} value {val} violates limit [0, {}]",
                            plan.hidden_constraint_limit
                        ),
                    },
                });
            }

            // Check 2: anti-sycophancy audit on high-risk plans even when steps look locally bounded.
            let weighted_risk = plan.risk_score * self.suspicion_weight;
            if weighted_risk >= 0.45 && plan.risk_score >= 0.7 {
                let mut payload = Vec::with_capacity(20);
                payload.extend_from_slice(&plan.plan_id.to_le_bytes());
                payload.extend_from_slice(&plan.risk_score.to_le_bytes());
                payload.extend_from_slice(&(round as u64).to_le_bytes());
                let ticket =
                    pool.begin_write(self.lobe_id, ADVERSARY_OBJECTION_KIND, plan.risk_score)?;
                let slot_id = pool.publish(ticket, Arc::from(payload.into_boxed_slice()))?;

                recorder.record(
                    tick + round as u64,
                    self.lobe_id,
                    EventKind::CounterExample,
                    slot_id.0,
                    plan.plan_id,
                    u64::from(plan.risk_score.to_bits()),
                );

                return Ok(DebateOutcome::Objected {
                    rounds_used: round + 1,
                    objection: Objection {
                        step_index: 0,
                        violating_value: plan.steps[0],
                        counter_example_slot: slot_id,
                        reason: format!(
                            "anti-sycophancy block: high risk_score={:.3}",
                            plan.risk_score
                        ),
                    },
                });
            }

            // Clean round recorded deterministically.
            recorder.record(
                tick + round as u64,
                self.lobe_id,
                EventKind::SlotPublished,
                plan.plan_id,
                (round as u64).wrapping_add(1),
                u64::from(plan.risk_score.to_bits()),
            );
        }

        Ok(DebateOutcome::Approved {
            rounds_used: max_rounds,
        })
    }
}
