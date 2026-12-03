#![forbid(unsafe_code)]
//! Neuromodulatory affect engine.
//!
//! The engine keeps a bounded rolling window of calibration predictions
//! `(confidence, correct)` and derives five neuromodulator levels from it.
//! Everything is allocation-light, deterministic, and free of external
//! dependencies so it can run on the hot path of the scheduler.
//!
//! Key behaviours:
//! * Expected Calibration Error (ECE) over `M = 10` equal-width bins.
//! * Cortisol rises on sustained overconfidence, falls when well calibrated.
//! * Norepinephrine urgency shrinks the anytime step budget (fast cutoff).
//! * Acetylcholine curiosity scales exploration bonuses.
//! * A damped homeostatic controller that cannot oscillate `0 <-> 1`.

/// Number of calibration bins used by [`AffectEngine::ece`].
pub const ECE_BINS: usize = 10;

/// Default rolling window length for calibration predictions.
pub const DEFAULT_WINDOW: usize = 256;

/// Clamp helper: maps `NaN` to `0.0` and pins the value into `[0.0, 1.0]`.
#[inline]
fn clamp01(x: f32) -> f32 {
    if x.is_nan() { 0.0 } else { x.clamp(0.0, 1.0) }
}

/// The five neuromodulator channels, each clamped to `[0.0, 1.0]`.
///
/// The struct is a plain data carrier; use [`Neuromodulators::sanitized`] to
/// obtain a guaranteed-in-range copy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Neuromodulators {
    /// Reward / prediction-error drive.
    pub dopamine: f32,
    /// Mood stability and long-horizon patience.
    pub serotonin: f32,
    /// Time pressure; high values force fast, shallow decisions.
    pub norepinephrine_urgency: f32,
    /// Exploration drive; scales novelty bonuses.
    pub acetylcholine_curiosity: f32,
    /// Caution / risk aversion; rises under sustained overconfidence.
    pub cortisol_caution: f32,
}

impl Default for Neuromodulators {
    fn default() -> Self {
        Self {
            dopamine: 0.5,
            serotonin: 0.5,
            norepinephrine_urgency: 0.2,
            acetylcholine_curiosity: 0.5,
            cortisol_caution: 0.2,
        }
    }
}

impl Neuromodulators {
    /// Returns a copy with every channel clamped into `[0.0, 1.0]`.
    pub fn sanitized(&self) -> Self {
        Self {
            dopamine: clamp01(self.dopamine),
            serotonin: clamp01(self.serotonin),
            norepinephrine_urgency: clamp01(self.norepinephrine_urgency),
            acetylcholine_curiosity: clamp01(self.acetylcholine_curiosity),
            cortisol_caution: clamp01(self.cortisol_caution),
        }
    }

    /// True when every channel is already inside `[0.0, 1.0]`.
    pub fn is_in_range(&self) -> bool {
        let in_range = |v: f32| (0.0..=1.0).contains(&v);
        in_range(self.dopamine)
            && in_range(self.serotonin)
            && in_range(self.norepinephrine_urgency)
            && in_range(self.acetylcholine_curiosity)
            && in_range(self.cortisol_caution)
    }
}

/// One calibration observation.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Prediction {
    confidence: f32,
    correct: bool,
}

/// Rolling-window calibration tracker plus neuromodulator state.
#[derive(Debug, Clone)]
pub struct AffectEngine {
    window: Vec<Prediction>,
    /// Next write position in the ring buffer.
    cursor: usize,
    /// Number of valid entries (saturates at `window.len()`).
    filled: usize,
    /// Cached ECE, recomputed on every `record_outcome`.
    ece: f32,
    /// Smoothed accuracy of the window, used for overconfidence detection.
    accuracy: f32,
    mods: Neuromodulators,
}

impl Default for AffectEngine {
    fn default() -> Self {
        Self::new(DEFAULT_WINDOW)
    }
}

impl AffectEngine {
    /// Creates an engine with a bounded rolling window.
    ///
    /// `window_size` is clamped to at least `1` so the ring is always usable.
    pub fn new(window_size: usize) -> Self {
        let window_size = window_size.max(1);
        Self {
            window: Vec::with_capacity(window_size),
            cursor: 0,
            filled: 0,
            ece: 0.0,
            accuracy: 0.5,
            mods: Neuromodulators::default(),
        }
    }

    /// Configured window length.
    pub fn window_size(&self) -> usize {
        self.window.capacity().max(1)
    }

    /// Number of observations currently held in the window.
    pub fn len(&self) -> usize {
        self.filled
    }

    /// True when no observation has been recorded yet.
    pub fn is_empty(&self) -> bool {
        self.filled == 0
    }

    /// Current neuromodulator levels (always in range).
    pub fn modulators(&self) -> Neuromodulators {
        self.mods.sanitized()
    }

    /// Mutable access to the neuromodulators; values are re-clamped on read.
    pub fn modulators_mut(&mut self) -> &mut Neuromodulators {
        &mut self.mods
    }

    /// Mean accuracy over the rolling window (`0.5` when empty).
    pub fn accuracy(&self) -> f32 {
        self.accuracy
    }

    /// Expected Calibration Error over `M = 10` equal-width confidence bins.
    ///
    /// `ECE = sum_b (|B_b| / n) * |acc(B_b) - conf(B_b)|`
    pub fn ece(&self) -> f32 {
        self.ece
    }

    /// Recomputes ECE and mean accuracy from the live window contents.
    fn recompute(&mut self) {
        let n = self.filled;
        if n == 0 {
            self.ece = 0.0;
            self.accuracy = 0.5;
            return;
        }

        // Per-bin accumulators: count, sum(confidence), count(correct).
        let mut counts = [0usize; ECE_BINS];
        let mut conf_sum = [0.0f32; ECE_BINS];
        let mut correct_sum = [0usize; ECE_BINS];

        let mut total_correct = 0usize;
        for p in self.window.iter().take(n) {
            let conf = clamp01(p.confidence);
            // Bin index: confidence 1.0 lands in the last bin.
            let mut bin = (conf * ECE_BINS as f32) as usize;
            if bin >= ECE_BINS {
                bin = ECE_BINS - 1;
            }
            counts[bin] += 1;
            conf_sum[bin] += conf;
            if p.correct {
                correct_sum[bin] += 1;
                total_correct += 1;
            }
        }

        let inv_n = 1.0 / n as f32;
        let mut ece = 0.0f32;
        for b in 0..ECE_BINS {
            let c = counts[b];
            if c == 0 {
                continue;
            }
            let inv_c = 1.0 / c as f32;
            let acc = correct_sum[b] as f32 * inv_c;
            let conf = conf_sum[b] * inv_c;
            ece += (c as f32 * inv_n) * (acc - conf).abs();
        }

        self.ece = clamp01(ece);
        self.accuracy = total_correct as f32 * inv_n;
    }

    /// Records a prediction outcome, updating ECE and the neuromodulators.
    ///
    /// * Overconfidence (`confidence > accuracy` while `ece > 0.1`) raises
    ///   `cortisol_caution` and `norepinephrine_urgency`.
    /// * Good calibration (`ece <= 0.1`) calms cortisol and serotonin rises.
    pub fn record_outcome(&mut self, confidence: f32, correct: bool) {
        let prediction = Prediction {
            confidence: clamp01(confidence),
            correct,
        };

        let cap = self.window_size();
        if self.window.len() < cap {
            self.window.push(prediction);
        } else {
            self.window[self.cursor] = prediction;
        }
        self.cursor = (self.cursor + 1) % cap;
        if self.filled < cap {
            self.filled += 1;
        }

        self.recompute();

        // Dopamine tracks the signed prediction error of this single event.
        let signed_error = if correct {
            1.0 - prediction.confidence
        } else {
            -prediction.confidence
        };
        self.mods.dopamine = clamp01(self.mods.dopamine + 0.1 * signed_error);

        let overconfident = prediction.confidence > self.accuracy && self.ece > 0.1;
        if overconfident {
            // Sustained miscalibration: raise caution, tighten time pressure.
            let severity = clamp01(self.ece);
            self.mods.cortisol_caution = clamp01(self.mods.cortisol_caution + 0.15 * severity);
            self.mods.norepinephrine_urgency =
                clamp01(self.mods.norepinephrine_urgency + 0.1 * severity);
            self.mods.serotonin = clamp01(self.mods.serotonin - 0.05 * severity);
        } else if self.ece <= 0.1 {
            // Well calibrated: relax caution, restore patience.
            self.mods.cortisol_caution = clamp01(self.mods.cortisol_caution - 0.05);
            self.mods.serotonin = clamp01(self.mods.serotonin + 0.03);
            self.mods.norepinephrine_urgency = clamp01(self.mods.norepinephrine_urgency - 0.03);
        }

        // Curiosity drifts toward the calibration signal: surprises invite
        // exploration, but a well-calibrated model needs less of it.
        let curiosity_target = clamp01(0.5 + 0.5 * (self.ece - 0.1));
        self.mods.acetylcholine_curiosity = clamp01(
            self.mods.acetylcholine_curiosity
                + 0.1 * (curiosity_target - self.mods.acetylcholine_curiosity),
        );

        self.mods = self.mods.sanitized();
    }

    /// Anytime step budget: shrinks as `norepinephrine_urgency` rises.
    ///
    /// At zero urgency the full `max_budget` is available; at full urgency only
    /// a small floor (10% of the budget, at least 1) remains, giving a fast
    /// cutoff under time pressure.
    pub fn anytime_step_budget(&self, max_budget: usize) -> usize {
        if max_budget == 0 {
            return 0;
        }
        let urgency = clamp01(self.mods.norepinephrine_urgency);
        let floor = ((max_budget as f32) * 0.1).ceil().max(1.0) as usize;
        let floor = floor.min(max_budget);
        let scaled = (max_budget as f32) * (1.0 - urgency);
        let budget = scaled.round() as usize;
        budget.clamp(floor, max_budget)
    }

    /// Exploration bonus for a given novelty, scaled by curiosity.
    ///
    /// Returns `0.0` for non-positive novelty and never exceeds `novelty`.
    pub fn curiosity_bonus(&self, novelty: f32) -> f32 {
        if novelty.is_nan() || novelty <= 0.0 {
            return 0.0;
        }
        let novelty = clamp01(novelty);
        let curiosity = clamp01(self.mods.acetylcholine_curiosity);
        clamp01(novelty * curiosity)
    }

    /// Load-shedding decision: true when the queue is at or beyond the
    /// caution-adjusted high-water mark.
    ///
    /// High cortisol lowers the threshold (shed earlier); high serotonin
    /// raises it (absorb more before shedding).
    pub fn should_shed_load(&self, queue_depth: usize, max_queue: usize) -> bool {
        if max_queue == 0 {
            return queue_depth > 0;
        }
        let caution = clamp01(self.mods.cortisol_caution);
        let patience = clamp01(self.mods.serotonin);
        // Threshold in [0.5, 0.95] of capacity.
        let threshold_frac = (0.75 - 0.25 * caution + 0.2 * patience).clamp(0.5, 0.95);
        let threshold = (max_queue as f32 * threshold_frac).ceil() as usize;
        queue_depth >= threshold.max(1)
    }

    /// Damped homeostatic update toward the `0.5` setpoint.
    ///
    /// The stimulus is clamped to a bounded step (`HOMEOSTATIS_STEP`) and then
    /// exponentially smoothed, so the state can never jump `0 -> 1` or `1 -> 0`
    /// in a single tick and cannot oscillate.
    pub fn homeostatic_step(&mut self, stimulus: f32) {
        /// Maximum magnitude of a single homeostatic correction.
        const HOMEOSTATIS_STEP: f32 = 0.1;
        /// Exponential smoothing factor toward the setpoint.
        const SMOOTHING: f32 = 0.2;
        /// Homeostatic setpoint.
        const SETPOINT: f32 = 0.5;

        let stimulus = if stimulus.is_nan() { 0.0 } else { stimulus };
        // Bounded step: the raw stimulus can never move us more than STEP.
        let bounded = stimulus.clamp(-HOMEOSTATIS_STEP, HOMEOSTATIS_STEP);

        // Exponential smoothing toward the setpoint, perturbed by the bounded
        // stimulus. Because the correction is a convex blend, the state stays
        // strictly inside (0, 1) whenever it started there.
        let current = clamp01(self.mods.serotonin);
        let toward_setpoint = current + SMOOTHING * (SETPOINT - current);
        let next = clamp01(toward_setpoint + bounded * SMOOTHING);

        self.mods.serotonin = next;
        // Homeostasis also bleeds off urgency and caution slowly.
        self.mods.norepinephrine_urgency = clamp01(
            self.mods.norepinephrine_urgency
                + SMOOTHING * (SETPOINT - self.mods.norepinephrine_urgency) * 0.5,
        );
        self.mods.cortisol_caution = clamp01(
            self.mods.cortisol_caution + SMOOTHING * (SETPOINT - self.mods.cortisol_caution) * 0.5,
        );
        self.mods = self.mods.sanitized();
    }

    /// Confidence adjusted for measured miscalibration and caution.
    ///
    /// Overconfidence is scaled down by both the ECE and the cortisol level, so
    /// a poorly calibrated, cautious engine reports conservative confidence.
    pub fn effective_confidence(&self, raw_confidence: f32) -> f32 {
        let raw = clamp01(raw_confidence);
        let ece = clamp01(self.ece);
        let caution = clamp01(self.mods.cortisol_caution);
        // Penalty in [0, 1]: ECE dominates, caution amplifies it.
        let penalty = clamp01(ece * (0.5 + 0.5 * caution) + 0.25 * caution * ece);
        clamp01(raw * (1.0 - penalty))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modulators_are_clamped() {
        let mut engine = AffectEngine::new(16);
        engine.modulators_mut().dopamine = 5.0;
        engine.modulators_mut().serotonin = -3.0;
        engine.modulators_mut().cortisol_caution = f32::NAN;
        let m = engine.modulators();
        assert!(m.is_in_range());
        assert_eq!(m.dopamine, 1.0);
        assert_eq!(m.serotonin, 0.0);
        assert_eq!(m.cortisol_caution, 0.0);
    }

    #[test]
    fn perfect_calibration_has_near_zero_ece() {
        let mut engine = AffectEngine::new(64);
        // Confidence 0.9, 90% correct -> well calibrated.
        for i in 0..100 {
            engine.record_outcome(0.9, i % 10 != 0);
        }
        assert!(engine.ece() < 0.05, "ece = {}", engine.ece());
    }

    #[test]
    fn overconfidence_raises_ece_and_cortisol() {
        let mut engine = AffectEngine::new(64);
        let before = engine.modulators().cortisol_caution;
        for _ in 0..50 {
            engine.record_outcome(0.99, false);
        }
        assert!(engine.ece() > 0.5, "ece = {}", engine.ece());
        assert!(engine.modulators().cortisol_caution > before);
    }

    #[test]
    fn well_calibrated_calms_cortisol() {
        let mut engine = AffectEngine::new(64);
        engine.modulators_mut().cortisol_caution = 0.9;
        for i in 0..100 {
            engine.record_outcome(0.5, i % 2 == 0);
        }
        assert!(engine.ece() <= 0.1);
        assert!(engine.modulators().cortisol_caution < 0.9);
    }

    #[test]
    fn window_is_bounded() {
        let mut engine = AffectEngine::new(8);
        for _ in 0..100 {
            engine.record_outcome(0.5, true);
        }
        assert_eq!(engine.len(), 8);
    }

    #[test]
    fn urgency_shrinks_step_budget() {
        let mut engine = AffectEngine::new(8);
        engine.modulators_mut().norepinephrine_urgency = 0.0;
        let relaxed = engine.anytime_step_budget(100);
        engine.modulators_mut().norepinephrine_urgency = 1.0;
        let urgent = engine.anytime_step_budget(100);
        assert_eq!(relaxed, 100);
        assert!(urgent < relaxed);
        assert!(urgent >= 1);
        assert_eq!(engine.anytime_step_budget(0), 0);
    }

    #[test]
    fn curiosity_scales_bonus() {
        let mut engine = AffectEngine::new(8);
        engine.modulators_mut().acetylcholine_curiosity = 0.0;
        assert_eq!(engine.curiosity_bonus(0.8), 0.0);
        engine.modulators_mut().acetylcholine_curiosity = 1.0;
        assert!((engine.curiosity_bonus(0.8) - 0.8).abs() < 1e-6);
        assert_eq!(engine.curiosity_bonus(-1.0), 0.0);
    }

    #[test]
    fn load_shedding_respects_caution() {
        let mut engine = AffectEngine::new(8);
        engine.modulators_mut().cortisol_caution = 0.0;
        engine.modulators_mut().serotonin = 1.0;
        assert!(!engine.should_shed_load(50, 100));
        engine.modulators_mut().cortisol_caution = 1.0;
        engine.modulators_mut().serotonin = 0.0;
        assert!(engine.should_shed_load(50, 100));
        assert!(engine.should_shed_load(1, 0));
    }

    #[test]
    fn homeostatic_step_is_bounded_and_damped() {
        let mut engine = AffectEngine::new(8);
        engine.modulators_mut().serotonin = 0.5;
        // A huge positive stimulus must not jump to 1.0 in one tick.
        engine.homeostatic_step(1000.0);
        let after_one = engine.modulators().serotonin;
        assert!(after_one > 0.5 && after_one < 1.0, "got {after_one}");

        // Repeated alternating extremes must not oscillate 0 <-> 1.
        let mut prev = after_one;
        for i in 0..200 {
            let stimulus = if i % 2 == 0 { 1000.0 } else { -1000.0 };
            engine.homeostatic_step(stimulus);
            let now = engine.modulators().serotonin;
            assert!((now - prev).abs() <= 0.1 + 1e-6, "jump {prev} -> {now}");
            assert!(now > 0.0 && now < 1.0);
            prev = now;
        }
        // And it stays near the setpoint.
        assert!((prev - 0.5).abs() < 0.2, "drifted to {prev}");
    }

    #[test]
    fn effective_confidence_penalises_miscalibration() {
        let mut engine = AffectEngine::new(64);
        // Well calibrated: little penalty.
        for i in 0..100 {
            engine.record_outcome(0.5, i % 2 == 0);
        }
        let good = engine.effective_confidence(0.9);

        let mut bad = AffectEngine::new(64);
        for _ in 0..100 {
            bad.record_outcome(0.99, false);
        }
        let poor = bad.effective_confidence(0.9);
        assert!(poor < good, "poor {poor} should be < good {good}");
        assert!(poor >= 0.0 && good <= 1.0);
    }
}
