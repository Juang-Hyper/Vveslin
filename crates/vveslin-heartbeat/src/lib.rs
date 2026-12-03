//! Out-of-Band Heartbeat Watchdog, 6-Metric Pulse & Root-Cause Locator.
//!
//! This crate implements a watchdog that lives *outside* the main data bus. Lobes
//! publish a lightweight [`LobePulse`] on a dedicated, low-contention channel; the
//! watchdog compares each pulse against a set of [`WatchdogThresholds`] and maps
//! any violation to a concrete [`RootCause`], so a stalled or sick lobe can be
//! pinpointed without having to inspect the primary pipeline.
//!
//! Design rules:
//! * Zero `unsafe` (enforced below).
//! * Out-of-band: no coupling to the main data bus types or locks.
//! * Lock poisoning never disables the watchdog; guards recover the inner map.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

/// A single heartbeat sample emitted by one lobe.
///
/// Six independent metrics are carried so that a degraded lobe can be attributed
/// to a specific failure mode rather than just "unhealthy".
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LobePulse {
    /// Round-trip service latency in microseconds.
    pub latency_us: u64,
    /// Number of items waiting to be processed by the lobe.
    pub queue_depth: u32,
    /// Fraction of failed operations in the recent window (`0.0..=1.0`).
    pub error_rate: f32,
    /// Divergence from the lobe's expected prediction (free-energy surprise).
    pub surprise_level: f32,
    /// Resident memory attributed to the lobe, in bytes.
    pub memory_bytes: u64,
    /// Tick at which this pulse was produced.
    pub last_tick: u64,
}

/// Coarse health verdict for a lobe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LobeHealthState {
    /// All metrics within thresholds.
    Healthy,
    /// Alive but violating at least one threshold.
    Degraded,
    /// No pulse observed within the stall window.
    Stalled,
}

/// Root-cause classification produced by the locator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RootCause {
    /// No threshold violated.
    Healthy,
    /// `latency_us` exceeded its budget.
    LatencySpike,
    /// `queue_depth` exceeded its budget.
    QueueSaturation,
    /// `error_rate` exceeded its budget (or was not finite).
    ErrorBurst,
    /// `surprise_level` exceeded its budget.
    SurpriseExplosion,
    /// `memory_bytes` exceeded its budget.
    MemoryPressure,
    /// The lobe stopped ticking entirely.
    LobeStall,
}

/// Violation limits for every pulse metric.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WatchdogThresholds {
    /// Maximum acceptable latency, in microseconds.
    pub max_latency_us: u64,
    /// Maximum acceptable queue depth.
    pub max_queue_depth: u32,
    /// Maximum acceptable error rate.
    pub max_error_rate: f32,
    /// Maximum acceptable surprise level.
    pub max_surprise: f32,
    /// Maximum acceptable resident memory, in bytes.
    pub max_memory_bytes: u64,
    /// Maximum allowed gap between `current_tick` and `pulse.last_tick`.
    pub stall_tick_gap: u64,
}

impl Default for WatchdogThresholds {
    fn default() -> Self {
        Self {
            max_latency_us: 50_000,              // 50 ms
            max_queue_depth: 1_024,              // 1k pending items
            max_error_rate: 0.05,                // 5 %
            max_surprise: 3.0,                   // free-energy surprise
            max_memory_bytes: 512 * 1024 * 1024, // 512 MiB
            stall_tick_gap: 100,                 // ticks
        }
    }
}

/// Thread-safe, out-of-band heartbeat registry.
///
/// The bus owns nothing but pulse state: a `RwLock`-guarded map of lobe pulses,
/// an atomic current tick and the immutable threshold bundle. It is deliberately
/// independent from the main data bus so that watchdog reads can never contend
/// with, or be blocked by, primary traffic.
pub struct HeartbeatBus {
    pulses: RwLock<HashMap<u32, LobePulse>>,
    current_tick: AtomicU64,
    thresholds: WatchdogThresholds,
}

impl HeartbeatBus {
    /// Creates an empty bus with the supplied thresholds.
    pub fn new(thresholds: WatchdogThresholds) -> Self {
        Self {
            pulses: RwLock::new(HashMap::new()),
            current_tick: AtomicU64::new(0),
            thresholds,
        }
    }

    /// Thresholds this bus was built with.
    pub fn thresholds(&self) -> WatchdogThresholds {
        self.thresholds
    }

    /// Advances the watchdog clock. Monotonic: a lower tick is ignored so a
    /// straggling publisher can never rewind time for the watchdog.
    pub fn advance_tick(&self, tick: u64) {
        self.current_tick.fetch_max(tick, Ordering::AcqRel);
    }

    /// Current watchdog tick.
    pub fn current_tick(&self) -> u64 {
        self.current_tick.load(Ordering::Acquire)
    }

    /// Records the latest pulse for `lobe_id`, replacing any previous sample.
    pub fn record_pulse(&self, lobe_id: u32, pulse: LobePulse) {
        self.write_pulses().insert(lobe_id, pulse);
    }

    /// Latest pulse for `lobe_id`, if the lobe has ever reported.
    pub fn pulse(&self, lobe_id: u32) -> Option<LobePulse> {
        self.read_pulses().get(&lobe_id).copied()
    }

    /// Classifies `lobe_id` against the thresholds.
    ///
    /// Returns `None` for lobes that have never emitted a pulse. Check order is
    /// stall → error burst → queue saturation → latency spike → memory pressure
    /// → surprise explosion, so an outright dead lobe is never mislabelled as
    /// merely degraded.
    pub fn diagnose_lobe(&self, lobe_id: u32) -> Option<(LobeHealthState, RootCause)> {
        let pulse = self.pulse(lobe_id)?;
        Some(Self::classify(
            &pulse,
            self.current_tick(),
            &self.thresholds,
        ))
    }

    /// Ids of every known lobe whose last pulse is outside the stall window,
    /// sorted ascending for deterministic output.
    pub fn stalled_lobes(&self) -> Vec<u32> {
        let now = self.current_tick();
        let gap_limit = self.thresholds.stall_tick_gap;
        let mut stalled: Vec<u32> = self
            .read_pulses()
            .iter()
            .filter(|(_, pulse)| now.saturating_sub(pulse.last_tick) > gap_limit)
            .map(|(id, _)| *id)
            .collect();
        stalled.sort_unstable();
        stalled
    }

    /// Consistent snapshot of every known lobe, sorted by lobe id.
    pub fn snapshot_all(&self) -> Vec<(u32, LobePulse, LobeHealthState, RootCause)> {
        let now = self.current_tick();
        let thresholds = self.thresholds;
        let pulses = self.read_pulses();
        let mut snapshot: Vec<(u32, LobePulse, LobeHealthState, RootCause)> = pulses
            .iter()
            .map(|(id, pulse)| {
                let (state, cause) = Self::classify(pulse, now, &thresholds);
                (*id, *pulse, state, cause)
            })
            .collect();
        snapshot.sort_unstable_by_key(|(id, _, _, _)| *id);
        snapshot
    }

    /// Pure classification core, shared by every read path.
    fn classify(
        pulse: &LobePulse,
        current_tick: u64,
        thresholds: &WatchdogThresholds,
    ) -> (LobeHealthState, RootCause) {
        if current_tick.saturating_sub(pulse.last_tick) > thresholds.stall_tick_gap {
            return (LobeHealthState::Stalled, RootCause::LobeStall);
        }
        if !pulse.error_rate.is_finite() || pulse.error_rate > thresholds.max_error_rate {
            return (LobeHealthState::Degraded, RootCause::ErrorBurst);
        }
        if pulse.queue_depth > thresholds.max_queue_depth {
            return (LobeHealthState::Degraded, RootCause::QueueSaturation);
        }
        if pulse.latency_us > thresholds.max_latency_us {
            return (LobeHealthState::Degraded, RootCause::LatencySpike);
        }
        if pulse.memory_bytes > thresholds.max_memory_bytes {
            return (LobeHealthState::Degraded, RootCause::MemoryPressure);
        }
        if !pulse.surprise_level.is_finite() || pulse.surprise_level > thresholds.max_surprise {
            return (LobeHealthState::Degraded, RootCause::SurpriseExplosion);
        }
        (LobeHealthState::Healthy, RootCause::Healthy)
    }

    fn read_pulses(&self) -> RwLockReadGuard<'_, HashMap<u32, LobePulse>> {
        // A panicking publisher must never blind the watchdog.
        self.pulses
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn write_pulses(&self) -> RwLockWriteGuard<'_, HashMap<u32, LobePulse>> {
        self.pulses
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

impl Default for HeartbeatBus {
    fn default() -> Self {
        Self::new(WatchdogThresholds::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    const NOW: u64 = 1_000;

    /// A pulse that violates nothing at tick `NOW`.
    fn baseline() -> LobePulse {
        LobePulse {
            latency_us: 1_000,
            queue_depth: 4,
            error_rate: 0.0,
            surprise_level: 0.1,
            memory_bytes: 1_000_000,
            last_tick: NOW,
        }
    }

    fn bus() -> HeartbeatBus {
        let bus = HeartbeatBus::new(WatchdogThresholds::default());
        bus.advance_tick(NOW);
        bus
    }

    #[test]
    fn default_thresholds_are_sane() {
        let t = WatchdogThresholds::default();
        assert!(t.max_latency_us > 0);
        assert!(t.max_queue_depth > 0);
        assert!(t.max_error_rate > 0.0 && t.max_error_rate < 1.0);
        assert!(t.max_surprise > 0.0);
        assert!(t.max_memory_bytes > 0);
        assert!(t.stall_tick_gap > 0);
    }

    #[test]
    fn healthy_lobe_is_healthy() {
        let bus = bus();
        bus.record_pulse(7, baseline());
        assert_eq!(
            bus.diagnose_lobe(7),
            Some((LobeHealthState::Healthy, RootCause::Healthy))
        );
        assert!(bus.stalled_lobes().is_empty());
    }

    #[test]
    fn metrics_at_the_threshold_are_still_healthy() {
        let bus = bus();
        let t = bus.thresholds();
        bus.record_pulse(
            7,
            LobePulse {
                latency_us: t.max_latency_us,
                queue_depth: t.max_queue_depth,
                error_rate: t.max_error_rate,
                surprise_level: t.max_surprise,
                memory_bytes: t.max_memory_bytes,
                last_tick: NOW,
            },
        );
        assert_eq!(
            bus.diagnose_lobe(7),
            Some((LobeHealthState::Healthy, RootCause::Healthy))
        );
    }

    /// T9.3 — root-cause locator must reach 6/6 accuracy over the six causes.
    #[test]
    fn t9_3_classifies_all_six_root_causes() {
        let t = WatchdogThresholds::default();

        let cases: [(LobePulse, LobeHealthState, RootCause); 6] = [
            (
                LobePulse {
                    latency_us: t.max_latency_us + 1,
                    ..baseline()
                },
                LobeHealthState::Degraded,
                RootCause::LatencySpike,
            ),
            (
                LobePulse {
                    queue_depth: t.max_queue_depth + 1,
                    ..baseline()
                },
                LobeHealthState::Degraded,
                RootCause::QueueSaturation,
            ),
            (
                LobePulse {
                    error_rate: t.max_error_rate + 0.01,
                    ..baseline()
                },
                LobeHealthState::Degraded,
                RootCause::ErrorBurst,
            ),
            (
                LobePulse {
                    surprise_level: t.max_surprise + 0.5,
                    ..baseline()
                },
                LobeHealthState::Degraded,
                RootCause::SurpriseExplosion,
            ),
            (
                LobePulse {
                    memory_bytes: t.max_memory_bytes + 1,
                    ..baseline()
                },
                LobeHealthState::Degraded,
                RootCause::MemoryPressure,
            ),
            (
                LobePulse {
                    last_tick: NOW - t.stall_tick_gap - 1,
                    ..baseline()
                },
                LobeHealthState::Stalled,
                RootCause::LobeStall,
            ),
        ];

        let mut hits = 0usize;
        for (idx, (pulse, expected_state, expected_cause)) in cases.iter().enumerate() {
            let bus = bus();
            let lobe_id = idx as u32;
            bus.record_pulse(lobe_id, *pulse);
            let (state, cause) = bus.diagnose_lobe(lobe_id).expect("pulse was just recorded");
            assert_eq!(
                state, *expected_state,
                "state mismatch for {expected_cause:?}"
            );
            assert_eq!(cause, *expected_cause);
            hits += 1;
        }
        assert_eq!(hits, 6, "T9.3 requires 6/6 root-cause accuracy");
    }

    #[test]
    fn nan_error_rate_is_an_error_burst() {
        let bus = bus();
        bus.record_pulse(
            1,
            LobePulse {
                error_rate: f32::NAN,
                ..baseline()
            },
        );
        assert_eq!(
            bus.diagnose_lobe(1),
            Some((LobeHealthState::Degraded, RootCause::ErrorBurst))
        );
    }

    #[test]
    fn stall_takes_priority_over_degradation() {
        let t = WatchdogThresholds::default();
        let bus = bus();
        bus.record_pulse(
            1,
            LobePulse {
                latency_us: t.max_latency_us + 1,
                error_rate: 0.9,
                last_tick: 0,
                ..baseline()
            },
        );
        assert_eq!(
            bus.diagnose_lobe(1),
            Some((LobeHealthState::Stalled, RootCause::LobeStall))
        );
    }

    /// T9.1 — stalled-lobe detection.
    #[test]
    fn t9_1_detects_stalled_lobes() {
        let t = WatchdogThresholds::default();
        let bus = bus();
        bus.record_pulse(1, baseline()); // fresh
        bus.record_pulse(
            2,
            LobePulse {
                last_tick: NOW - t.stall_tick_gap - 1,
                ..baseline()
            },
        );
        bus.record_pulse(
            3,
            LobePulse {
                last_tick: 0,
                ..baseline()
            },
        );
        bus.record_pulse(4, baseline()); // fresh

        assert_eq!(bus.stalled_lobes(), vec![2, 3]);
        assert_eq!(
            bus.diagnose_lobe(2),
            Some((LobeHealthState::Stalled, RootCause::LobeStall))
        );
        assert_eq!(
            bus.diagnose_lobe(99),
            None,
            "unknown lobes must not be diagnosed"
        );

        let snapshot = bus.snapshot_all();
        assert_eq!(snapshot.len(), 4);
        assert_eq!(
            snapshot.iter().map(|(id, ..)| *id).collect::<Vec<_>>(),
            vec![1, 2, 3, 4]
        );
        let stalled: Vec<u32> = snapshot
            .iter()
            .filter(|(_, _, state, _)| *state == LobeHealthState::Stalled)
            .map(|(id, _, _, _)| *id)
            .collect();
        assert_eq!(stalled, vec![2, 3]);
    }

    #[test]
    fn advance_tick_is_monotonic() {
        let bus = bus();
        assert_eq!(bus.current_tick(), NOW);
        bus.advance_tick(NOW - 1);
        assert_eq!(bus.current_tick(), NOW);
        bus.advance_tick(NOW + 10);
        assert_eq!(bus.current_tick(), NOW + 10);
    }

    /// T9.2 — concurrent, out-of-band pulse recording.
    #[test]
    fn t9_2_concurrent_out_of_band_pulses() {
        const WRITERS: u32 = 8;
        const PER_WRITER: u32 = 256;

        let bus = Arc::new(HeartbeatBus::new(WatchdogThresholds::default()));
        bus.advance_tick(NOW);

        let mut handles = Vec::with_capacity(WRITERS as usize);

        // Readers run concurrently with the writers to prove the out-of-band
        // reads never observe a torn or poisoned map.
        for _ in 0..2 {
            let bus = Arc::clone(&bus);
            handles.push(std::thread::spawn(move || {
                for _ in 0..PER_WRITER {
                    for entry in bus.snapshot_all() {
                        let (_, _, _, cause) = entry;
                        assert_ne!(cause, RootCause::LobeStall);
                    }
                }
            }));
        }

        for writer in 0..WRITERS {
            let bus = Arc::clone(&bus);
            handles.push(std::thread::spawn(move || {
                for i in 0..PER_WRITER {
                    let lobe_id = writer * PER_WRITER + i;
                    bus.record_pulse(
                        lobe_id,
                        LobePulse {
                            last_tick: NOW - (i as u64 % 2),
                            ..baseline()
                        },
                    );
                }
            }));
        }

        for handle in handles {
            handle.join().expect("heartbeat thread panicked");
        }

        let snapshot = bus.snapshot_all();
        assert_eq!(snapshot.len(), (WRITERS * PER_WRITER) as usize);
        assert!(snapshot.iter().all(|(_, _, state, cause)| {
            *state == LobeHealthState::Healthy && *cause == RootCause::Healthy
        }));
        assert!(bus.stalled_lobes().is_empty());
    }

    #[test]
    fn later_pulse_replaces_earlier_one() {
        let bus = bus();
        bus.record_pulse(
            1,
            LobePulse {
                latency_us: 999_999,
                ..baseline()
            },
        );
        bus.record_pulse(1, baseline());
        assert_eq!(bus.pulse(1), Some(baseline()));
        assert_eq!(
            bus.diagnose_lobe(1),
            Some((LobeHealthState::Healthy, RootCause::Healthy))
        );
    }
}
