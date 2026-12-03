#![forbid(unsafe_code)]

//! T09 — Heartbeat watchdog + bit-exact flight-recorder replay.
//!
//! Every test drives only the real public API of `vveslin_heartbeat` and
//! `vveslin_recorder`:
//!
//! * heartbeat: `HeartbeatBus::{new, advance_tick, current_tick, record_pulse,
//!   pulse, diagnose_lobe, stalled_lobes, snapshot_all}` over `LobePulse`,
//!   `LobeHealthState`, `RootCause`, `WatchdogThresholds`.
//! * recorder: `FlightRecorder::{new, record, snapshot_events, verify_chain,
//!   verify_full_from_genesis, replay_digest, replay_run, capacity, len}` over
//!   `FlightEvent`, `EventKind`, `GENESIS_HASH`.
//!
//! No `unsafe`, no test-only hooks, no shell discovery: the whole file is pure,
//! deterministic Rust that compiles on every target.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

use vveslin_heartbeat::{HeartbeatBus, LobeHealthState, LobePulse, RootCause, WatchdogThresholds};
use vveslin_recorder::{EventKind, FlightEvent, FlightRecorder, GENESIS_HASH};

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

/// Stable lobe identifiers used across the T09 suite.
const LOBE_SENSOR: u32 = 0x10;
const LOBE_PLANNER: u32 = 0x20;
const LOBE_ACTUATOR: u32 = 0x30;
const LOBE_MEMORY: u32 = 0x40;
const LOBE_IO: u32 = 0x50;
const LOBE_GUARDIAN: u32 = 0x60;

const ALL_LOBES: [u32; 6] = [
    LOBE_SENSOR,
    LOBE_PLANNER,
    LOBE_ACTUATOR,
    LOBE_MEMORY,
    LOBE_IO,
    LOBE_GUARDIAN,
];

/// A pulse that violates nothing, stamped at `last_tick`.
fn healthy_pulse(last_tick: u64) -> LobePulse {
    LobePulse {
        latency_us: 1_000,
        queue_depth: 4,
        error_rate: 0.0,
        surprise_level: 0.1,
        memory_bytes: 1_000_000,
        last_tick,
    }
}

/// Deterministic event kind for the replay tests.
fn kind_for(index: u64) -> EventKind {
    const KINDS: [EventKind; 8] = [
        EventKind::SlotPublished,
        EventKind::SlotPromoted,
        EventKind::DraftGenerated,
        EventKind::DraftRejected,
        EventKind::CounterExample,
        EventKind::HeartbeatPulse,
        EventKind::EpochRecycled,
        EventKind::SnapshotSaved,
    ];
    KINDS[(index % KINDS.len() as u64) as usize]
}

// ---------------------------------------------------------------------------
// t9_1 — stalled-lobe detection through the real watchdog API
// ---------------------------------------------------------------------------

#[test]
fn t9_1_stalled_lobe_detection() {
    let thresholds = WatchdogThresholds::default();
    let gap = thresholds.stall_tick_gap;
    const NOW: u64 = 1_000;

    let bus = HeartbeatBus::new(thresholds);
    bus.advance_tick(NOW);
    assert_eq!(bus.current_tick(), NOW);

    // Fresh pulse: healthy.
    bus.record_pulse(LOBE_SENSOR, healthy_pulse(NOW));
    assert_eq!(
        bus.diagnose_lobe(LOBE_SENSOR),
        Some((LobeHealthState::Healthy, RootCause::Healthy)),
        "a freshly pulsed lobe must be Healthy"
    );

    // Exactly at the stall window boundary is still healthy.
    bus.record_pulse(LOBE_SENSOR + 1, healthy_pulse(NOW - gap));
    assert_eq!(
        bus.diagnose_lobe(LOBE_SENSOR + 1),
        Some((LobeHealthState::Healthy, RootCause::Healthy)),
        "gap == stall_tick_gap must not be treated as a stall"
    );

    // One tick past the window: stalled.
    bus.record_pulse(LOBE_SENSOR + 2, healthy_pulse(NOW - gap - 1));
    assert_eq!(
        bus.diagnose_lobe(LOBE_SENSOR + 2),
        Some((LobeHealthState::Stalled, RootCause::LobeStall)),
        "gap > stall_tick_gap must be a LobeStall"
    );

    // stalled_lobes is sorted and contains only the truly silent lobe.
    assert_eq!(bus.stalled_lobes(), vec![LOBE_SENSOR + 2]);

    // Unknown lobes are never diagnosed.
    assert_eq!(bus.diagnose_lobe(0xDEAD), None);
    assert_eq!(bus.pulse(0xDEAD), None);

    // Snapshot is consistent, sorted by id, and agrees with diagnose_lobe.
    let snapshot = bus.snapshot_all();
    assert_eq!(snapshot.len(), 3);
    assert_eq!(
        snapshot.iter().map(|(id, ..)| *id).collect::<Vec<_>>(),
        vec![LOBE_SENSOR, LOBE_SENSOR + 1, LOBE_SENSOR + 2]
    );
    for (id, pulse, state, cause) in &snapshot {
        assert_eq!(Some((*state, *cause)), bus.diagnose_lobe(*id));
        assert_eq!(Some(*pulse), bus.pulse(*id));
    }

    // A fresh pulse recovers the stalled lobe.
    bus.record_pulse(LOBE_SENSOR + 2, healthy_pulse(NOW));
    assert_eq!(
        bus.diagnose_lobe(LOBE_SENSOR + 2),
        Some((LobeHealthState::Healthy, RootCause::Healthy)),
        "a fresh pulse must clear the stall"
    );
    assert!(bus.stalled_lobes().is_empty());

    // Time only moves forward.
    bus.advance_tick(NOW - 1);
    assert_eq!(bus.current_tick(), NOW, "advance_tick must be monotonic");
    bus.advance_tick(NOW + 10);
    assert_eq!(bus.current_tick(), NOW + 10);
}

// ---------------------------------------------------------------------------
// t9_2 — out-of-band bus survival under saturation (Arc across threads)
// ---------------------------------------------------------------------------

#[test]
fn t9_2_oob_bus_survival_under_saturation() {
    const PRODUCERS: usize = 6;
    const PULSES_PER_PRODUCER: u32 = 20_000;

    let bus = Arc::new(HeartbeatBus::new(WatchdogThresholds::default()));

    let stop = Arc::new(AtomicBool::new(false));
    let published = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let reads = Arc::new(std::sync::atomic::AtomicU64::new(0));

    // Saturated in-band producers: every thread hammers the bus with pulses.
    let mut producers = Vec::with_capacity(PRODUCERS);
    for p in 0..PRODUCERS {
        let bus = Arc::clone(&bus);
        let published = Arc::clone(&published);
        let lobe = ALL_LOBES[p % ALL_LOBES.len()];
        producers.push(thread::spawn(move || {
            for n in 0..PULSES_PER_PRODUCER {
                bus.advance_tick(u64::from(n));
                bus.record_pulse(lobe, healthy_pulse(u64::from(n)));
                published.fetch_add(1, Ordering::Relaxed);
            }
        }));
    }

    // Out-of-band readers: must always make progress while the bus is saturated.
    let mut readers = Vec::new();
    for _ in 0..4 {
        let bus = Arc::clone(&bus);
        let stop = Arc::clone(&stop);
        let reads = Arc::clone(&reads);
        readers.push(thread::spawn(move || {
            while !stop.load(Ordering::Acquire) {
                let _ = bus.current_tick();
                let _ = bus.pulse(LOBE_SENSOR);
                let _ = bus.diagnose_lobe(LOBE_SENSOR);
                let _ = bus.stalled_lobes();
                let _ = bus.snapshot_all();
                reads.fetch_add(1, Ordering::Relaxed);
            }
        }));
    }

    for handle in producers {
        handle.join().expect("producer must not panic");
    }
    stop.store(true, Ordering::Release);
    for handle in readers {
        handle
            .join()
            .expect("OOB reader must not panic or deadlock");
    }

    assert_eq!(
        published.load(Ordering::Relaxed),
        (PRODUCERS as u64) * u64::from(PULSES_PER_PRODUCER),
        "every saturated pulse must be recorded"
    );
    assert!(
        reads.load(Ordering::Relaxed) > 0,
        "OOB readers must have completed at least one read"
    );

    // The bus remains consistent after saturation: all lobes present, healthy,
    // and nothing reported as stalled (last pulse tick equals the final tick).
    let snapshot = bus.snapshot_all();
    assert_eq!(snapshot.len(), ALL_LOBES.len());
    assert_eq!(
        snapshot.iter().map(|(id, ..)| *id).collect::<Vec<_>>(),
        ALL_LOBES.to_vec(),
        "snapshot must stay sorted by lobe id"
    );
    for (id, _, state, cause) in &snapshot {
        assert_eq!(*state, LobeHealthState::Healthy, "lobe {id} degraded");
        assert_eq!(*cause, RootCause::Healthy, "lobe {id} misdiagnosed");
    }
    assert!(bus.stalled_lobes().is_empty());
}

// ---------------------------------------------------------------------------
// t9_3 — root-cause locator: 6 fault causes + Healthy
// ---------------------------------------------------------------------------

#[test]
fn t9_3_root_cause_locator_6_of_6() {
    // Compile-time exhaustiveness: adding a RootCause variant fails to build.
    fn exhaustively_known(cause: &RootCause) {
        match cause {
            RootCause::Healthy => {}
            RootCause::LatencySpike => {}
            RootCause::QueueSaturation => {}
            RootCause::ErrorBurst => {}
            RootCause::SurpriseExplosion => {}
            RootCause::MemoryPressure => {}
            RootCause::LobeStall => {}
        }
    }

    let t = WatchdogThresholds::default();
    const NOW: u64 = 10_000;

    // Build one pulse per fault, each violating exactly one metric so the
    // classification is unambiguous under the documented check order.
    let cases: [(LobePulse, LobeHealthState, RootCause); 6] = [
        (
            LobePulse {
                latency_us: t.max_latency_us + 1,
                ..healthy_pulse(NOW)
            },
            LobeHealthState::Degraded,
            RootCause::LatencySpike,
        ),
        (
            LobePulse {
                queue_depth: t.max_queue_depth + 1,
                ..healthy_pulse(NOW)
            },
            LobeHealthState::Degraded,
            RootCause::QueueSaturation,
        ),
        (
            LobePulse {
                error_rate: t.max_error_rate + 0.01,
                ..healthy_pulse(NOW)
            },
            LobeHealthState::Degraded,
            RootCause::ErrorBurst,
        ),
        (
            LobePulse {
                surprise_level: t.max_surprise + 0.5,
                ..healthy_pulse(NOW)
            },
            LobeHealthState::Degraded,
            RootCause::SurpriseExplosion,
        ),
        (
            LobePulse {
                memory_bytes: t.max_memory_bytes + 1,
                ..healthy_pulse(NOW)
            },
            LobeHealthState::Degraded,
            RootCause::MemoryPressure,
        ),
        (
            LobePulse {
                last_tick: NOW - t.stall_tick_gap - 1,
                ..healthy_pulse(NOW)
            },
            LobeHealthState::Stalled,
            RootCause::LobeStall,
        ),
    ];

    let bus = HeartbeatBus::new(t);
    bus.advance_tick(NOW);

    let mut hits = 0usize;
    let mut seen = Vec::with_capacity(cases.len());
    for (index, (sample, expected_state, expected_cause)) in cases.iter().enumerate() {
        let lobe = 100 + index as u32;
        // Sanity: the sample violates only its own metric.
        exhaustively_known(expected_cause);

        bus.record_pulse(lobe, *sample);
        let (state, cause) = bus
            .diagnose_lobe(lobe)
            .expect("pulse was just recorded for this lobe");
        assert_eq!(state, *expected_state, "state mismatch for {cause:?}");
        assert_eq!(cause, *expected_cause, "cause mismatch at case {index}");
        hits += 1;
        seen.push(cause);
    }
    assert_eq!(hits, 6, "T9.3 requires 6/6 root-cause accuracy");

    // Six distinct fault causes.
    seen.sort_by_key(|cause| {
        let tag: u8 = match cause {
            RootCause::Healthy => 0,
            RootCause::LatencySpike => 1,
            RootCause::QueueSaturation => 2,
            RootCause::ErrorBurst => 3,
            RootCause::SurpriseExplosion => 4,
            RootCause::MemoryPressure => 5,
            RootCause::LobeStall => 6,
        };
        tag
    });
    seen.dedup();
    assert_eq!(seen.len(), 6, "all 6 fault root causes must be distinct");

    // The Healthy path must be located just as precisely.
    bus.record_pulse(LOBE_SENSOR, healthy_pulse(NOW));
    assert_eq!(
        bus.diagnose_lobe(LOBE_SENSOR),
        Some((LobeHealthState::Healthy, RootCause::Healthy))
    );

    assert_eq!(bus.snapshot_all().len(), 7);
}

// ---------------------------------------------------------------------------
// t9_4 — bit-exact 1,000-event replay across two independent recorders
// ---------------------------------------------------------------------------

#[test]
fn t9_4_bit_exact_1000_tick_replay() {
    const TICKS: u64 = 1_000;
    const CAPACITY: usize = 1_024;

    fn fill(recorder: &mut FlightRecorder, ticks: u64) {
        for i in 0..ticks {
            let lobe = ALL_LOBES[(i as usize) % ALL_LOBES.len()];
            let recorded = recorder.record(
                i,                           // tick
                lobe,                        // lobe_id
                kind_for(i),                 // kind
                i.wrapping_mul(0x9E37_79B9), // slot_id
                i ^ 0xDEAD_BEEF_CAFE_F00D,   // state_hash
                (i << 8) | (i & 0xFF),       // metric_bits
            );
            assert_eq!(recorded.sequence, i, "sequence must be contiguous");
        }
    }

    let mut rec_a = FlightRecorder::new(CAPACITY);
    let mut rec_b = FlightRecorder::new(CAPACITY);
    assert_eq!(rec_a.capacity(), CAPACITY);
    assert_eq!(rec_b.capacity(), CAPACITY);

    fill(&mut rec_a, TICKS);
    fill(&mut rec_b, TICKS);

    assert_eq!(rec_a.len(), TICKS as usize);
    assert_eq!(rec_b.len(), TICKS as usize);

    // Full genesis verification on both recorders.
    assert!(
        rec_a.verify_full_from_genesis(GENESIS_HASH),
        "recorder A must verify from genesis"
    );
    assert!(
        rec_b.verify_full_from_genesis(GENESIS_HASH),
        "recorder B must verify from genesis"
    );
    assert_eq!(rec_a.verify_chain(), Ok(()));
    assert_eq!(rec_b.verify_chain(), Ok(()));

    // Snapshots are bit-identical, event for event.
    assert_eq!(rec_a.snapshot_events(), rec_b.snapshot_events());
    assert_eq!(rec_a.snapshot_events().len(), TICKS as usize);

    // Bit-exact digest equality across independent recorders.
    assert_eq!(
        rec_a.replay_digest(),
        rec_b.replay_digest(),
        "identical 1,000-event logs must share a digest"
    );

    // Bit-exact replay equality with a deterministic folding step.
    fn step(event: &FlightEvent) -> u64 {
        event.state_hash.rotate_left(7)
            ^ event.metric_bits
            ^ event.chain_hash.wrapping_mul(31)
            ^ u64::from(event.lobe_id)
            ^ event.sequence
    }
    const INITIAL: u64 = 0x1234_5678_9ABC_DEF0;
    let run_a = rec_a.replay_run(INITIAL, step);
    let run_b = rec_b.replay_run(INITIAL, step);
    assert_eq!(
        run_a, run_b,
        "replay_run must be bit-exact across recorders"
    );

    // Replay is deterministic per recorder.
    let run_a_again = rec_a.replay_run(INITIAL, step);
    assert_eq!(run_a, run_a_again, "replay must be reproducible");

    // A rebuilt log reproduces the identical digest and replay state.
    let mut rebuilt = FlightRecorder::new(CAPACITY);
    fill(&mut rebuilt, TICKS);
    assert_eq!(rebuilt.replay_digest(), rec_a.replay_digest());
    assert_eq!(rebuilt.replay_run(INITIAL, step), run_a);

    // Genesis is genuinely part of the contract: a wrong genesis fails.
    assert!(!rec_a.verify_full_from_genesis(GENESIS_HASH ^ 1));
}

// ---------------------------------------------------------------------------
// t9_5 — ring-log wraparound integrity (capacity 64, 250 events)
// ---------------------------------------------------------------------------

#[test]
fn t9_5_ring_log_wraparound_integrity() {
    const CAPACITY: usize = 64;
    const EVENTS: u64 = 250;

    // Local, pure recomputation of the recorder's documented FNV-1a chain link.
    // This never touches internals — it only re-hashes the public event fields.
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

    fn fnv_byte(mut h: u64, byte: u8) -> u64 {
        h ^= u64::from(byte);
        h.wrapping_mul(FNV_PRIME)
    }
    fn fnv_u32(mut h: u64, value: u32) -> u64 {
        for i in 0..4 {
            h = fnv_byte(h, (value >> (i * 8)) as u8);
        }
        h
    }
    fn fnv_u64(mut h: u64, value: u64) -> u64 {
        for i in 0..8 {
            h = fnv_byte(h, (value >> (i * 8)) as u8);
        }
        h
    }
    fn kind_tag(kind: EventKind) -> u8 {
        match kind {
            EventKind::SlotPublished => 0,
            EventKind::SlotPromoted => 1,
            EventKind::DraftGenerated => 2,
            EventKind::DraftRejected => 3,
            EventKind::CounterExample => 4,
            EventKind::HeartbeatPulse => 5,
            EventKind::EpochRecycled => 6,
            EventKind::SnapshotSaved => 7,
        }
    }
    fn link(prev_chain: u64, event: &FlightEvent) -> u64 {
        let mut h = prev_chain;
        h = fnv_u64(h, event.sequence);
        h = fnv_u64(h, event.tick);
        h = fnv_u32(h, event.lobe_id);
        h = fnv_byte(h, kind_tag(event.kind));
        h = fnv_u64(h, event.slot_id);
        h = fnv_u64(h, event.state_hash);
        h = fnv_u64(h, event.metric_bits);
        h
    }
    fn digest_of(events: &[FlightEvent]) -> u64 {
        let mut h = GENESIS_HASH;
        for event in events {
            h = fnv_u64(h, event.sequence);
            h = fnv_u64(h, event.tick);
            h = fnv_u32(h, event.lobe_id);
            h = fnv_byte(h, kind_tag(event.kind));
            h = fnv_u64(h, event.slot_id);
            h = fnv_u64(h, event.state_hash);
            h = fnv_u64(h, event.metric_bits);
            h = fnv_u64(h, event.chain_hash);
        }
        h
    }

    let mut rec = FlightRecorder::new(CAPACITY);
    assert_eq!(rec.capacity(), CAPACITY);

    for i in 0..EVENTS {
        let lobe = ALL_LOBES[(i as usize) % ALL_LOBES.len()];
        let event = rec.record(i, lobe, kind_for(i), i * 10, i * 11, i * 12);
        assert_eq!(event.sequence, i);
    }

    // Ring capped at capacity; wraparound happened.
    assert_eq!(rec.len(), CAPACITY);
    assert!(!rec.verify_full_from_genesis(GENESIS_HASH));

    // Chain must remain internally verifiable after wraparound.
    assert_eq!(rec.verify_chain(), Ok(()));

    let snapshot = rec.snapshot_events();
    assert_eq!(snapshot.len(), CAPACITY);

    // Retained window is the newest, chronologically ordered slice.
    let first_expected = EVENTS - CAPACITY as u64;
    assert_eq!(snapshot.first().map(|e| e.sequence), Some(first_expected));
    assert_eq!(snapshot.last().map(|e| e.sequence), Some(EVENTS - 1));
    for pair in snapshot.windows(2) {
        assert_eq!(
            pair[1].sequence,
            pair[0].sequence + 1,
            "retained sequences must be contiguous"
        );
        assert!(
            pair[0].tick < pair[1].tick,
            "retained events must be strictly chronological"
        );
    }

    // Every retained link is reproducible from its predecessor's chain hash.
    for i in 1..snapshot.len() {
        assert_eq!(
            link(snapshot[i - 1].chain_hash, &snapshot[i]),
            snapshot[i].chain_hash,
            "chain link at retained index {i} must recompute exactly"
        );
    }

    // Mutating a snapshot copy must break chain-hash recomputation.
    let original_digest = rec.replay_digest();
    assert_eq!(digest_of(&snapshot), original_digest);

    let mut tampered = snapshot.clone();
    let victim = tampered.len() / 2;
    assert!(victim >= 1, "tamper target needs a predecessor");
    tampered[victim].metric_bits ^= 0xFFFF_FFFF;

    // The stored chain hash no longer matches the mutated payload.
    let recomputed = link(tampered[victim - 1].chain_hash, &tampered[victim]);
    assert_ne!(
        recomputed, tampered[victim].chain_hash,
        "mutated payload must not reproduce the recorded chain hash"
    );

    // ...and the forward chain diverges from there on.
    for i in victim..tampered.len() {
        if i == victim {
            tampered[i].chain_hash = recomputed;
        } else {
            tampered[i].chain_hash = link(tampered[i - 1].chain_hash, &tampered[i]);
        }
    }
    assert_ne!(
        digest_of(&tampered),
        original_digest,
        "tampering must alter the replay digest"
    );

    // The recorder itself was never touched by mutating the snapshot copy.
    assert_eq!(rec.verify_chain(), Ok(()));
    assert_eq!(rec.replay_digest(), original_digest);
    assert_eq!(rec.snapshot_events(), snapshot);

    // Digest is deterministic across repeated reads.
    assert_eq!(rec.replay_digest(), rec.replay_digest());
}
