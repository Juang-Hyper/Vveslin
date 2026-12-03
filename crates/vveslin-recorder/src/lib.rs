#![forbid(unsafe_code)]

//! Deterministic Cognitive Flight Recorder.
//!
//! The recorder keeps a fixed-capacity, append-only ring log of [`FlightEvent`]s.
//! Every event carries a 64-bit FNV-1a chain hash that folds in the previous
//! chain hash plus the full event payload, which makes the log
//! (a) bit-exactly replayable and (b) tamper-evident even after the ring has
//! wrapped around and older entries have been recycled.
//!
//! Invariants:
//! * `sequence` is a strictly contiguous `u64` counter starting at `0`.
//! * `chain_hash` of event `n` is a pure function of `chain_hash` of event
//!   `n - 1` (or [`GENESIS_HASH`] for `n == 0`) and the event payload.
//! * Retained events are always returned in chronological order.

use std::collections::VecDeque;

/// FNV-1a 64-bit offset basis. Also used as the chain genesis hash.
pub const GENESIS_HASH: u64 = 0xcbf2_9ce4_8422_2325;

/// FNV-1a 64-bit prime.
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[inline]
fn fnv1a_byte(mut h: u64, byte: u8) -> u64 {
    h ^= byte as u64;
    h.wrapping_mul(FNV_PRIME)
}

#[inline]
fn fnv1a_u32(mut h: u64, value: u32) -> u64 {
    for i in 0..4 {
        h = fnv1a_byte(h, (value >> (i * 8)) as u8);
    }
    h
}

#[inline]
fn fnv1a_u64(mut h: u64, value: u64) -> u64 {
    for i in 0..8 {
        h = fnv1a_byte(h, (value >> (i * 8)) as u8);
    }
    h
}

/// Deterministic chain hash: `prev_chain_hash` folded with the event payload.
///
/// The byte order is fixed (little-endian) so the digest is identical on every
/// target that runs this crate.
#[inline]
fn compute_chain_hash(prev_chain_hash: u64, event: &FlightEvent) -> u64 {
    let mut h = prev_chain_hash;
    h = fnv1a_u64(h, event.sequence);
    h = fnv1a_u64(h, event.tick);
    h = fnv1a_u32(h, event.lobe_id);
    h = fnv1a_byte(h, event.kind as u8);
    h = fnv1a_u64(h, event.slot_id);
    h = fnv1a_u64(h, event.state_hash);
    h = fnv1a_u64(h, event.metric_bits);
    h
}

/// Kind of cognitive event captured by the flight recorder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum EventKind {
    SlotPublished = 0,
    SlotPromoted = 1,
    DraftGenerated = 2,
    DraftRejected = 3,
    CounterExample = 4,
    HeartbeatPulse = 5,
    EpochRecycled = 6,
    SnapshotSaved = 7,
}

/// A single immutable flight-recorder entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlightEvent {
    /// Monotonic sequence number, contiguous from `0`.
    pub sequence: u64,
    /// Logical tick at which the event was produced.
    pub tick: u64,
    /// Lobe (cognitive partition) that produced the event.
    pub lobe_id: u32,
    /// Kind of event.
    pub kind: EventKind,
    /// Slot the event refers to.
    pub slot_id: u64,
    /// Bit-exact state hash at the time of the event.
    pub state_hash: u64,
    /// Opaque packed metric payload.
    pub metric_bits: u64,
    /// FNV-1a chain hash linking this event to its predecessor.
    pub chain_hash: u64,
}

/// Fixed-capacity ring-buffer flight recorder.
#[derive(Debug, Clone)]
pub struct FlightRecorder {
    capacity: usize,
    events: VecDeque<FlightEvent>,
    next_seq: u64,
    last_chain_hash: u64,
}

impl FlightRecorder {
    /// Creates a recorder with the given capacity.
    ///
    /// `capacity` is clamped to at least `1`, because a zero-capacity recorder
    /// could never retain an event to verify.
    pub fn new(capacity: usize) -> Self {
        let capacity = capacity.max(1);
        Self {
            capacity,
            events: VecDeque::with_capacity(capacity),
            next_seq: 0,
            last_chain_hash: GENESIS_HASH,
        }
    }

    /// Effective (clamped) capacity of the ring buffer.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Number of currently retained events (`<= capacity`).
    pub fn len(&self) -> usize {
        self.events.len()
    }

    /// Whether no events are currently retained.
    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    /// Sequence number that the next [`Self::record`] call will use.
    pub fn next_sequence(&self) -> u64 {
        self.next_seq
    }

    /// Chain hash of the most recently recorded event (or [`GENESIS_HASH`]).
    pub fn last_chain_hash(&self) -> u64 {
        self.last_chain_hash
    }

    /// Records an event, evicting the oldest retained event when full.
    ///
    /// Returns the fully populated [`FlightEvent`], including its chain hash.
    pub fn record(
        &mut self,
        tick: u64,
        lobe_id: u32,
        kind: EventKind,
        slot_id: u64,
        state_hash: u64,
        metric_bits: u64,
    ) -> FlightEvent {
        let sequence = self.next_seq;
        let mut event = FlightEvent {
            sequence,
            tick,
            lobe_id,
            kind,
            slot_id,
            state_hash,
            metric_bits,
            chain_hash: 0,
        };
        event.chain_hash = compute_chain_hash(self.last_chain_hash, &event);
        let chain_hash = event.chain_hash;

        if self.events.len() == self.capacity {
            self.events.pop_front();
        }
        self.events.push_back(event);
        self.next_seq = self.next_seq.wrapping_add(1);
        self.last_chain_hash = chain_hash;

        event
    }

    /// Returns a chronological copy of all retained events.
    ///
    /// Even after ring wrap-around the oldest retained event comes first and the
    /// newest comes last.
    pub fn snapshot_events(&self) -> Vec<FlightEvent> {
        self.events.iter().copied().collect()
    }

    /// Verifies contiguity and internal chain linkage of the retained window.
    ///
    /// Checks that sequence numbers are contiguous and that every retained
    /// event's `chain_hash` is reproducible from its predecessor's chain hash.
    /// Also checks that the newest retained event matches the recorder's live
    /// tail hash.
    ///
    /// Returns `Err(sequence)` identifying the first offending event.
    pub fn verify_chain(&self) -> Result<(), u64> {
        let len = self.events.len();
        for i in 0..len {
            let event = &self.events[i];
            if i > 0 {
                let prev = &self.events[i - 1];
                if event.sequence != prev.sequence.wrapping_add(1) {
                    return Err(event.sequence);
                }
                let expected = compute_chain_hash(prev.chain_hash, event);
                if expected != event.chain_hash {
                    return Err(event.sequence);
                }
            }
        }

        if let Some(last) = self.events.back()
            && last.chain_hash != self.last_chain_hash
        {
            return Err(last.sequence);
        }

        Ok(())
    }

    /// Verifies the whole retained log against `genesis_hash`, from sequence `0`.
    ///
    /// Only meaningful when the ring has not wrapped around yet (i.e. the first
    /// retained event is sequence `0`). Returns `false` if the log has rolled
    /// over, if any sequence is out of place, or if any hash fails to
    /// reproduce.
    pub fn verify_full_from_genesis(&self, genesis_hash: u64) -> bool {
        let Some(first) = self.events.front() else {
            return true;
        };
        if first.sequence != 0 {
            return false;
        }

        let mut prev = genesis_hash;
        for (index, event) in self.events.iter().enumerate() {
            if event.sequence != index as u64 {
                return false;
            }
            let expected = compute_chain_hash(prev, event);
            if expected != event.chain_hash {
                return false;
            }
            prev = expected;
        }

        prev == self.last_chain_hash
    }

    /// Bit-exact deterministic digest of all retained events.
    ///
    /// Two recorders holding the same retained events always produce the same
    /// digest, on every platform.
    pub fn replay_digest(&self) -> u64 {
        let mut h = GENESIS_HASH;
        for event in &self.events {
            h = fnv1a_u64(h, event.sequence);
            h = fnv1a_u64(h, event.tick);
            h = fnv1a_u32(h, event.lobe_id);
            h = fnv1a_byte(h, event.kind as u8);
            h = fnv1a_u64(h, event.slot_id);
            h = fnv1a_u64(h, event.state_hash);
            h = fnv1a_u64(h, event.metric_bits);
            h = fnv1a_u64(h, event.chain_hash);
        }
        h
    }

    /// Deterministically replays the retained window through `step`.
    ///
    /// `step` is folded left-to-right in chronological order:
    /// `state = state.wrapping_add(step(&event))`.
    pub fn replay_run<F: FnMut(&FlightEvent) -> u64>(
        &self,
        initial_state: u64,
        mut step: F,
    ) -> u64 {
        let mut state = initial_state;
        for event in &self.events {
            state = state.wrapping_add(step(event));
        }
        state
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL_KINDS: [EventKind; 8] = [
        EventKind::SlotPublished,
        EventKind::SlotPromoted,
        EventKind::DraftGenerated,
        EventKind::DraftRejected,
        EventKind::CounterExample,
        EventKind::HeartbeatPulse,
        EventKind::EpochRecycled,
        EventKind::SnapshotSaved,
    ];

    fn deterministic_payload(i: u64) -> (u64, u32, EventKind, u64, u64, u64) {
        let tick = i.wrapping_mul(3).wrapping_add(1);
        let lobe_id = (i % 32) as u32;
        let kind = ALL_KINDS[(i % ALL_KINDS.len() as u64) as usize];
        let slot_id = i.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let state_hash = i ^ 0xDEAD_BEEF_CAFE_F00D;
        let metric_bits = (i << 8) | (i & 0xFF);
        (tick, lobe_id, kind, slot_id, state_hash, metric_bits)
    }

    /// T9.4 - 1,000-tick bit-exact replay.
    #[test]
    fn t9_4_thousand_tick_bit_exact_replay() {
        const TICKS: u64 = 1_000;

        let mut a = FlightRecorder::new(1_024);
        let mut b = FlightRecorder::new(1_024);

        for i in 0..TICKS {
            let (tick, lobe_id, kind, slot_id, state_hash, metric_bits) = deterministic_payload(i);

            let ea = a.record(tick, lobe_id, kind, slot_id, state_hash, metric_bits);
            let eb = b.record(tick, lobe_id, kind, slot_id, state_hash, metric_bits);

            assert_eq!(ea, eb, "event mismatch at tick {i}");
            assert_eq!(ea.sequence, i);
        }

        // No wrap: all 1,000 events are retained in order.
        assert_eq!(a.len(), TICKS as usize);
        assert_eq!(a.snapshot_events(), b.snapshot_events());

        // Bit-exact digest equality between independent recorders.
        assert_eq!(a.replay_digest(), b.replay_digest());
        assert_eq!(a.replay_digest(), a.replay_digest());

        // Chain integrity and full-from-genesis verification.
        assert_eq!(a.verify_chain(), Ok(()));
        assert!(a.verify_full_from_genesis(GENESIS_HASH));
        assert!(a.verify_full_from_genesis(GENESIS_HASH));
        assert!(!a.verify_full_from_genesis(GENESIS_HASH ^ 0x1));

        // Deterministic replay of the same window yields identical state.
        let step = |ev: &FlightEvent| -> u64 {
            ev.state_hash.rotate_left(7)
                ^ ev.metric_bits
                ^ ev.chain_hash.wrapping_mul(31)
                ^ ev.lobe_id as u64
        };
        let replay_a = a.replay_run(0x1234_5678_9ABC_DEF0, step);
        let replay_b = b.replay_run(0x1234_5678_9ABC_DEF0, step);
        assert_eq!(replay_a, replay_b);

        // Rebuilding the same log reproduces the identical digest, bit for bit.
        let mut rebuilt = FlightRecorder::new(1_024);
        for i in 0..TICKS {
            let (tick, lobe_id, kind, slot_id, state_hash, metric_bits) = deterministic_payload(i);
            rebuilt.record(tick, lobe_id, kind, slot_id, state_hash, metric_bits);
        }
        assert_eq!(rebuilt.replay_digest(), a.replay_digest());
        assert_eq!(rebuilt.last_chain_hash(), a.last_chain_hash());
    }

    /// T9.5 - ring log wrap-around integrity.
    #[test]
    fn t9_5_ring_log_wrap_around_integrity() {
        const CAPACITY: usize = 8;
        const TOTAL: u64 = 100;

        let mut recorder = FlightRecorder::new(CAPACITY);
        assert_eq!(recorder.capacity(), CAPACITY);

        for i in 0..TOTAL {
            let event = recorder.record(
                i,
                (i % 4) as u32,
                ALL_KINDS[(i % 8) as usize],
                i * 10,
                i * 11,
                i * 12,
            );
            assert_eq!(event.sequence, i);
        }

        // Ring is capped, retains the newest window, chronological order intact.
        assert_eq!(recorder.len(), CAPACITY);
        let snapshot = recorder.snapshot_events();
        assert_eq!(snapshot.len(), CAPACITY);
        assert_eq!(snapshot.first().unwrap().sequence, TOTAL - CAPACITY as u64);
        assert_eq!(snapshot.last().unwrap().sequence, TOTAL - 1);
        for window in snapshot.windows(2) {
            assert_eq!(window[1].sequence, window[0].sequence + 1);
            assert_eq!(window[1].tick, window[0].tick + 1);
        }

        // Chain survives wrap-around: internal links are still verifiable.
        assert_eq!(recorder.verify_chain(), Ok(()));

        // ...but a wrapped log cannot be re-verified from genesis.
        assert!(!recorder.verify_full_from_genesis(GENESIS_HASH));

        // Digest changes deterministically as new events push out old ones.
        let digest_before = recorder.replay_digest();
        recorder.record(TOTAL, 0, EventKind::SnapshotSaved, 1_000, 1_001, 1_002);
        let digest_after = recorder.replay_digest();
        assert_ne!(digest_before, digest_after);
        assert_eq!(recorder.len(), CAPACITY);
        assert_eq!(recorder.verify_chain(), Ok(()));
        assert_eq!(recorder.snapshot_events().last().unwrap().sequence, TOTAL);
        assert_eq!(
            recorder.snapshot_events().first().unwrap().sequence,
            TOTAL + 1 - CAPACITY as u64
        );

        // Repeated reads are stable.
        assert_eq!(recorder.replay_digest(), digest_after);
        assert_eq!(recorder.snapshot_events(), recorder.snapshot_events());

        // Tampering with a retained event breaks the chain at that sequence.
        let mut tampered = FlightRecorder::new(4);
        for i in 0..4u64 {
            tampered.record(i, 0, EventKind::SlotPublished, i, i, i);
        }
        assert_eq!(tampered.verify_chain(), Ok(()));
        tampered.events[1].state_hash ^= 1;
        assert_eq!(tampered.verify_chain(), Err(1));

        // Corrupting a sequence number is reported as a contiguity violation.
        let mut broken = FlightRecorder::new(4);
        for i in 0..4u64 {
            broken.record(i, 0, EventKind::SlotPublished, i, i, i);
        }
        broken.events[2].sequence += 5;
        assert_eq!(broken.verify_chain(), Err(7));
    }

    #[test]
    fn capacity_is_clamped_to_one() {
        let recorder = FlightRecorder::new(0);
        assert_eq!(recorder.capacity(), 1);
        assert!(recorder.is_empty());
        assert_eq!(recorder.last_chain_hash(), GENESIS_HASH);
        assert_eq!(recorder.next_sequence(), 0);
        assert_eq!(recorder.replay_digest(), GENESIS_HASH);
        assert_eq!(recorder.verify_chain(), Ok(()));
        assert!(recorder.verify_full_from_genesis(GENESIS_HASH));

        let mut recorder = FlightRecorder::new(0);
        recorder.record(1, 0, EventKind::HeartbeatPulse, 0, 0, 0);
        recorder.record(2, 0, EventKind::HeartbeatPulse, 0, 0, 0);
        assert_eq!(recorder.len(), 1);
        assert_eq!(recorder.snapshot_events()[0].sequence, 1);
        assert_eq!(recorder.verify_chain(), Ok(()));
    }
}
