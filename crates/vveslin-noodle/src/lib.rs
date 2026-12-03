#![deny(clippy::undocumented_unsafe_blocks)]
//! Vveslin Noodle mesh: Hebbian, RAM-capped, lock-free edge transport.
//!
//! Every directed edge owns a single-producer/single-consumer ring
//! ([`SpscRing`]) whose slots are [`SLOT_BYTES`] wide, so an edge costs
//! `capacity * SLOT_BYTES` bytes and that budget is enforced on every
//! `send`. Edges also carry a Hebbian weight in `[MIN_WEIGHT, MAX_WEIGHT]`
//! that callers may reinforce, decay or prune.
//!
//! This module is pure `std`/`core`; the only `unsafe` lives in [`ring`].

pub mod ring;

pub use ring::{CacheAligned, NoodleError, NoodleMessage, SpscRing};

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// Byte width of a single ring slot (and of the mesh's cache line).
pub const SLOT_BYTES: usize = 64;
/// Lowest weight an edge may hold.
pub const MIN_WEIGHT: f32 = 0.0;
/// Highest weight an edge may hold.
pub const MAX_WEIGHT: f32 = 10.0;
/// Weight assigned to a freshly connected edge.
pub const DEFAULT_WEIGHT: f32 = 1.0;

/// Per-edge bookkeeping: the ring plus its Hebbian/RAM metadata.
#[derive(Debug)]
struct EdgeState {
    ring: Arc<SpscRing>,
    weight: f32,
    max_ram_bytes: usize,
}

/// A mesh of terminals wired together by directed, weighted edges.
#[derive(Debug, Default)]
pub struct NoodleMesh {
    terminals: HashSet<u32>,
    edges: HashMap<(u32, u32), EdgeState>,
}

impl NoodleMesh {
    /// Creates an empty mesh with no terminals and no edges.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a terminal; re-registering an existing id is a no-op.
    pub fn register_terminal(&mut self, id: u32) {
        self.terminals.insert(id);
    }

    /// Removes a terminal and every edge incident to it (either direction).
    pub fn unregister_terminal(&mut self, id: u32) {
        self.terminals.remove(&id);
        self.edges.retain(|&(from, to), _| from != id && to != id);
    }

    /// Wires `from -> to` with the given slot `capacity`, refusing to
    /// allocate more than `max_ram_bytes` for the edge's ring.
    pub fn connect(
        &mut self,
        from: u32,
        to: u32,
        capacity: usize,
        max_ram_bytes: usize,
    ) -> Result<(), NoodleError> {
        if !self.terminals.contains(&from) {
            return Err(NoodleError::UnknownTerminal(from));
        }
        if !self.terminals.contains(&to) {
            return Err(NoodleError::UnknownTerminal(to));
        }
        let ring_bytes = capacity
            .checked_mul(SLOT_BYTES)
            .ok_or(NoodleError::InvalidCapacity)?;
        if capacity == 0 || ring_bytes > max_ram_bytes {
            return Err(NoodleError::BackpressureRamCap);
        }
        let ring = Arc::new(SpscRing::new(capacity)?);
        self.edges.insert(
            (from, to),
            EdgeState {
                ring,
                weight: DEFAULT_WEIGHT,
                max_ram_bytes,
            },
        );
        Ok(())
    }

    /// Removes the `from -> to` edge, if it exists.
    pub fn disconnect(&mut self, from: u32, to: u32) {
        self.edges.remove(&(from, to));
    }

    /// Pushes `msg` into the `from -> to` edge without ever blocking.
    pub fn send(&self, from: u32, to: u32, msg: NoodleMessage) -> Result<(), NoodleError> {
        let edge = self
            .edges
            .get(&(from, to))
            .ok_or(NoodleError::UnknownEdge)?;
        if msg.ttl_hops == 0 {
            return Err(NoodleError::TtlExpired);
        }
        let projected = (edge.ring.len() + 1).saturating_mul(SLOT_BYTES);
        if projected > edge.max_ram_bytes {
            return Err(NoodleError::BackpressureRamCap);
        }
        edge.ring.try_push(msg)
    }

    /// Pops the oldest message from the `from -> to` edge, spending one TTL
    /// hop so that a message sent with `ttl_hops == 1` arrives with `0` and
    /// can never be forwarded again.
    pub fn recv(&self, from: u32, to: u32) -> Result<Option<NoodleMessage>, NoodleError> {
        let edge = self
            .edges
            .get(&(from, to))
            .ok_or(NoodleError::UnknownEdge)?;
        match edge.ring.try_pop() {
            Some(mut msg) => {
                msg.ttl_hops = msg.ttl_hops.saturating_sub(1);
                Ok(Some(msg))
            }
            None => Ok(None),
        }
    }

    /// Hebbian potentiation: `weight += delta`, clamped to the legal range.
    pub fn reinforce_edge(&mut self, from: u32, to: u32, delta: f32) {
        if let Some(edge) = self.edges.get_mut(&(from, to)) {
            edge.weight = (edge.weight + delta).clamp(MIN_WEIGHT, MAX_WEIGHT);
        }
    }

    /// Multiplies every edge weight by `factor`, keeping it in range.
    pub fn decay_edges(&mut self, factor: f32) {
        for edge in self.edges.values_mut() {
            edge.weight = (edge.weight * factor).clamp(MIN_WEIGHT, MAX_WEIGHT);
        }
    }

    /// Current Hebbian weight of `from -> to`.
    pub fn edge_weight(&self, from: u32, to: u32) -> Option<f32> {
        self.edges.get(&(from, to)).map(|edge| edge.weight)
    }

    /// Drops every edge whose weight is below `threshold`; returns how many.
    pub fn prune_edges_below(&mut self, threshold: f32) -> usize {
        let before = self.edges.len();
        self.edges.retain(|_, edge| edge.weight >= threshold);
        before - self.edges.len()
    }

    /// Number of live edges.
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    /// Number of registered terminals.
    pub fn terminal_count(&self) -> usize {
        self.terminals.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, size_of};

    fn mesh_with(a: u32, b: u32) -> NoodleMesh {
        let mut mesh = NoodleMesh::new();
        mesh.register_terminal(a);
        mesh.register_terminal(b);
        mesh
    }

    #[test]
    fn cache_line_alignment_and_slot_width() {
        assert_eq!(align_of::<CacheAligned<u64>>(), SLOT_BYTES);
        assert_eq!(size_of::<CacheAligned<u64>>(), SLOT_BYTES);
        assert_eq!(size_of::<CacheAligned<[u8; 64]>>(), SLOT_BYTES);
        assert!(size_of::<NoodleMessage>() <= SLOT_BYTES);
    }

    #[test]
    fn spsc_two_threads_preserve_order() {
        use std::sync::atomic::{AtomicBool, Ordering};

        const N: u64 = 10_000;
        const CAP: usize = 4096;
        let mut mesh = mesh_with(1, 2);
        mesh.connect(1, 2, CAP, CAP * SLOT_BYTES).unwrap();
        let aborted = AtomicBool::new(false);

        struct AbortOnDrop<'a>(&'a AtomicBool, bool);
        impl Drop for AbortOnDrop<'_> {
            fn drop(&mut self) {
                if !self.1 {
                    self.0.store(true, Ordering::Release);
                }
            }
        }

        std::thread::scope(|scope| {
            let producer = scope.spawn(|| {
                let mut guard = AbortOnDrop(&aborted, false);
                for seq in 0..N {
                    let msg = NoodleMessage::new(1, 2, 4).with_seq(seq);
                    let mut spins = 0u32;
                    loop {
                        if aborted.load(Ordering::Acquire) {
                            return;
                        }
                        match mesh.send(1, 2, msg) {
                            Ok(()) => break,
                            Err(NoodleError::Full | NoodleError::BackpressureRamCap) => {
                                spins = spins.wrapping_add(1);
                                if spins.is_multiple_of(64) {
                                    std::thread::yield_now();
                                } else {
                                    std::hint::spin_loop();
                                }
                            }
                            Err(other) => panic!("unexpected send error: {other}"),
                        }
                    }
                }
                guard.1 = true;
            });

            let consumer = scope.spawn(|| {
                let mut guard = AbortOnDrop(&aborted, false);
                let mut expected = 0;
                let mut spins = 0u32;
                while expected < N {
                    if aborted.load(Ordering::Acquire) {
                        panic!("producer aborted before finishing SPSC test");
                    }
                    match mesh.recv(1, 2).expect("recv") {
                        Some(msg) => {
                            assert_eq!(msg.seq(), expected);
                            assert_eq!(msg.ttl_hops, 3);
                            expected += 1;
                            spins = 0;
                        }
                        None => {
                            spins = spins.wrapping_add(1);
                            if spins.is_multiple_of(64) {
                                std::thread::yield_now();
                            } else {
                                std::hint::spin_loop();
                            }
                        }
                    }
                }
                guard.1 = true;
            });

            producer.join().unwrap();
            consumer.join().unwrap();
        });

        assert_eq!(mesh.edge_count(), 1);
    }

    #[test]
    fn hot_plug_terminal_rewires_mesh() {
        let mut mesh = NoodleMesh::new();
        mesh.register_terminal(7);
        assert_eq!(mesh.terminal_count(), 1);

        mesh.register_terminal(9);
        mesh.connect(7, 9, 8, 8 * SLOT_BYTES).unwrap();
        assert_eq!(mesh.edge_count(), 1);

        mesh.unregister_terminal(9);
        assert_eq!(mesh.terminal_count(), 1);
        assert_eq!(mesh.edge_count(), 0);
        assert!(mesh.send(7, 9, NoodleMessage::new(7, 9, 4)).is_err());

        mesh.register_terminal(9);
        assert_eq!(mesh.terminal_count(), 2);
        assert_eq!(mesh.edge_count(), 0);
    }

    #[test]
    fn ttl_expires_on_zero_and_after_single_hop() {
        let mut mesh = mesh_with(1, 2);
        mesh.connect(1, 2, 8, 8 * SLOT_BYTES).unwrap();

        let dead = NoodleMessage::new(1, 2, 0);
        assert_eq!(mesh.send(1, 2, dead), Err(NoodleError::TtlExpired));

        mesh.send(1, 2, NoodleMessage::new(1, 2, 1)).unwrap();
        let arrived = mesh.recv(1, 2).unwrap().expect("one message");
        assert_eq!(arrived.ttl_hops, 0);
        // The spent message cannot be forwarded again.
        assert_eq!(mesh.send(1, 2, arrived), Err(NoodleError::TtlExpired));
        assert!(mesh.recv(1, 2).unwrap().is_none());
    }

    #[test]
    fn backpressure_respects_ram_cap() {
        const CAP: usize = 4;
        let mut mesh = mesh_with(1, 2);
        mesh.register_terminal(3);

        assert_eq!(
            mesh.connect(1, 3, CAP, CAP * SLOT_BYTES - 1),
            Err(NoodleError::BackpressureRamCap)
        );
        mesh.connect(1, 2, CAP, CAP * SLOT_BYTES).unwrap();

        let msg = NoodleMessage::new(1, 2, 8);
        for _ in 0..CAP {
            mesh.send(1, 2, msg).unwrap();
        }
        assert_eq!(mesh.send(1, 2, msg), Err(NoodleError::BackpressureRamCap));

        mesh.recv(1, 2).unwrap();
        mesh.send(1, 2, msg).unwrap();
    }

    #[test]
    fn hebbian_reinforce_decay_prune() {
        let mut mesh = mesh_with(1, 2);
        mesh.connect(1, 2, 8, 8 * SLOT_BYTES).unwrap();
        assert_eq!(mesh.edge_weight(1, 2), Some(DEFAULT_WEIGHT));

        mesh.reinforce_edge(1, 2, 2.5);
        assert_eq!(mesh.edge_weight(1, 2), Some(3.5));
        mesh.reinforce_edge(1, 2, 1_000.0);
        assert_eq!(mesh.edge_weight(1, 2), Some(MAX_WEIGHT));
        mesh.reinforce_edge(1, 2, -1_000.0);
        assert_eq!(mesh.edge_weight(1, 2), Some(MIN_WEIGHT));

        mesh.connect(1, 2, 8, 8 * SLOT_BYTES).unwrap();
        mesh.decay_edges(0.25);
        assert_eq!(mesh.edge_weight(1, 2), Some(0.25));

        mesh.disconnect(1, 2);
        assert_eq!(mesh.edge_weight(1, 2), None);
        mesh.connect(1, 2, 8, 8 * SLOT_BYTES).unwrap();
        mesh.reinforce_edge(1, 2, -0.5);
        assert_eq!(mesh.prune_edges_below(0.75), 1);
        assert_eq!(mesh.edge_count(), 0);
    }
}
