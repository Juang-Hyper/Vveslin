#![forbid(unsafe_code)]

//! Cross-crate integration tests for the Vveslin "noodle" data plane.
//!
//! Category t03 covers cache-line layout, wait-free SPSC linearizability,
//! dynamic terminal hot-plug, TTL loop breaking, RAM backpressure, and
//! synaptic plasticity convergence.
//!
//! Every test drives only the public `vveslin_noodle` surface:
//! `SpscRing`, `NoodleMessage`, `NoodleMesh`, `CacheAligned` and the
//! weight/slot constants.

use std::mem::{align_of, size_of};
use std::sync::Arc;
use std::thread;

use vveslin_noodle::{
    CacheAligned, DEFAULT_WEIGHT, MAX_WEIGHT, MIN_WEIGHT, NoodleError, NoodleMesh, NoodleMessage,
    SLOT_BYTES, SpscRing,
};

/// Ring capacity used by the mesh tests (must be a non-zero power of two).
const EDGE_CAPACITY: usize = 16;
/// Per-edge RAM budget that exactly covers `EDGE_CAPACITY` slots.
const EDGE_RAM: usize = EDGE_CAPACITY * SLOT_BYTES;

fn expect_ok<T>(result: Result<T, NoodleError>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("expected success, got {error}"),
    }
}

fn expect_err<T>(result: Result<T, NoodleError>) -> NoodleError {
    match result {
        Ok(_) => panic!("expected a noodle error, got success"),
        Err(error) => error,
    }
}

fn approx_eq(left: f32, right: f32) -> bool {
    (left - right).abs() <= 1e-5
}

/// Builds a mesh with the given terminal ids already registered.
fn mesh_with(ids: &[u32]) -> NoodleMesh {
    let mut mesh = NoodleMesh::new();
    for &id in ids {
        mesh.register_terminal(id);
    }
    mesh
}

#[test]
fn t3_1_cache_line_padding() {
    // The slot width is the cache line width; the ring and message layouts are
    // built on top of it.
    assert_eq!(SLOT_BYTES, 64);

    // `CacheAligned<T>` must push `T` onto its own cache line so independently
    // mutated slots never share one (false-sharing immunity).
    assert_eq!(align_of::<CacheAligned<u64>>(), SLOT_BYTES);
    assert_eq!(size_of::<CacheAligned<u64>>(), SLOT_BYTES);
    assert_eq!(align_of::<CacheAligned<u8>>(), SLOT_BYTES);
    assert_eq!(size_of::<CacheAligned<u8>>(), SLOT_BYTES);

    // The wrapper is a transparent carrier for the payload it owns.
    let padded = CacheAligned(0xDEAD_BEEF_u64);
    assert_eq!(padded.0, 0xDEAD_BEEF);

    // A message occupies exactly one slot and never straddles two cache lines
    // while a wait-free transfer moves it between producer and consumer.
    assert_eq!(size_of::<NoodleMessage>(), SLOT_BYTES);
    assert_eq!(align_of::<NoodleMessage>(), SLOT_BYTES);
}

#[test]
fn t3_2_waitfree_spsc_linearizability() {
    const MESSAGES: u64 = 50_000;

    // Capacity must be an exact power of two; degenerate values are rejected.
    assert_eq!(
        expect_err(SpscRing::new(0)),
        NoodleError::InvalidCapacity,
        "a zero-capacity ring must be rejected"
    );
    assert_eq!(
        expect_err(SpscRing::new(3)),
        NoodleError::InvalidCapacity,
        "a non-power-of-two ring must be rejected"
    );

    let ring = Arc::new(expect_ok(SpscRing::new(1024)));
    assert_eq!(ring.capacity(), 1024);
    assert!(ring.is_empty());
    assert!(!ring.is_full());
    assert_eq!(ring.len(), 0);

    // A TTL-free message can never enter a ring, even directly.
    assert_eq!(
        expect_err(ring.try_push(NoodleMessage::new(1, 2, 0))),
        NoodleError::TtlExpired
    );

    let producer = {
        let ring = Arc::clone(&ring);
        thread::spawn(move || {
            for sequence in 0..MESSAGES {
                let msg = NoodleMessage::new(1, 2, 4).with_seq(sequence);
                loop {
                    match ring.try_push(msg) {
                        Ok(()) => break,
                        // A bounded ring reporting `Full` is ordinary
                        // backpressure for the single producer.
                        Err(NoodleError::Full) => thread::yield_now(),
                        Err(other) => panic!("unexpected push error: {other}"),
                    }
                }
            }
        })
    };

    let consumer = {
        let ring = Arc::clone(&ring);
        thread::spawn(move || {
            let mut expected = 0u64;
            while expected < MESSAGES {
                match ring.try_pop() {
                    Some(message) => {
                        // FIFO order is the linearizability witness of the
                        // SPSC protocol: no reordering, no duplication.
                        assert_eq!(message.seq(), expected);
                        assert_eq!(message.slot_id, expected);
                        assert_eq!(message.ttl_hops, 4);
                        expected += 1;
                    }
                    // Empty while the producer catches up.
                    None => thread::yield_now(),
                }
            }
        })
    };

    producer.join().expect("producer thread panicked");
    consumer.join().expect("consumer thread panicked");

    // Everything was consumed and the ring reports a consistent final state.
    assert!(ring.is_empty());
    assert!(!ring.is_full());
    assert_eq!(ring.len(), 0);
    assert!(ring.try_pop().is_none());
}

#[test]
fn t3_3_dynamic_terminal_hotplug() {
    let mut mesh = NoodleMesh::new();
    assert_eq!(mesh.terminal_count(), 0);
    assert_eq!(mesh.edge_count(), 0);

    // Terminals are addressed by `u32`; registration is infallible and idempotent.
    mesh.register_terminal(1);
    mesh.register_terminal(2);
    mesh.register_terminal(3);
    mesh.register_terminal(4);
    mesh.register_terminal(5);
    assert_eq!(mesh.terminal_count(), 5);
    mesh.register_terminal(4);
    assert_eq!(mesh.terminal_count(), 5, "re-registering is a no-op");

    expect_ok(mesh.connect(1, 2, EDGE_CAPACITY, EDGE_RAM));
    expect_ok(mesh.connect(2, 3, EDGE_CAPACITY, EDGE_RAM));
    expect_ok(mesh.connect(4, 5, EDGE_CAPACITY, EDGE_RAM));
    assert_eq!(mesh.edge_count(), 3);

    // Unplug the terminal in the middle of a live path: exactly its incident
    // edges disappear, unrelated wiring survives.
    mesh.unregister_terminal(2);
    assert_eq!(mesh.terminal_count(), 4);
    assert_eq!(mesh.edge_count(), 1);
    assert_eq!(
        expect_err(mesh.send(1, 2, NoodleMessage::new(1, 2, 4))),
        NoodleError::UnknownEdge
    );
    assert_eq!(
        expect_err(mesh.send(2, 3, NoodleMessage::new(2, 3, 4))),
        NoodleError::UnknownEdge
    );
    // The surviving edge still carries traffic.
    expect_ok(mesh.send(4, 5, NoodleMessage::new(4, 5, 4).with_seq(9)));
    let delivered = expect_ok(mesh.recv(4, 5)).expect("surviving edge delivers");
    assert_eq!(delivered.seq(), 9);
    assert_eq!(delivered.ttl_hops, 3);

    // Hot-plug the same logical terminal back in and rebuild its edges.
    mesh.register_terminal(2);
    assert_eq!(mesh.terminal_count(), 5);
    assert_eq!(mesh.edge_count(), 1, "re-registration adds no edges");
    expect_ok(mesh.connect(1, 2, EDGE_CAPACITY, EDGE_RAM));
    expect_ok(mesh.connect(2, 3, EDGE_CAPACITY, EDGE_RAM));
    assert_eq!(mesh.edge_count(), 3);

    expect_ok(mesh.send(1, 2, NoodleMessage::new(1, 2, 4).with_seq(11)));
    let at_b = expect_ok(mesh.recv(1, 2)).expect("rewired edge delivers");
    assert_eq!(at_b.seq(), 11);

    // Unplugging an unknown id is harmless.
    mesh.unregister_terminal(4242);
    assert_eq!(mesh.terminal_count(), 5);
}

#[test]
fn t3_4_ttl_infinite_loop_breaker() {
    let mut mesh = mesh_with(&[1, 2, 3, 4]);

    // A three-hop forward path plus a return edge that closes the loop:
    // 1 -> 2 -> 3 -> 4 -> 1.
    expect_ok(mesh.connect(1, 2, EDGE_CAPACITY, EDGE_RAM));
    expect_ok(mesh.connect(2, 3, EDGE_CAPACITY, EDGE_RAM));
    expect_ok(mesh.connect(3, 4, EDGE_CAPACITY, EDGE_RAM));
    expect_ok(mesh.connect(4, 1, EDGE_CAPACITY, EDGE_RAM));
    assert_eq!(mesh.edge_count(), 4);

    // A zero-TTL message is rejected at the source, before the first hop.
    assert_eq!(
        expect_err(mesh.send(1, 2, NoodleMessage::new(1, 2, 0))),
        NoodleError::TtlExpired
    );

    // Hop 1: 1 -> 2 spends one unit of TTL.
    expect_ok(mesh.send(1, 2, NoodleMessage::new(1, 2, 3).with_seq(7)));
    let at_b = expect_ok(mesh.recv(1, 2)).expect("b receives");
    assert_eq!(at_b.seq(), 7);
    assert_eq!(at_b.ttl_hops, 2);

    // Hop 2: 2 -> 3.
    expect_ok(mesh.send(2, 3, at_b));
    let at_c = expect_ok(mesh.recv(2, 3)).expect("c receives");
    assert_eq!(at_c.ttl_hops, 1);

    // Hop 3: 3 -> 4 leaves no hops remaining.
    expect_ok(mesh.send(3, 4, at_c));
    let at_d = expect_ok(mesh.recv(3, 4)).expect("d receives");
    assert_eq!(at_d.ttl_hops, 0);

    // The spent message cannot be re-injected on the return edge, so the
    // physical cycle 4 -> 1 cannot carry it forever.
    assert_eq!(
        expect_err(mesh.send(4, 1, at_d)),
        NoodleError::TtlExpired,
        "an exhausted message must be refused"
    );

    // A TTL of one travels exactly one hop and then dies.
    expect_ok(mesh.send(1, 2, NoodleMessage::new(1, 2, 1).with_seq(8)));
    let single = expect_ok(mesh.recv(1, 2)).expect("single hop arrives");
    assert_eq!(single.ttl_hops, 0);
    assert_eq!(expect_err(mesh.send(2, 3, single)), NoodleError::TtlExpired);

    // Operating on an edge that does not exist is an explicit error, not a
    // silent drop.
    assert_eq!(expect_err(mesh.recv(1, 4)), NoodleError::UnknownEdge);
    assert_eq!(
        expect_err(mesh.send(1, 4, NoodleMessage::new(1, 4, 4))),
        NoodleError::UnknownEdge
    );

    // Both queues are empty, so the loop carried no residual traffic.
    assert!(expect_ok(mesh.recv(1, 2)).is_none());
    assert!(expect_ok(mesh.recv(2, 3)).is_none());
    assert!(expect_ok(mesh.recv(3, 4)).is_none());
    assert!(expect_ok(mesh.recv(4, 1)).is_none());
}

#[test]
fn t3_5_backpressure_ram_cap() {
    const CAP: usize = 4;
    const RAM: usize = CAP * SLOT_BYTES;

    // Connection-time budget checks.
    let mut tight = mesh_with(&[10, 11]);
    assert_eq!(
        expect_err(tight.connect(10, 11, CAP, RAM - 1)),
        NoodleError::BackpressureRamCap,
        "the edge budget is enforced in bytes, not slots"
    );
    assert_eq!(tight.edge_count(), 0, "a rejected connect wires nothing");
    assert_eq!(
        expect_err(tight.connect(10, 11, 0, RAM)),
        NoodleError::BackpressureRamCap,
        "zero capacity cannot be provisioned"
    );
    assert_eq!(
        expect_err(tight.connect(10, 11, 3, RAM)),
        NoodleError::InvalidCapacity,
        "non-power-of-two capacity is rejected by the ring"
    );
    assert_eq!(tight.edge_count(), 0);

    // Referencing an unregistered endpoint is reported with the terminal id.
    let mut lonely = NoodleMesh::new();
    lonely.register_terminal(20);
    assert_eq!(
        expect_err(lonely.connect(20, 21, CAP, RAM)),
        NoodleError::UnknownTerminal(21)
    );
    assert_eq!(
        expect_err(lonely.connect(22, 20, CAP, RAM)),
        NoodleError::UnknownTerminal(22)
    );

    // Run-time budget checks on a legitimately sized edge.
    let mut mesh = mesh_with(&[1, 2]);
    expect_ok(mesh.connect(1, 2, CAP, RAM));

    for seq in 0..CAP as u64 {
        expect_ok(mesh.send(1, 2, NoodleMessage::new(1, 2, 4).with_seq(seq)));
    }
    assert_eq!(
        expect_err(mesh.send(1, 2, NoodleMessage::new(1, 2, 4).with_seq(99))),
        NoodleError::BackpressureRamCap,
        "the RAM cap must reject the overflow enqueue"
    );

    // Draining one slot restores exactly one slot of budget.
    let drained = expect_ok(mesh.recv(1, 2)).expect("one message queued");
    assert_eq!(drained.seq(), 0);
    expect_ok(mesh.send(1, 2, NoodleMessage::new(1, 2, 4).with_seq(CAP as u64)));

    // FIFO preserved across the backpressure cycle.
    for seq in 1..=CAP as u64 {
        let msg = expect_ok(mesh.recv(1, 2)).expect("message queued");
        assert_eq!(msg.seq(), seq);
    }
    assert!(expect_ok(mesh.recv(1, 2)).is_none());

    // A rejected send leaves the queue unchanged: the next dequeue is still
    // the oldest accepted message.
    expect_ok(mesh.send(1, 2, NoodleMessage::new(1, 2, 4).with_seq(100)));
    expect_ok(mesh.send(1, 2, NoodleMessage::new(1, 2, 4).with_seq(101)));
    expect_ok(mesh.send(1, 2, NoodleMessage::new(1, 2, 4).with_seq(102)));
    expect_ok(mesh.send(1, 2, NoodleMessage::new(1, 2, 4).with_seq(103)));
    assert_eq!(
        expect_err(mesh.send(1, 2, NoodleMessage::new(1, 2, 4).with_seq(104))),
        NoodleError::BackpressureRamCap
    );
    assert_eq!(
        expect_ok(mesh.recv(1, 2)).expect("oldest message").seq(),
        100
    );
    assert_eq!(expect_ok(mesh.recv(1, 2)).expect("next message").seq(), 101);
    assert_eq!(
        expect_ok(mesh.recv(1, 2)).expect("third message").seq(),
        102
    );
    assert_eq!(
        expect_ok(mesh.recv(1, 2)).expect("fourth message").seq(),
        103
    );
    assert!(expect_ok(mesh.recv(1, 2)).is_none());
}

#[test]
fn t3_6_synaptic_plasticity_convergence() {
    // Weight constants define a closed, legal interval.
    assert_eq!(MIN_WEIGHT, 0.0);
    assert_eq!(MAX_WEIGHT, 10.0);
    const {
        assert!(DEFAULT_WEIGHT >= MIN_WEIGHT && DEFAULT_WEIGHT <= MAX_WEIGHT);
    };

    let mut mesh = mesh_with(&[1, 2, 3]);
    expect_ok(mesh.connect(1, 2, EDGE_CAPACITY, EDGE_RAM));
    expect_ok(mesh.connect(2, 3, EDGE_CAPACITY, EDGE_RAM));
    assert_eq!(mesh.edge_count(), 2);

    // New edges start at the default synaptic weight.
    let initial = mesh.edge_weight(1, 2).expect("fresh edge has a weight");
    assert!(approx_eq(initial, DEFAULT_WEIGHT));

    // Hebbian potentiation raises the weight monotonically toward the ceiling.
    mesh.reinforce_edge(1, 2, 2.0);
    let reinforced = mesh.edge_weight(1, 2).expect("edge still exists");
    assert!(reinforced > initial);
    assert!(approx_eq(reinforced, 3.0));

    // Repeated co-activation converges at MAX_WEIGHT and never overshoots.
    for _ in 0..64 {
        mesh.reinforce_edge(1, 2, 1.0);
        let weight = mesh.edge_weight(1, 2).expect("edge still exists");
        assert!(weight <= MAX_WEIGHT);
        assert!(weight >= MIN_WEIGHT);
    }
    let saturated = mesh.edge_weight(1, 2).expect("edge still exists");
    assert!(approx_eq(saturated, MAX_WEIGHT));

    // A single gross reinforcement is clamped, not propagated past the ceiling.
    mesh.reinforce_edge(1, 2, 1_000.0);
    assert!(approx_eq(
        mesh.edge_weight(1, 2).expect("edge still exists"),
        MAX_WEIGHT
    ));
    // Negative plasticity is clamped at the floor.
    mesh.reinforce_edge(1, 2, -1_000.0);
    assert!(approx_eq(
        mesh.edge_weight(1, 2).expect("edge still exists"),
        MIN_WEIGHT
    ));

    // Global decay scales every edge and stays inside the closed interval.
    mesh.reinforce_edge(1, 2, MAX_WEIGHT);
    mesh.reinforce_edge(2, 3, 4.0); // DEFAULT_WEIGHT + 4.0 == 5.0
    mesh.decay_edges(0.5);
    assert!(approx_eq(
        mesh.edge_weight(1, 2).expect("edge still exists"),
        5.0
    ));
    assert!(approx_eq(
        mesh.edge_weight(2, 3).expect("edge still exists"),
        2.5
    ));

    // Pruning removes only edges strictly below the threshold.
    mesh.reinforce_edge(1, 2, -MAX_WEIGHT); // back to the floor
    let pruned = mesh.prune_edges_below(1.0);
    assert_eq!(pruned, 1);
    assert_eq!(mesh.edge_count(), 1);
    assert_eq!(mesh.edge_weight(1, 2), None);
    assert!(approx_eq(
        mesh.edge_weight(2, 3).expect("strong edge survives"),
        2.5
    ));

    // Decay all the way down, then prune the remaining weak edge.
    mesh.decay_edges(0.0);
    assert!(approx_eq(
        mesh.edge_weight(2, 3).expect("edge still exists"),
        MIN_WEIGHT
    ));
    assert_eq!(mesh.prune_edges_below(MIN_WEIGHT + 0.1), 1);
    assert_eq!(mesh.edge_count(), 0);

    // Plasticity operations on absent edges are silent no-ops.
    mesh.reinforce_edge(1, 2, 5.0);
    mesh.decay_edges(0.5);
    assert_eq!(mesh.edge_weight(1, 2), None);
    assert_eq!(mesh.prune_edges_below(0.0), 0);
    assert_eq!(mesh.edge_count(), 0);
    assert_eq!(mesh.terminal_count(), 3);
}
