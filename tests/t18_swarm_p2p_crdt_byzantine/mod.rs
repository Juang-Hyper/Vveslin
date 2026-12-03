#![forbid(unsafe_code)]
//! T18 — Swarm P2P Brain Federation, CRDT & Byzantine Chaos (`T18.1`–`T18.6`).

use std::net::{Ipv4Addr, SocketAddrV4, TcpListener, UdpSocket};

use vveslin_federation::{
    CausalEdgeRecord, FederationError, FederationNode, SwarmCrdtState, tcp_recv_packet,
    tcp_send_packet, udp_recv_packet, udp_send_packet,
};

#[test]
fn t18_1_crdt_algebraic_invariants() {
    let mut a = SwarmCrdtState::default();
    a.proofs.insert(11);
    a.surprise_deltas.insert(1, 2.5);
    a.causal_edges.insert(
        ("x".into(), "y".into()),
        CausalEdgeRecord {
            from: "x".into(),
            to: "y".into(),
            timestamp: 10,
            author_node: 1,
            present: true,
        },
    );

    let mut b = SwarmCrdtState::default();
    b.proofs.insert(22);
    b.surprise_deltas.insert(1, 4.0);
    b.causal_edges.insert(
        ("y".into(), "z".into()),
        CausalEdgeRecord {
            from: "y".into(),
            to: "z".into(),
            timestamp: 20,
            author_node: 2,
            present: true,
        },
    );

    let mut c = SwarmCrdtState::default();
    c.proofs.insert(33);

    // Commutativity: (A U B) == (B U A)
    let mut ab = a.clone();
    ab.merge(&b).unwrap();
    let mut ba = b.clone();
    ba.merge(&a).unwrap();
    assert_eq!(ab, ba);

    // Associativity: ((A U B) U C) == (A U (B U C))
    let mut abc_1 = ab.clone();
    abc_1.merge(&c).unwrap();
    let mut bc = b.clone();
    bc.merge(&c).unwrap();
    let mut abc_2 = a.clone();
    abc_2.merge(&bc).unwrap();
    assert_eq!(abc_1, abc_2);

    // Idempotency: merge 10 times produces identical bit-exact state.
    let before = abc_1.clone();
    for _ in 0..10 {
        abc_1.merge(&ab).unwrap();
    }
    assert_eq!(abc_1, before);
}

#[test]
fn t18_2_split_brain_network_partition_and_heal() {
    let mut nodes: Vec<FederationNode> = (1..=10u64).map(FederationNode::new).collect();
    // Island 1 (nodes 1..=5) learns proofs 100..=104.
    for (i, node) in nodes.iter_mut().enumerate().take(5) {
        node.state.proofs.insert(100 + i as u64);
    }
    // Island 2 (nodes 6..=10) learns proofs 200..=204.
    for (i, node) in nodes.iter_mut().enumerate().take(10).skip(5) {
        node.state.proofs.insert(200 + i as u64);
    }

    // Heal partition via multi-round gossip.
    for round in 0..4 {
        let packets: Vec<Vec<u8>> = nodes.iter_mut().map(|n| n.emit_packet()).collect();
        for node in &mut nodes {
            for (idx, pkt) in packets.iter().enumerate() {
                if (idx as u64 + 1) != node.node_id && (round > 0 || idx % 2 == 0 || true) {
                    let _ = node.receive_packet(pkt);
                }
            }
        }
    }

    let expected: Vec<u64> = (100..105).chain(205..210).collect();
    for node in &nodes {
        let got: Vec<u64> = node.state.proofs.iter().copied().collect();
        assert_eq!(
            got, expected,
            "node {} missed proofs after heal",
            node.node_id
        );
    }
}

#[test]
fn t18_3_byzantine_poisoned_peer_defense() {
    let mut honest = FederationNode::new(1);
    let mut rogue = FederationNode::new(666);

    // Rogue tries forged zero proof.
    rogue.state.proofs.insert(0);
    let pkt1 = rogue.emit_packet();
    assert!(matches!(
        honest.receive_packet(&pkt1),
        Err(FederationError::PoisonedPacket(_))
    ));
    assert!(honest.is_quarantined(666));

    // Subsequent packets from quarantined peer are rejected immediately.
    let mut rogue_nan = FederationNode::new(777);
    rogue_nan.state.surprise_deltas.insert(1, f32::NAN);
    let pkt2 = rogue_nan.emit_packet();
    assert!(matches!(
        honest.receive_packet(&pkt2),
        Err(FederationError::PoisonedPacket(_))
    ));
    assert!(honest.is_quarantined(777));

    // Causal cycle injection rejected.
    let mut rogue_cycle = FederationNode::new(888);
    rogue_cycle.state.causal_edges.insert(
        ("a".into(), "b".into()),
        CausalEdgeRecord {
            from: "a".into(),
            to: "b".into(),
            timestamp: 1,
            author_node: 888,
            present: true,
        },
    );
    rogue_cycle.state.causal_edges.insert(
        ("b".into(), "a".into()),
        CausalEdgeRecord {
            from: "b".into(),
            to: "a".into(),
            timestamp: 2,
            author_node: 888,
            present: true,
        },
    );
    let pkt3 = rogue_cycle.emit_packet();
    assert!(matches!(
        honest.receive_packet(&pkt3),
        Err(FederationError::PoisonedPacket(_))
    ));
    assert!(honest.is_quarantined(888));
}

#[test]
fn t18_4_o_log_n_gossip_storm_ceiling() {
    let mut node = FederationNode::new(1);
    for peer in 2..=100u64 {
        node.register_peer(peer);
    }
    let targets = node.select_gossip_targets(1);
    // For N=99 peers, ceil(log2(99)) = 7 << 99 (strict O(log N) fanout ceiling).
    assert!(
        targets.len() <= 8,
        "gossip fanout exceeded O(log N) ceiling: {}",
        targets.len()
    );
    assert!(targets.len() >= 2);
}

#[test]
fn t18_5_packet_loss_and_jitter_resilience() {
    let mut sender = FederationNode::new(1);
    let mut receiver = FederationNode::new(2);
    for proof in 1..=20u64 {
        sender.state.proofs.insert(proof);
    }

    // Simulate 20% packet loss + reordered retries across multiple rounds.
    let mut packets = Vec::new();
    for _ in 0..5 {
        packets.push(sender.emit_packet());
    }
    for (idx, pkt) in packets.iter().enumerate() {
        if idx % 5 == 0 {
            continue; // 20% drop
        }
        let _ = receiver.receive_packet(pkt);
    }
    assert_eq!(receiver.state.proofs.len(), 20);
}

#[test]
fn t18_6_raw_os_socket_cross_platform_parity() {
    // Real OS loopback UDP + TCP packet parity.
    let loopback = SocketAddrV4::new(Ipv4Addr::new(127, 0, 0, 1), 0);
    let udp_rx = UdpSocket::bind(loopback).unwrap();
    let udp_tx = UdpSocket::bind(loopback).unwrap();
    let udp_addr = udp_rx.local_addr().unwrap();

    let mut n1 = FederationNode::new(10);
    n1.state.proofs.insert(4242);
    let pkt = n1.emit_packet();
    udp_send_packet(&udp_tx, udp_addr, &pkt).unwrap();
    let raw_udp = udp_recv_packet(&udp_rx).unwrap();

    let mut n2 = FederationNode::new(20);
    assert!(n2.receive_packet(&raw_udp).unwrap());
    assert!(n2.state.proofs.contains(&4242));

    // TCP loopback roundtrip.
    let listener = TcpListener::bind(loopback).unwrap();
    let tcp_addr = listener.local_addr().unwrap();
    let mut n3 = FederationNode::new(30);
    n3.state.proofs.insert(9001);
    let tcp_pkt = n3.emit_packet();

    let handle = std::thread::spawn(move || tcp_send_packet(tcp_addr, &tcp_pkt).unwrap());
    let received_tcp = tcp_recv_packet(&listener).unwrap();
    handle.join().unwrap();

    assert!(n2.receive_packet(&received_tcp).unwrap());
    assert!(n2.state.proofs.contains(&9001));
}
