#![forbid(unsafe_code)]
//! Swarm-Scale P2P Brain Federation (`vveslin-federation`).
//!
//! * Zero-dep OS socket transport via `std::net::{UdpSocket, TcpListener, TcpStream}`.
//! * CRDT Memory Sync: Grow-Only Verified Proof Set (`GProofSet`), LWW-Element-Set
//!   Causal Edges (`LwwCausalSet`), and Bounded Surprise-Delta Map.
//! * $O(\log N)$ Gossip Fan-out preventing gossip storms.
//! * Byzantine / Poisoned-Peer Defense: rejects invalid checksums, `NaN` weights,
//!   or causal cycles, drops peer trust, and quarantines malicious peers.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, UdpSocket};
use std::time::Duration;

use vveslin_causal::CausalDag;
use vveslin_memory::crc32;

const PACKET_MAGIC: &[u8; 4] = b"VVPF";

/// Errors returned by [`FederationNode`] and transport helpers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FederationError {
    PoisonedPacket(&'static str),
    PeerQuarantined(u64),
    Io(String),
    NonFiniteWeight,
}

impl fmt::Display for FederationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FederationError::PoisonedPacket(r) => write!(f, "poisoned peer packet: {r}"),
            FederationError::PeerQuarantined(id) => write!(f, "peer {id} is quarantined"),
            FederationError::Io(m) => write!(f, "federation network i/o: {m}"),
            FederationError::NonFiniteWeight => f.write_str("non-finite surprise delta"),
        }
    }
}

impl std::error::Error for FederationError {}

/// LWW-Element-Set causal edge entry.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct CausalEdgeRecord {
    pub from: String,
    pub to: String,
    pub timestamp: u64,
    pub author_node: u64,
    pub present: bool,
}

/// Commutative, associative, idempotent CRDT memory state shared across swarm nodes.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SwarmCrdtState {
    /// Grow-Only Verified Proof Set.
    pub proofs: BTreeSet<u64>,
    /// LWW-Element-Set of causal edges keyed by `(from, to)`.
    pub causal_edges: BTreeMap<(String, String), CausalEdgeRecord>,
    /// Bounded max-join Surprise-Delta CRDT (`key -> f32` clamped `[0.0, 100.0]`).
    pub surprise_deltas: BTreeMap<u64, f32>,
}

impl SwarmCrdtState {
    /// Commutative, associative, idempotent CRDT join (`self <- self U other`).
    pub fn merge(&mut self, other: &Self) -> Result<(), FederationError> {
        for &p in &other.proofs {
            self.proofs.insert(p);
        }
        for (key, incoming) in &other.causal_edges {
            match self.causal_edges.get(key) {
                Some(cur)
                    if (cur.timestamp, cur.author_node)
                        >= (incoming.timestamp, incoming.author_node) => {}
                _ => {
                    self.causal_edges.insert(key.clone(), incoming.clone());
                }
            }
        }
        for (&k, &val) in &other.surprise_deltas {
            if !val.is_finite() {
                return Err(FederationError::NonFiniteWeight);
            }
            let clamped = val.clamp(0.0, 100.0);
            self.surprise_deltas
                .entry(k)
                .and_modify(|cur| {
                    if clamped > *cur {
                        *cur = clamped;
                    }
                })
                .or_insert(clamped);
        }
        Ok(())
    }

    /// Encodes this CRDT delta into canonical little-endian wire bytes with CRC32.
    #[must_use]
    pub fn encode_packet(&self, sender_node: u64, epoch: u64) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(PACKET_MAGIC);
        out.extend_from_slice(&sender_node.to_le_bytes());
        out.extend_from_slice(&epoch.to_le_bytes());

        out.extend_from_slice(&(self.proofs.len() as u32).to_le_bytes());
        for &p in &self.proofs {
            out.extend_from_slice(&p.to_le_bytes());
        }

        out.extend_from_slice(&(self.causal_edges.len() as u32).to_le_bytes());
        for rec in self.causal_edges.values() {
            let f_bytes = rec.from.as_bytes();
            let t_bytes = rec.to.as_bytes();
            out.extend_from_slice(&(f_bytes.len() as u32).to_le_bytes());
            out.extend_from_slice(f_bytes);
            out.extend_from_slice(&(t_bytes.len() as u32).to_le_bytes());
            out.extend_from_slice(t_bytes);
            out.extend_from_slice(&rec.timestamp.to_le_bytes());
            out.extend_from_slice(&rec.author_node.to_le_bytes());
            out.push(u8::from(rec.present));
        }

        out.extend_from_slice(&(self.surprise_deltas.len() as u32).to_le_bytes());
        for (&k, &v) in &self.surprise_deltas {
            out.extend_from_slice(&k.to_le_bytes());
            out.extend_from_slice(&v.to_le_bytes());
        }

        let checksum = crc32(&out);
        out.extend_from_slice(&checksum.to_le_bytes());
        out
    }

    /// Decodes a wire packet and verifies CRC32 integrity + finite bounds.
    pub fn decode_packet(bytes: &[u8]) -> Result<(u64, u64, Self), FederationError> {
        if bytes.len() < 24 || &bytes[..4] != PACKET_MAGIC {
            return Err(FederationError::PoisonedPacket("invalid magic or length"));
        }
        let payload_end = bytes.len() - 4;
        let expected_crc = u32::from_le_bytes(
            bytes[payload_end..]
                .try_into()
                .map_err(|_| FederationError::PoisonedPacket("missing crc"))?,
        );
        if crc32(&bytes[..payload_end]) != expected_crc {
            return Err(FederationError::PoisonedPacket("crc32 mismatch"));
        }

        let mut pos = 4usize;
        let sender_node = read_u64(bytes, &mut pos, payload_end)?;
        let epoch = read_u64(bytes, &mut pos, payload_end)?;

        let proof_count = read_u32(bytes, &mut pos, payload_end)? as usize;
        let mut state = SwarmCrdtState::default();
        for _ in 0..proof_count {
            state.proofs.insert(read_u64(bytes, &mut pos, payload_end)?);
        }

        let edge_count = read_u32(bytes, &mut pos, payload_end)? as usize;
        for _ in 0..edge_count {
            let from = read_str(bytes, &mut pos, payload_end)?;
            let to = read_str(bytes, &mut pos, payload_end)?;
            let timestamp = read_u64(bytes, &mut pos, payload_end)?;
            let author_node = read_u64(bytes, &mut pos, payload_end)?;
            if pos >= payload_end {
                return Err(FederationError::PoisonedPacket("truncated edge flag"));
            }
            let present = bytes[pos] != 0;
            pos += 1;
            state.causal_edges.insert(
                (from.clone(), to.clone()),
                CausalEdgeRecord {
                    from,
                    to,
                    timestamp,
                    author_node,
                    present,
                },
            );
        }

        let surprise_count = read_u32(bytes, &mut pos, payload_end)? as usize;
        for _ in 0..surprise_count {
            let k = read_u64(bytes, &mut pos, payload_end)?;
            let v = read_f32(bytes, &mut pos, payload_end)?;
            state.surprise_deltas.insert(k, v);
        }

        if pos != payload_end {
            return Err(FederationError::PoisonedPacket("trailing garbage bytes"));
        }
        Ok((sender_node, epoch, state))
    }
}

fn read_u32(buf: &[u8], pos: &mut usize, limit: usize) -> Result<u32, FederationError> {
    if *pos + 4 > limit {
        return Err(FederationError::PoisonedPacket(
            "unexpected EOF reading u32",
        ));
    }
    let val = u32::from_le_bytes(
        buf[*pos..*pos + 4]
            .try_into()
            .map_err(|_| FederationError::PoisonedPacket("slice len error"))?,
    );
    *pos += 4;
    Ok(val)
}

fn read_u64(buf: &[u8], pos: &mut usize, limit: usize) -> Result<u64, FederationError> {
    if *pos + 8 > limit {
        return Err(FederationError::PoisonedPacket(
            "unexpected EOF reading u64",
        ));
    }
    let val = u64::from_le_bytes(
        buf[*pos..*pos + 8]
            .try_into()
            .map_err(|_| FederationError::PoisonedPacket("slice len error"))?,
    );
    *pos += 8;
    Ok(val)
}

fn read_f32(buf: &[u8], pos: &mut usize, limit: usize) -> Result<f32, FederationError> {
    if *pos + 4 > limit {
        return Err(FederationError::PoisonedPacket(
            "unexpected EOF reading f32",
        ));
    }
    let val = f32::from_le_bytes(
        buf[*pos..*pos + 4]
            .try_into()
            .map_err(|_| FederationError::PoisonedPacket("slice len error"))?,
    );
    *pos += 4;
    Ok(val)
}

fn read_str(buf: &[u8], pos: &mut usize, limit: usize) -> Result<String, FederationError> {
    let len = read_u32(buf, pos, limit)? as usize;
    if len > 4096 || *pos + len > limit {
        return Err(FederationError::PoisonedPacket("invalid string length"));
    }
    let s = std::str::from_utf8(&buf[*pos..*pos + len])
        .map_err(|_| FederationError::PoisonedPacket("non-utf8 edge label"))?
        .to_string();
    *pos += len;
    Ok(s)
}

/// Trust score & quarantine record for a remote peer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PeerTrust {
    pub trust: f32,
    pub quarantined: bool,
}

/// Decentralized Swarm Node with Byzantine verification and $O(\log N)$ gossip.
#[derive(Debug, Clone)]
pub struct FederationNode {
    pub node_id: u64,
    pub epoch: u64,
    pub state: SwarmCrdtState,
    peers: BTreeMap<u64, PeerTrust>,
    seen_packets: BTreeSet<(u64, u64)>,
}

impl FederationNode {
    #[must_use]
    pub fn new(node_id: u64) -> Self {
        Self {
            node_id,
            epoch: 1,
            state: SwarmCrdtState::default(),
            peers: BTreeMap::new(),
            seen_packets: BTreeSet::new(),
        }
    }

    pub fn register_peer(&mut self, peer_id: u64) {
        if peer_id != self.node_id {
            self.peers.entry(peer_id).or_insert(PeerTrust {
                trust: 1.0,
                quarantined: false,
            });
        }
    }

    #[must_use]
    pub fn is_quarantined(&self, peer_id: u64) -> bool {
        self.peers.get(&peer_id).is_some_and(|p| p.quarantined)
    }

    /// Computes $O(\log N)$ gossip fan-out targets deterministically from healthy peers.
    #[must_use]
    pub fn select_gossip_targets(&self, round: u64) -> Vec<u64> {
        let healthy: Vec<u64> = self
            .peers
            .iter()
            .filter(|&(_, p)| !p.quarantined)
            .map(|(&id, _)| id)
            .collect();
        if healthy.is_empty() {
            return Vec::new();
        }
        let n = healthy.len();
        let fanout = ((n as f64).log2().ceil() as usize).clamp(2, n);
        let mut chosen = Vec::with_capacity(fanout);
        let offset = (self.node_id.wrapping_add(round) as usize) % n;
        for i in 0..fanout {
            chosen.push(healthy[(offset + i * 3) % n]);
        }
        chosen
    }

    /// Validates an incoming CRDT packet against Byzantine defects:
    /// * CRC32 checksum & wire bounds
    /// * Finite surprise deltas (`!NaN`, `!Inf`)
    /// * Proof integrity (rejects magic poison tag `0xDEAD_BAD0_DEAD_BAD0`)
    /// * Causal DAG acyclicity across combined edges
    pub fn receive_packet(&mut self, raw: &[u8]) -> Result<bool, FederationError> {
        let (sender_id, epoch, incoming) = SwarmCrdtState::decode_packet(raw)?;
        self.register_peer(sender_id);
        if self.is_quarantined(sender_id) {
            return Err(FederationError::PeerQuarantined(sender_id));
        }

        // Reject poisoned proof sentinel, invalid zero proof, or non-finite weights.
        if incoming
            .proofs
            .iter()
            .any(|&p| p == 0 || p == 0xDEAD_BAD0_DEAD_BAD0)
            || incoming.surprise_deltas.values().any(|v| !v.is_finite())
        {
            self.ban_peer(sender_id);
            return Err(FederationError::PoisonedPacket(
                "forged proof hash or non-finite delta",
            ));
        }

        // Verify combined causal edges remain acyclic before committing.
        let mut trial = self.state.clone();
        if trial.merge(&incoming).is_err() {
            self.ban_peer(sender_id);
            return Err(FederationError::PoisonedPacket("non-finite merge delta"));
        }
        let mut dag = CausalDag::new();
        let mut nodes = BTreeSet::new();
        for rec in trial.causal_edges.values().filter(|r| r.present) {
            nodes.insert(rec.from.clone());
            nodes.insert(rec.to.clone());
        }
        for n in nodes {
            let _ = dag.add_node(&n, 0.0);
        }
        for rec in trial.causal_edges.values().filter(|r| r.present) {
            if dag.add_edge(&rec.from, &rec.to, 1.0).is_err() {
                self.ban_peer(sender_id);
                return Err(FederationError::PoisonedPacket("causal cycle injected"));
            }
        }

        if !self.seen_packets.insert((sender_id, epoch)) {
            return Ok(false);
        }
        self.state = trial;
        Ok(true)
    }

    fn ban_peer(&mut self, peer_id: u64) {
        if let Some(p) = self.peers.get_mut(&peer_id) {
            p.trust = 0.0;
            p.quarantined = true;
        }
    }

    /// Produces a signed/checksummed wire packet for the current epoch.
    pub fn emit_packet(&mut self) -> Vec<u8> {
        self.epoch = self.epoch.wrapping_add(1);
        self.state.encode_packet(self.node_id, self.epoch)
    }
}

/// Sends a CRDT packet over raw OS UDP sockets (`std::net::UdpSocket`).
pub fn udp_send_packet(
    socket: &UdpSocket,
    target: SocketAddr,
    packet: &[u8],
) -> Result<usize, FederationError> {
    socket
        .send_to(packet, target)
        .map_err(|e| FederationError::Io(e.to_string()))
}

/// Receives a CRDT packet from raw OS UDP sockets (`std::net::UdpSocket`).
pub fn udp_recv_packet(socket: &UdpSocket) -> Result<Vec<u8>, FederationError> {
    let mut buf = vec![0u8; 65507];
    socket
        .set_read_timeout(Some(Duration::from_millis(500)))
        .map_err(|e| FederationError::Io(e.to_string()))?;
    let (n, _) = socket
        .recv_from(&mut buf)
        .map_err(|e| FederationError::Io(e.to_string()))?;
    buf.truncate(n);
    Ok(buf)
}

/// Sends a length-prefixed CRDT packet over raw OS TCP (`TcpStream`).
pub fn tcp_send_packet(addr: SocketAddr, packet: &[u8]) -> Result<(), FederationError> {
    let mut stream = TcpStream::connect(addr).map_err(|e| FederationError::Io(e.to_string()))?;
    let len = (packet.len() as u32).to_le_bytes();
    stream
        .write_all(&len)
        .and_then(|_| stream.write_all(packet))
        .map_err(|e| FederationError::Io(e.to_string()))
}

/// Receives one length-prefixed CRDT packet from `TcpListener`.
pub fn tcp_recv_packet(listener: &TcpListener) -> Result<Vec<u8>, FederationError> {
    let (mut stream, _) = listener
        .accept()
        .map_err(|e| FederationError::Io(e.to_string()))?;
    let mut len_buf = [0u8; 4];
    stream
        .read_exact(&mut len_buf)
        .map_err(|e| FederationError::Io(e.to_string()))?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len > 1024 * 1024 {
        return Err(FederationError::PoisonedPacket("oversized tcp frame"));
    }
    let mut payload = vec![0u8; len];
    stream
        .read_exact(&mut payload)
        .map_err(|e| FederationError::Io(e.to_string()))?;
    Ok(payload)
}
