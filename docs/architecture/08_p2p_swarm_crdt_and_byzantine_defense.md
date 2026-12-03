# 08 — P2P Swarm Federation, CRDT Sync & Byzantine Defense

Implemented in `crates/vveslin-federation` (`#![forbid(unsafe_code)]`).

- **Zero-Dep Transport**: Uses `std::net::{UdpSocket, TcpListener, TcpStream}` with length/CRC32-framed little-endian packets (`VVPF`).
- **CRDT State (`SwarmCrdtState`)**: Combines a Grow-Only Proof Set (`BTreeSet<u64>`), LWW-Element-Set Causal Edges (`(timestamp, author_node)` tie-breaker), and a bounded max-join Surprise-Delta map (`[0.0, 100.0]`).
- **$O(\log N)$ Gossip**: `select_gossip_targets` picks `ceil(log2(N)).clamp(2, N)` healthy peers per round.
- **Byzantine Defense**: `receive_packet` verifies packet CRC32, rejects forged proof hashes (`0`, `0xDEAD_BAD0_DEAD_BAD0`) and `NaN`/`Inf` surprise deltas, checks combined causal edges for cycles via `CausalDag`, and quarantines offending senders.
