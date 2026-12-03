# 02 — Noodle String Wait-Free Protocol

Implemented in `crates/vveslin-noodle` (`#![deny(clippy::undocumented_unsafe_blocks)]`).

- **Cache-Line Padding**: `CacheAligned<T>` and `NoodleMessage` (`SLOT_BYTES = 64`) are `#[repr(C, align(64))]` to eliminate false sharing between producer `head` and consumer `tail` atomics in `SpscRing`.
- **Acquire/Release SPSC Ring**: `SpscRing` enforces power-of-two capacity, bounded `UnsafeCell<MaybeUninit<NoodleMessage>>` slots, and single-producer/single-consumer ownership invariants.
- **Mesh Controls (`NoodleMesh`)**: Supports dynamic terminal registration/unregistration, `ttl_hops` loop breaking (`TtlExpired`), per-edge `max_ram_bytes` backpressure (`BackpressureRamCap`), and Hebbian edge weight reinforcement/decay/pruning.
