# 07 — `.vveslin` Binary Snapshot & Hot-Swap LoRA Format

Implemented in `crates/vveslin-snapshot` (`#![forbid(unsafe_code)]`).

- **Canonical Little-Endian Layout**: `b"VVESLIN0"` magic + `u32` format version (`0x0000_0000`) + `tick` (`u64`) + `epoch` (`u64`) + `base_weights` + `fast_weights` + sorted `dirty_pages` + `loras` + trailing IEEE CRC32 checksum.
- **Bit-Exact Cross-OS Parity**: Deterministic dirty-page ordering and explicit `to_le_bytes`/`from_le_bytes` encoding yield identical bytes across Windows and Linux.
- **Atomic Persistence & Integrity**: `save_to_path` writes to a sibling `.vveslin.tmp` before rename; `decode` validates magic, version, and CRC32 so single-bit corruption is rejected.
- **Base-Weight Isolation**: `apply_lora_view` borrows `base_weights` immutably and adds `(alpha / rank) * B * A` into a new output buffer.
