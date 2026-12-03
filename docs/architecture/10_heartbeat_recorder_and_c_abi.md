# 10 — Out-of-Band Heartbeat, Flight Recorder & C-ABI / Python FFI

Implemented across `vveslin-heartbeat`, `vveslin-recorder`, `vveslin-core`, `vveslin-ffi`, and `python/vveslin/`.

- **Out-of-Band Watchdog (`vveslin-heartbeat`)**: `HeartbeatBus` tracks 6 metrics per lobe (`latency_us`, `queue_depth`, `error_rate`, `surprise_level`, `memory_bytes`, `last_tick`) using an atomic clock and poison-recovering `RwLock`, classifying `Healthy`, `Degraded`, `Stalled`, and 6 distinct `RootCause` variants.
- **Flight Recorder (`vveslin-recorder`)**: `FlightRecorder` stores events in a fixed-capacity ring with 64-bit FNV-1a chain hashes (`GENESIS_HASH`) supporting `verify_full_from_genesis`, wrap-around integrity checks, and `replay_digest`.
- **C-ABI & Python `ctypes` (`vveslin-ffi` + `python/vveslin/`)**: `vveslin_ffi` compiles to a `cdylib` (`.dll`/`.so`) exporting `vveslin_abi_version`, `vveslin_abi_handshake` (verifying magic `0x5656_4553`, version `0.0.0`, and `#[repr(C)]` struct sizes), opaque `VveslinBrainHandle` lifecycle, `vveslin_brain_step`, `vveslin_brain_add_goal`, `vveslin_brain_telemetry`, snapshot save/load, and replay digest queries. `python/vveslin/` uses 100% Python 3.12 stdlib `ctypes`.
