# 03a — Paged SoA Cache, L3 TTT & Raw MMap WAL

Implemented in `crates/vveslin-cache`, `crates/vveslin-memory`, and `crates/vveslin-os-sys`.

- **No Global Flusher (`vveslin-cache`)**: `LocalLobeCache` promotes surprising victims (`insert_with_promotion`) into `CentralSurpriseCache` prior to eviction. `CentralSurpriseCache` stores metadata in Structure-of-Arrays vectors (`keys`, `freqs`, `surprises`, `last_ticks`, `page_ids`, `lengths`) backed by `PagedAllocator` (4KB `PAGE_SIZE` slots) and scores victims deterministically with `(alpha * ln(1 + freq) + beta * surprise) * exp(-lambda * age)`.
- **L3 Fast-Weight TTT (`vveslin-memory`)**: `FastWeightMemory` performs normalized delta-rule online updates with EWC anchor regularization (`consolidate_anchor`) and preemptible `SleepConsolidator`, guarded by `InvariantGate` against `NaN`/`Inf` and norm explosions.
- **Raw OS MMap WAL (`vveslin-os-sys` + `vveslin-memory`)**: `RawMmap` wraps `CreateFileMappingW`/`MapViewOfFile` (Windows) and `mmap`/`msync` (Unix). `WalMmapStore` writes CRC32-protected records and discards torn tails on recovery.
