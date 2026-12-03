# Vveslin (`v0.0.0`)

[![CI](https://github.com/xTanTHaix/Vveslin/actions/workflows/ci.yml/badge.svg)](https://github.com/xTanTHaix/Vveslin/actions/workflows/ci.yml)
[![CodeQL](https://github.com/xTanTHaix/Vveslin/actions/workflows/codeql.yml/badge.svg)](https://github.com/xTanTHaix/Vveslin/actions/workflows/codeql.yml)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/xTanTHaix/Vveslin/badge)](https://scorecard.dev/viewer?uri=github.com/xTanTHaix/Vveslin)

A zero-dependency Rust cognitive runtime, shared zero-copy exchange pool, and Python `ctypes` interface.

- **Version:** `v0.0.0` across all 27 workspace crates and `python/vveslin`
- **External Dependencies:** `0` external Rust crates (`std` / `core` + OS dynamic loading / mmap / sockets only), `0` third-party Python packages (`ctypes` + Python 3.12 standard library only)
- **Unsafe Code Policy:** `23 / 27` crates enforce `#![forbid(unsafe_code)]`; the `4` low-level/FFI/SIMD crates (`vveslin-os-sys`, `vveslin-ffi`, `vveslin-noodle`, `vveslin-tensor`) enforce `#![deny(clippy::undocumented_unsafe_blocks)]` with `// SAFETY:` invariants on every `unsafe` block

## Workspace Structure (27 Crates)

| Crate | Purpose | Safety Policy |
| :--- | :--- | :--- |
| `vveslin-os-sys` | Raw OS `RawMmap` & `DynamicLibrary` (`CreateFileMappingW`/`mmap`, `LoadLibraryW`/`dlopen`) | `deny(clippy::undocumented_unsafe_blocks)` |
| `vveslin-tensor` | Strided `Arc` NDArray, AVX2/scalar SIMD, Int4/Int8 quantization, `f32` surprise split | `deny(clippy::undocumented_unsafe_blocks)` |
| `vveslin-compiler` | E-Graph operator fusion (`MatMul -> AddBias -> Activation -> [QuantizeI8]`) | `forbid(unsafe_code)` |
| `vveslin-gpu` | Dynamic OpenCL/Vulkan probe via `vveslin-os-sys` with 1-tick CPU SIMD fallback | `forbid(unsafe_code)` |
| `vveslin-autograd` | Wengert-tape reverse-mode autograd & `f32` L2 surprise gradients | `forbid(unsafe_code)` |
| `vveslin-exchange` | Write-once immutable `ExchangePool` with epoch-based $O(1)$ bitmask recycling | `forbid(unsafe_code)` |
| `vveslin-cache` | 4KB `PagedAllocator`, SoA `CentralSurpriseCache`, and `LocalLobeCache` (no global flusher) | `forbid(unsafe_code)` |
| `vveslin-memory` | L3 `FastWeightMemory` (TTT + EWC), `InvariantGate`, `WalMmapStore`, `SleepConsolidator` | `forbid(unsafe_code)` |
| `vveslin-snapshot` | Canonical LE `.vveslin` binary snapshot format (CRC32) & additive `LoraAdapter` | `forbid(unsafe_code)` |
| `vveslin-noodle` | 64-byte cache-line aligned `SpscRing` mesh with TTL loop breaking & RAM caps | `deny(clippy::undocumented_unsafe_blocks)` |
| `vveslin-affect` | 5 neuromodulators, 10-bin rolling ECE calibration, anytime budget, damped homeostasis | `forbid(unsafe_code)` |
| `vveslin-c3` | 5-layer C3/HTN `GoalStack`, partial subtree replanning, priority inversion guard | `forbid(unsafe_code)` |
| `vveslin-neural` | Quantized `NeuralDrafter` (4–8 step speculative rollout & partial step-$k$ rollback) | `forbid(unsafe_code)` |
| `vveslin-symbolic` | `BloomGate64` (0% FN), `SymbolicVerifier`, $O(1)$ subproof cache, alpha-beta pruning | `forbid(unsafe_code)` |
| `vveslin-causal` | Acyclic `CausalDag` with Pearl `do(X)` interventions & counterfactual queries | `forbid(unsafe_code)` |
| `vveslin-adversary` | Internal `RedTeamLobe` with urgency-bounded debate, counter-example slots & replay log | `forbid(unsafe_code)` |
| `vveslin-world` | JEPA-style `WorldModel` with missing-modality masking & pre-action hazard blocking | `forbid(unsafe_code)` |
| `vveslin-analogy` | Canonical degree-signature `AnalogyEngine` & causal compatibility validation | `forbid(unsafe_code)` |
| `vveslin-experts` | `SparseRouter` (Top-K gating, entropy floor, predictive prefetch, shadow neurogenesis) | `forbid(unsafe_code)` |
| `vveslin-forge` | Gas-metered `RegisterVm` & `KernelForge` equivalence/bloat promotion gates | `forbid(unsafe_code)` |
| `vveslin-actuator` | `ActionBus` with capability allowlist, quotas, observation sanitization & audit receipts | `forbid(unsafe_code)` |
| `vveslin-bridge` | Sealed 6-state `SandboxBridge` + 3 Frontier Labs (EFE / Dreaming / Fractal kill switches) | `forbid(unsafe_code)` |
| `vveslin-federation` | P2P `FederationNode` over `std::net` UDP/TCP, CRDT join state, $O(\log N)$ gossip, Byzantine ban | `forbid(unsafe_code)` |
| `vveslin-heartbeat` | Out-of-band `HeartbeatBus` with 6-metric `LobePulse` & `RootCause` locator | `forbid(unsafe_code)` |
| `vveslin-recorder` | FNV-1a chain-hashed `FlightRecorder` ring log for deterministic replay | `forbid(unsafe_code)` |
| `vveslin-core` | `BrainRuntime` integrating all cognitive, memory, compute & watchdog subsystems | `forbid(unsafe_code)` |
| `vveslin-ffi` | C-ABI `cdylib` (`.dll`/`.so`) exporting opaque `VveslinBrainHandle` & `#[repr(C)]` structs | `deny(clippy::undocumented_unsafe_blocks)` |

## Verification & Quality Gates

Run the full local gate suite from the repository root:

```bash
python scripts/check_zero_dep.py
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --release -p vveslin-ffi
```

Run the Python stdlib `ctypes` integration tests against the compiled shared library:

```powershell
$env:VVESLIN_LIB_PATH = "$PWD\target\release\vveslin_ffi.dll"
$env:PYTHONPATH = "$PWD\python"
python -m unittest discover -s python/tests -p "test_*.py" -v
ruff check --select S python/
```

On Linux, set `VVESLIN_LIB_PATH="$PWD/target/release/libvveslin_ffi.so"`.

## Python Stdlib Usage

```python
from vveslin import Brain, TelemetryInspector

with Brain(dim=4, pool_capacity=64) as brain:
    goal_id = brain.add_goal("ExploreGrid", priority=80)
    step = brain.step([0.5, -0.25, 0.75, 0.1], grounded=True)
    snap = TelemetryInspector(brain).snapshot()
    print(goal_id, step.tick, step.verified, snap.replay_digest)
```

## Benchmarks & Documentation

- Architecture notes: [docs/architecture/](docs/architecture/01_master_hyper_scale_topology.md) and [docs/research/theory_references.md](docs/research/theory_references.md)
- Runnable Python C-ABI benchmark harness: `python benchmarks/run_all.py` (requires `vveslin-ffi` built and `VVESLIN_LIB_PATH` configured if outside `target/release`)
- Integration test suite (`t01`–`t22`): `tests/`
