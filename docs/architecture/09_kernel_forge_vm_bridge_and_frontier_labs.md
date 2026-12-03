# 09 — Kernel Forge VM, Experimental Bridge & Frontier Labs

Implemented across `vveslin-forge`, `vveslin-bridge`, `vveslin-experts`, and `vveslin-actuator`.

- **Sealed FSM (`vveslin-bridge`)**: `SandboxState` models 6 states (`Uninit`, `Active`, `Degraded`, `Quarantined`, `HalfOpenProbe`, `SleepConsolidating`) with an exhaustive `step` transition table and zero ghost states. `SandboxBridge` adds panic containment (`catch_unwind`), hard timeout enforcement, poisoned payload checks, and Shadow-to-Canary promotion gates.
- **Frontier Labs (`vveslin-bridge::labs`)**:
  - `ActiveInferenceEfeLab`: 15% latency overhead kill switch.
  - `CounterfactualDreamingLab`: 2% hold-out forgetting kill switch.
  - `FractalSubBrainLab`: 30% overhead kill switch.
- **Gas-Metered Register VM (`vveslin-forge`)**: `RegisterVm` provides 8 `i64` registers and 64 scratch slots, bounds-checks all opcodes/registers/addresses, and halts infinite loops via a strict instruction gas meter (`VmError::GasExhausted`). `KernelForge` gates promotion on symbolic equivalence, bloat caps, and non-regression.
- **Sandboxed Actuator (`vveslin-actuator`)**: `ActionBus` enforces tool allowlists, per-tool quotas, observation sanitization, closed-loop reward updates, and 100% immutable `ActionReceipt` logs.
