# 01 — Master Hyper-Scale Topology

`Vveslin` (`v0.0.0`) is organized as a 27-crate pure-Rust workspace with zero external crate dependencies (`std` / `core` only) paired with a 100% stdlib Python `ctypes` wrapper (`python/vveslin`).

## Core Planes
1. **Control & Entry (`vveslin-ffi`, `vveslin-core`, `vveslin-c3`, `vveslin-affect`)**: Exposes opaque C-ABI handles (`VveslinBrainHandle`) driving `BrainRuntime`, 5-layer C3/HTN goal decomposition (`GoalStack`), and 5-axis neuromodulators with rolling M=10 ECE calibration (`AffectEngine`).
2. **Tri-Hemisphere Cognitive Plane (`vveslin-neural`, `vveslin-symbolic`, `vveslin-causal`, `vveslin-adversary`, `vveslin-exchange`)**: Coordinates speculative drafting (`NeuralDrafter`), symbolic verification (`SymbolicVerifier` + `BloomGate64`), Pearl `do(X)` interventions (`CausalDag`), and red-team counter-example critique (`RedTeamLobe`) over write-once immutable slots (`ExchangePool`).
3. **Heterogeneous Compute (`vveslin-tensor`, `vveslin-compiler`, `vveslin-gpu`, `vveslin-autograd`)**: Combines AVX2/scalar SIMD kernels, Int4/Int8 quantization with `f32` surprise gradient separation, E-Graph operator fusion (`EGraphOptimizer`), and dynamic OpenCL/Vulkan probing (`GpuComputeBackend`) with 1-tick CPU fallback.
4. **Memory, Snapshots & Federation (`vveslin-os-sys`, `vveslin-cache`, `vveslin-memory`, `vveslin-snapshot`, `vveslin-federation`)**: Implements 4KB paged SoA Surprise-LRU, L3 fast-weight TTT + WAL-MMap, `.vveslin` LE snapshots with additive LoRA adapters, and raw UDP/TCP CRDT gossip with Byzantine peer quarantine.
5. **Sandbox, World, Analogy & Forge (`vveslin-bridge`, `vveslin-actuator`, `vveslin-world`, `vveslin-analogy`, `vveslin-forge`, `vveslin-heartbeat`, `vveslin-recorder`)**: Enforces sealed 6-state FSM isolation, JEPA latent rollouts, canonical graph isomorphism lookup, a gas-metered register VM, out-of-band 6-metric heartbeat diagnosis, and FNV-1a chained flight replay.
