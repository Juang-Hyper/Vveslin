# Theory & Engineering References

This document summarizes the foundational mechanisms implemented in `Vveslin v0.0.0` alongside their verification scopes and experimental boundaries.

1. **Epoch-Based Reclamation & Write-Once Slots (`vveslin-exchange`)**: Inspired by epoch-based memory reclamation (Fraser / Keir) adapted to a fixed-capacity `u64` bitmask pool with generation-tagged `SlotId`s to prevent ABA and use-after-recycle hazards.
2. **Surprise-Weighted Cache Retention (`vveslin-cache`)**: Combines logarithmic access frequency with gradient-derived surprise and exponential recency decay: $R_i(t) = (\alpha \ln(1 + \text{freq}_i) + \beta S_i) e^{-\lambda(t - t_{\text{last}})}$, avoiding global cache flushes.
3. **Test-Time Training & Elastic Weight Consolidation (`vveslin-memory`)**: Online normalized delta-rule fast weights paired with quadratic anchor pull (`ewc_lambda`) to bound catastrophic forgetting during continual updates.
4. **Expected Calibration Error & Neuromodulation (`vveslin-affect`)**: 10-bin empirical ECE tracking coupled to caution/urgency neuromodulators and damped homeostatic control.
5. **Structural Causal Models & `do(X)` Interventions (`vveslin-causal`)**: Graph surgery severing incoming edges to intervened variables to isolate direct causal effects from confounders, plus abduction-action-prediction counterfactuals.
6. **Speculative Drafting & Alpha-Beta Verification (`vveslin-neural`, `vveslin-symbolic`)**: 4–8 step quantized rollout paired with prefix-preserving partial rollback and alpha-beta game-tree pruning.
7. **State-Based CRDTs & Byzantine Filtering (`vveslin-federation`)**: Commutative/associative/idempotent join semilattices (G-Set, LWW-Element-Set, bounded max-join) gated by local CRC32, finite-value, and acyclicity verification.
8. **Experimental Frontier Labs (`vveslin-bridge::labs`, `vveslin-forge`, `vveslin-world`, `vveslin-analogy`)**: Active Inference EFE (15% latency kill switch), Counterfactual Dreaming (2% forgetting kill switch), Fractal Sub-Brains (30% overhead kill switch), JEPA-style latent rollouts, canonical degree-signature analogy lookup, and a gas-metered register VM. These experimental modules operate strictly behind sandboxed guards and automated regression gates.
