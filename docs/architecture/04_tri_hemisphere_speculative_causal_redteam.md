# 04 — Tri-Hemisphere Speculative, Causal & Red-Team Architecture

Implemented across `vveslin-neural`, `vveslin-symbolic`, `vveslin-causal`, and `vveslin-adversary`.

- **Right Hemisphere (`vveslin-neural`)**: `NeuralDrafter` quantizes projection weights into `QuantizedI8Matrix`, generates deterministic 1–8 step drafts (`draft_steps` / `draft_into_pool`), and supports partial prefix-preserving rollback (`redraft_from_step`).
- **Left Hemisphere (`vveslin-symbolic` + `vveslin-causal`)**: `BloomGate64` provides 0%-false-negative fast filtering; `SymbolicVerifier` maintains an $O(1)$ sub-proof cache, abstains (`AbstainedUnknown`) when ungrounded, enforces rules, writes Counter-Example Slots on step-$k$ failure, and prunes search trees with alpha-beta pruning. `CausalDag` rejects cycles and evaluates Pearl `do(X)` interventions and counterfactuals.
- **3rd Lobe (`vveslin-adversary`)**: `RedTeamLobe` audits plans under urgency-bounded round limits (`max_rounds_for_urgency`), blocks high-risk plans (anti-sycophancy), decays suspicion on false alarms, requires concrete `ExchangePool` counter-example slots (`validate_objection`), and logs to `FlightRecorder`.
