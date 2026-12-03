# 05 — C3/HTN Goal Planner, 4D World Model & Analogy Engine

Implemented across `vveslin-c3`, `vveslin-world`, and `vveslin-analogy`.

- **C3 / HTN (`vveslin-c3`)**: `GoalStack` decomposes missions across 5 layers (`Mission -> Strategy -> Tactic -> Subtask -> Primitive`), applies priority inheritance in `next_ready_goal` to prevent priority inversion, and supports `replan_subtree` without disrupting sibling branches.
- **4D Latent World Model (`vveslin-world`)**: `WorldModel` encodes partial multi-modal frames (`MultiModalFrame`), rolls out bounded latent trajectories (`imagine_rollout`), cuts horizons under high urgency (`horizon_for_urgency`), blocks hazardous actions before `ActionBus` execution (`imagine_and_act`), and adapts via `reality_correct`.
- **Cross-Domain Analogy (`vveslin-analogy`)**: `AnalogyEngine` indexes graphs by canonical degree signature (`canonical_signature`) for $O(1)$ lookup across 100k+ structures, checks causal compatibility against `CausalDag`, supports partial subgraph similarity transfer, and isolates failed analogies in `CentralSurpriseCache`.
