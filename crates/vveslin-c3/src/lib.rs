#![forbid(unsafe_code)]
//! C3 / HTN Hierarchical Goal Stack with 5-layer decomposition, mid-flight
//! partial replanning, and a priority inversion guard.
//!
//! Layers (0..=4):
//!   0 – Mission      (highest)
//!   1 – Strategy
//!   2 – Tactic
//!   3 – Subtask
//!   4 – Primitive    (lowest, executable)
//!
//! The priority inversion guard ensures that when a high-priority goal depends
//! on a lower-priority incomplete child (or blocker), that dependency inherits
//! the effective priority of the highest dependent, so low-priority background
//! work never starves a high-priority mission.

use std::collections::HashMap;
use std::sync::Arc;

use vveslin_exchange::{ExchangeError, ExchangePool, SlotId};

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Errors produced by the C3 goal stack.
#[derive(Debug, Clone, PartialEq)]
pub enum C3Error {
    /// The requested layer is out of the valid range `0..=4`.
    InvalidLayer(u8),
    /// A goal with the given id does not exist.
    UnknownGoal(u64),
    /// The goal is not in a state that allows the requested operation.
    InvalidState(String),
    /// The parent goal referenced does not exist.
    ParentNotFound(u64),
    /// The exchange pool returned an error.
    Exchange(ExchangeError),
}

impl std::fmt::Display for C3Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            C3Error::InvalidLayer(l) => write!(f, "invalid goal layer {l}, must be 0..=4"),
            C3Error::UnknownGoal(id) => write!(f, "unknown goal id {id}"),
            C3Error::InvalidState(msg) => write!(f, "invalid goal state: {msg}"),
            C3Error::ParentNotFound(id) => write!(f, "parent goal {id} not found"),
            C3Error::Exchange(e) => write!(f, "exchange error: {e}"),
        }
    }
}

impl std::error::Error for C3Error {}

impl From<ExchangeError> for C3Error {
    fn from(e: ExchangeError) -> Self {
        C3Error::Exchange(e)
    }
}

// ---------------------------------------------------------------------------
// Goal layer
// ---------------------------------------------------------------------------

/// The five layers of the C3 goal hierarchy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GoalLayer {
    /// Layer 0 – highest: the overall mission.
    Mission = 0,
    /// Layer 1 – strategic direction.
    Strategy = 1,
    /// Layer 2 – tactical approach.
    Tactic = 2,
    /// Layer 3 – subtask.
    Subtask = 3,
    /// Layer 4 – primitive action (lowest, directly executable).
    Primitive = 4,
}

impl GoalLayer {
    /// Returns the numeric value `0..=4`.
    pub fn as_u8(self) -> u8 {
        self as u8
    }

    /// Construct from a `u8`, returning `None` if out of range.
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(GoalLayer::Mission),
            1 => Some(GoalLayer::Strategy),
            2 => Some(GoalLayer::Tactic),
            3 => Some(GoalLayer::Subtask),
            4 => Some(GoalLayer::Primitive),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Goal status
// ---------------------------------------------------------------------------

/// Lifecycle status of a goal node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GoalStatus {
    /// Created but not yet active.
    Pending,
    /// Currently being worked on.
    Active,
    /// Successfully completed.
    Completed,
    /// Failed and not replanned.
    Failed,
    /// Failed but replaced by a replanned subtree.
    Replanned,
}

// ---------------------------------------------------------------------------
// Goal node
// ---------------------------------------------------------------------------

/// A single node in the C3 goal hierarchy.
#[derive(Debug, Clone)]
pub struct GoalNode {
    /// Unique identifier for this goal.
    pub id: u64,
    /// Layer in the hierarchy (`0..=4`).
    pub layer: u8,
    /// Priority (higher = more important).
    pub priority: u32,
    /// Optional parent goal id.
    pub parent: Option<u64>,
    /// Current lifecycle status.
    pub status: GoalStatus,
    /// Human-readable description.
    pub description: String,
    /// Children of this goal (ordered by creation).
    pub children: Vec<u64>,
}

impl GoalNode {
    /// True if this goal is still actionable (pending or active).
    pub fn is_actionable(&self) -> bool {
        matches!(self.status, GoalStatus::Pending | GoalStatus::Active)
    }

    /// True if this goal is in a terminal state.
    pub fn is_terminal(&self) -> bool {
        matches!(
            self.status,
            GoalStatus::Completed | GoalStatus::Failed | GoalStatus::Replanned
        )
    }
}

// ---------------------------------------------------------------------------
// Goal stack
// ---------------------------------------------------------------------------

/// The C3 hierarchical goal stack.
///
/// Maintains a flat `HashMap` of all goal nodes keyed by `id`. The hierarchy
/// is encoded via `parent` and `children` fields.
#[derive(Debug, Clone)]
pub struct GoalStack {
    /// All goals, keyed by id.
    goals: HashMap<u64, GoalNode>,
    /// Monotonically increasing id counter.
    next_id: u64,
}

impl GoalStack {
    /// Creates an empty goal stack.
    pub fn new() -> Self {
        Self {
            goals: HashMap::new(),
            next_id: 1,
        }
    }

    /// Allocates and returns a fresh id.
    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    /// Returns a reference to a goal by id.
    pub fn get(&self, id: u64) -> Option<&GoalNode> {
        self.goals.get(&id)
    }

    /// Returns a mutable reference to a goal by id.
    pub fn get_mut(&mut self, id: u64) -> Option<&mut GoalNode> {
        self.goals.get_mut(&id)
    }

    /// Returns an iterator over all goals.
    pub fn iter(&self) -> impl Iterator<Item = &GoalNode> {
        self.goals.values()
    }

    /// Number of goals in the stack.
    pub fn len(&self) -> usize {
        self.goals.len()
    }

    /// True when the stack is empty.
    pub fn is_empty(&self) -> bool {
        self.goals.is_empty()
    }

    // -----------------------------------------------------------------------
    // 5-layer decomposition
    // -----------------------------------------------------------------------

    /// Creates a complete 5-layer chain from Mission (0) down to Primitive (4).
    ///
    /// Each layer is linked as parent of the next. All goals share the same
    /// `base_priority`. Returns the ids of the five created goals in order
    /// `[mission, strategy, tactic, subtask, primitive]`.
    pub fn decompose_5_layers(
        &mut self,
        mission_name: &str,
        base_priority: u32,
    ) -> Result<Vec<u64>, C3Error> {
        let layer_names = ["Mission", "Strategy", "Tactic", "Subtask", "Primitive"];
        let mut ids = Vec::with_capacity(5);
        let mut parent: Option<u64> = None;

        for (layer, name) in layer_names.iter().enumerate() {
            let desc = if layer == 0 {
                mission_name.to_string()
            } else {
                format!("{name} for {mission_name}")
            };
            let id = self.push_goal(layer as u8, base_priority, parent, &desc)?;
            ids.push(id);
            parent = Some(id);
        }

        Ok(ids)
    }

    // -----------------------------------------------------------------------
    // Push goal
    // -----------------------------------------------------------------------

    /// Pushes a new goal node onto the stack.
    ///
    /// `layer` must be `0..=4`. If `parent` is `Some`, the parent must exist.
    pub fn push_goal(
        &mut self,
        layer: u8,
        priority: u32,
        parent: Option<u64>,
        desc: &str,
    ) -> Result<u64, C3Error> {
        if GoalLayer::from_u8(layer).is_none() {
            return Err(C3Error::InvalidLayer(layer));
        }
        if let Some(pid) = parent
            && !self.goals.contains_key(&pid)
        {
            return Err(C3Error::ParentNotFound(pid));
        }

        let id = self.alloc_id();
        let node = GoalNode {
            id,
            layer,
            priority,
            parent,
            status: GoalStatus::Pending,
            description: desc.to_string(),
            children: Vec::new(),
        };

        // Register the child with the parent.
        if let Some(pid) = parent
            && let Some(p) = self.goals.get_mut(&pid)
        {
            p.children.push(id);
        }

        self.goals.insert(id, node);
        Ok(id)
    }

    // -----------------------------------------------------------------------
    // Next ready goal (priority inversion guard)
    // -----------------------------------------------------------------------

    /// Returns the next actionable goal, applying the priority inversion guard.
    ///
    /// **Priority inversion guard**: if a high-priority goal depends on a
    /// lower-priority incomplete child (or any goal that is a descendant of a
    /// higher-priority goal), that dependency inherits the effective priority
    /// of the highest dependent. This ensures that low-priority background work
    /// never starves a high-priority mission.
    ///
    /// The algorithm:
    /// 1. Collect all actionable (Pending/Active) goals.
    /// 2. For each actionable goal, compute its *effective priority*:
    ///    - Walk up the parent chain to find the highest-priority ancestor.
    ///    - If any ancestor has a higher priority, the effective priority is
    ///      that ancestor's priority (priority inheritance).
    /// 3. Among goals with the highest effective priority, prefer the deepest
    ///    layer (most concrete) and then the lowest id (oldest).
    pub fn next_ready_goal(&self) -> Option<&GoalNode> {
        let actionable: Vec<&GoalNode> =
            self.goals.values().filter(|g| g.is_actionable()).collect();

        if actionable.is_empty() {
            return None;
        }

        // Compute effective priority for each actionable goal.
        let mut best: Option<&GoalNode> = None;
        let mut best_eff_prio: u32 = 0;
        let mut best_layer: u8 = 0;
        let mut best_id: u64 = u64::MAX;

        for node in actionable {
            let eff_prio = self.effective_priority(node.id);

            let is_better = match best {
                None => true,
                Some(_) => {
                    eff_prio > best_eff_prio
                        || (eff_prio == best_eff_prio && node.layer > best_layer)
                        || (eff_prio == best_eff_prio
                            && node.layer == best_layer
                            && node.id < best_id)
                }
            };

            if is_better {
                best_eff_prio = eff_prio;
                best_layer = node.layer;
                best_id = node.id;
                best = Some(node);
            }
        }

        best
    }

    /// Computes the effective priority of a goal by walking up the parent
    /// chain and taking the maximum priority found (priority inheritance).
    fn effective_priority(&self, goal_id: u64) -> u32 {
        let mut max_prio = 0u32;
        let mut current = Some(goal_id);
        while let Some(id) = current {
            if let Some(node) = self.goals.get(&id) {
                if node.priority > max_prio {
                    max_prio = node.priority;
                }
                current = node.parent;
            } else {
                break;
            }
        }
        max_prio
    }

    // -----------------------------------------------------------------------
    // Mid-flight partial replanning
    // -----------------------------------------------------------------------

    /// Replaces a failed goal subtree with a new goal at the same layer.
    ///
    /// The failed goal and its descendants are marked `Replanned`. A new goal
    /// node is created at the same layer with the given description, linked to
    /// the same parent. Sibling subtrees and completed subtrees are left
    /// intact.
    pub fn replan_subtree(
        &mut self,
        failed_goal_id: u64,
        replacement_desc: &str,
    ) -> Result<u64, C3Error> {
        let failed = self
            .goals
            .get(&failed_goal_id)
            .ok_or(C3Error::UnknownGoal(failed_goal_id))?;

        if failed.status != GoalStatus::Failed {
            return Err(C3Error::InvalidState(format!(
                "goal {failed_goal_id} is {:?}, not Failed",
                failed.status
            )));
        }

        let layer = failed.layer;
        let priority = failed.priority;
        let parent = failed.parent;

        // Mark the failed subtree as Replanned (DFS).
        self.mark_subtree_replanned(failed_goal_id);

        // Create the replacement goal at the same layer, same parent.
        let new_id = self.push_goal(layer, priority, parent, replacement_desc)?;

        Ok(new_id)
    }

    /// Recursively marks a goal and all its descendants as `Replanned`.
    fn mark_subtree_replanned(&mut self, goal_id: u64) {
        let children: Vec<u64> = self
            .goals
            .get(&goal_id)
            .map(|g| g.children.clone())
            .unwrap_or_default();

        if let Some(node) = self.goals.get_mut(&goal_id) {
            node.status = GoalStatus::Replanned;
        }

        for child_id in children {
            self.mark_subtree_replanned(child_id);
        }
    }

    // -----------------------------------------------------------------------
    // Publish goal slot
    // -----------------------------------------------------------------------

    /// Publishes a goal node's serialised representation into the exchange
    /// pool so other lobes can read it.
    ///
    /// The payload is a simple UTF-8 text representation of the goal.
    pub fn publish_goal_slot(
        &self,
        pool: &ExchangePool,
        lobe_id: u32,
        goal_id: u64,
    ) -> Result<SlotId, C3Error> {
        let goal = self
            .goals
            .get(&goal_id)
            .ok_or(C3Error::UnknownGoal(goal_id))?;

        let payload = format!(
            "C3|id={}|layer={}|priority={}|status={:?}|parent={:?}|desc={}",
            goal.id, goal.layer, goal.priority, goal.status, goal.parent, goal.description
        );

        let ticket = pool.begin_write(lobe_id, 0xC300u16, 0.0)?;
        let slot_id = pool.publish(ticket, Arc::from(payload.into_bytes()))?;
        Ok(slot_id)
    }

    // -----------------------------------------------------------------------
    // Complete goal
    // -----------------------------------------------------------------------

    /// Marks a goal as `Completed`.
    ///
    /// The goal must be in `Pending` or `Active` state.
    pub fn complete_goal(&mut self, goal_id: u64) -> Result<(), C3Error> {
        let goal = self
            .goals
            .get_mut(&goal_id)
            .ok_or(C3Error::UnknownGoal(goal_id))?;

        match goal.status {
            GoalStatus::Pending | GoalStatus::Active => {
                goal.status = GoalStatus::Completed;
                Ok(())
            }
            _ => Err(C3Error::InvalidState(format!(
                "goal {goal_id} is {:?}, cannot complete",
                goal.status
            ))),
        }
    }

    /// Marks a goal as `Failed`.
    ///
    /// The goal must be in `Pending` or `Active` state.
    pub fn fail_goal(&mut self, goal_id: u64) -> Result<(), C3Error> {
        let goal = self
            .goals
            .get_mut(&goal_id)
            .ok_or(C3Error::UnknownGoal(goal_id))?;

        match goal.status {
            GoalStatus::Pending | GoalStatus::Active => {
                goal.status = GoalStatus::Failed;
                Ok(())
            }
            _ => Err(C3Error::InvalidState(format!(
                "goal {goal_id} is {:?}, cannot fail",
                goal.status
            ))),
        }
    }
}

impl Default for GoalStack {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_stack_is_empty() {
        let stack = GoalStack::new();
        assert!(stack.is_empty());
        assert_eq!(stack.len(), 0);
        assert!(stack.next_ready_goal().is_none());
    }

    #[test]
    fn decompose_5_layers_creates_chain() {
        let mut stack = GoalStack::new();
        let ids = stack.decompose_5_layers("TestMission", 100).unwrap();
        assert_eq!(ids.len(), 5);

        // Check parent-child links.
        for i in 0..5 {
            let node = stack.get(ids[i]).unwrap();
            assert_eq!(node.layer, i as u8);
            assert_eq!(node.priority, 100);
            assert_eq!(node.status, GoalStatus::Pending);
            if i == 0 {
                assert!(node.parent.is_none());
            } else {
                assert_eq!(node.parent, Some(ids[i - 1]));
            }
        }

        // Mission has one child (Strategy).
        assert_eq!(stack.get(ids[0]).unwrap().children.len(), 1);
        assert_eq!(stack.get(ids[0]).unwrap().children[0], ids[1]);
    }

    #[test]
    fn invalid_layer_rejected() {
        let mut stack = GoalStack::new();
        assert_eq!(
            stack.push_goal(5, 10, None, "bad"),
            Err(C3Error::InvalidLayer(5))
        );
        assert_eq!(
            stack.push_goal(255, 10, None, "bad"),
            Err(C3Error::InvalidLayer(255))
        );
    }

    #[test]
    fn parent_not_found_rejected() {
        let mut stack = GoalStack::new();
        assert_eq!(
            stack.push_goal(0, 10, Some(999), "orphan"),
            Err(C3Error::ParentNotFound(999))
        );
    }

    #[test]
    fn next_ready_goal_returns_highest_priority() {
        let mut stack = GoalStack::new();
        let m = stack.push_goal(0, 100, None, "Mission").unwrap();
        let _s = stack.push_goal(1, 50, None, "LowPrio").unwrap();
        let h = stack.push_goal(1, 200, None, "HighPrio").unwrap();

        let next = stack.next_ready_goal().unwrap();
        assert_eq!(next.id, h);
        assert_eq!(next.priority, 200);

        // Mark high as completed; Mission (priority 100 > 50) becomes next.
        stack.complete_goal(h).unwrap();
        let next = stack.next_ready_goal().unwrap();
        assert_eq!(next.id, m);
    }

    #[test]
    fn priority_inversion_guard_inherits_priority() {
        let mut stack = GoalStack::new();
        // Mission (high priority) -> Subtask (low priority)
        let m = stack.push_goal(0, 200, None, "HighMission").unwrap();
        let s = stack.push_goal(1, 10, Some(m), "LowSub").unwrap();

        // The low-priority subtask should inherit the mission's priority.
        let next = stack.next_ready_goal().unwrap();
        assert_eq!(next.id, s, "subtask should be selected via inheritance");
        // The effective priority of the subtask should be 200 (from mission).
        assert_eq!(stack.effective_priority(s), 200);
    }

    #[test]
    fn next_ready_prefers_deeper_layer_at_same_priority() {
        let mut stack = GoalStack::new();
        let m = stack.push_goal(0, 100, None, "Mission").unwrap();
        let s = stack.push_goal(1, 100, Some(m), "Strategy").unwrap();
        let t = stack.push_goal(2, 100, Some(s), "Tactic").unwrap();

        // All have same effective priority; deepest (Tactic, layer 2) wins.
        let next = stack.next_ready_goal().unwrap();
        assert_eq!(next.id, t);
        assert_eq!(next.layer, 2);
    }

    #[test]
    fn replan_subtree_marks_failed_and_creates_replacement() {
        let mut stack = GoalStack::new();
        let ids = stack.decompose_5_layers("Mission", 100).unwrap();
        let tactic_id = ids[2];
        let sibling_tactic = stack
            .push_goal(2, 100, Some(ids[1]), "SiblingTactic")
            .unwrap();

        // Fail the tactic.
        stack.fail_goal(tactic_id).unwrap();

        // Replan.
        let new_id = stack
            .replan_subtree(tactic_id, "ReplacementTactic")
            .unwrap();

        // Original tactic and its child (ids[3]) are now Replanned.
        assert_eq!(stack.get(tactic_id).unwrap().status, GoalStatus::Replanned);
        assert_eq!(stack.get(ids[3]).unwrap().status, GoalStatus::Replanned);

        // New goal exists at same layer with same parent.
        let new = stack.get(new_id).unwrap();
        assert_eq!(new.layer, 2);
        assert_eq!(new.parent, Some(ids[1])); // parent is Strategy
        assert_eq!(new.description, "ReplacementTactic");
        assert_eq!(new.status, GoalStatus::Pending);

        // Sibling tactic under the same Strategy is untouched.
        assert_eq!(
            stack.get(sibling_tactic).unwrap().status,
            GoalStatus::Pending
        );
    }

    #[test]
    fn replan_requires_failed_state() {
        let mut stack = GoalStack::new();
        let id = stack.push_goal(0, 100, None, "ActiveGoal").unwrap();
        assert!(matches!(
            stack.replan_subtree(id, "replace"),
            Err(C3Error::InvalidState(_))
        ));
    }

    #[test]
    fn complete_goal_requires_pending_or_active() {
        let mut stack = GoalStack::new();
        let id = stack.push_goal(0, 100, None, "G").unwrap();

        // Complete from Pending.
        assert!(stack.complete_goal(id).is_ok());
        assert_eq!(stack.get(id).unwrap().status, GoalStatus::Completed);

        // Cannot complete again.
        assert!(stack.complete_goal(id).is_err());
    }

    #[test]
    fn publish_goal_slot_roundtrip() {
        let pool = ExchangePool::new(64).unwrap();
        let mut stack = GoalStack::new();
        let id = stack.push_goal(0, 100, None, "TestMission").unwrap();

        let slot_id = stack.publish_goal_slot(&pool, 42, id).unwrap();

        let slot = pool.read(slot_id).unwrap();
        let payload = String::from_utf8_lossy(&slot.payload);
        assert!(payload.contains("TestMission"));
        assert!(payload.contains("id=1"));
        assert_eq!(slot.kind, 0xC300);
        assert_eq!(slot.author_lobe, 42);
    }

    #[test]
    fn publish_unknown_goal_returns_error() {
        let pool = ExchangePool::new(64).unwrap();
        let stack = GoalStack::new();
        assert_eq!(
            stack.publish_goal_slot(&pool, 0, 999),
            Err(C3Error::UnknownGoal(999))
        );
    }

    #[test]
    fn fail_goal_requires_pending_or_active() {
        let mut stack = GoalStack::new();
        let id = stack.push_goal(0, 100, None, "G").unwrap();
        assert!(stack.fail_goal(id).is_ok());
        assert_eq!(stack.get(id).unwrap().status, GoalStatus::Failed);
        // Cannot fail again.
        assert!(stack.fail_goal(id).is_err());
    }

    #[test]
    fn mark_subtree_replanned_recursively() {
        let mut stack = GoalStack::new();
        let ids = stack.decompose_5_layers("M", 100).unwrap();
        // Fail the mission.
        stack.fail_goal(ids[0]).unwrap();
        stack.mark_subtree_replanned(ids[0]);
        for id in &ids {
            assert_eq!(stack.get(*id).unwrap().status, GoalStatus::Replanned);
        }
    }

    #[test]
    fn effective_priority_walks_parent_chain() {
        let mut stack = GoalStack::new();
        let m = stack.push_goal(0, 200, None, "Mission").unwrap();
        let s = stack.push_goal(1, 50, Some(m), "Strategy").unwrap();
        let t = stack.push_goal(2, 10, Some(s), "Tactic").unwrap();

        assert_eq!(stack.effective_priority(t), 200);
        assert_eq!(stack.effective_priority(s), 200);
        assert_eq!(stack.effective_priority(m), 200);
    }

    #[test]
    fn next_ready_skips_completed_and_failed() {
        let mut stack = GoalStack::new();
        let a = stack.push_goal(0, 100, None, "A").unwrap();
        let b = stack.push_goal(0, 50, None, "B").unwrap();

        stack.complete_goal(a).unwrap();
        let next = stack.next_ready_goal().unwrap();
        assert_eq!(next.id, b);
    }
}
