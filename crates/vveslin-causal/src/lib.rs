#![forbid(unsafe_code)]
//! Causal DAG & Pearl `do(X)` Intervention Engine (`vveslin-causal`).
//!
//! Models structural equations over a directed acyclic graph so the cognitive
//! core can separate true causal effects (`P(Y | do(X))`) from confounded
//! observational correlations (`P(Y | X)`), while enforcing strict acyclicity.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;

/// Errors returned by [`CausalDag`] operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CausalError {
    /// Adding an edge would introduce a cycle.
    WouldCreateCycle { from: String, to: String },
    /// Referenced node does not exist in the DAG.
    UnknownNode(String),
    /// Non-finite weight, intercept, or intervention value.
    NonFiniteValue,
    /// Duplicate node identifier.
    DuplicateNode(String),
}

impl fmt::Display for CausalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CausalError::WouldCreateCycle { from, to } => {
                write!(f, "edge {from} -> {to} would create a causal cycle")
            }
            CausalError::UnknownNode(name) => write!(f, "unknown causal node: {name}"),
            CausalError::NonFiniteValue => write!(f, "non-finite causal parameter"),
            CausalError::DuplicateNode(name) => write!(f, "duplicate causal node: {name}"),
        }
    }
}

impl std::error::Error for CausalError {}

/// Directed weighted causal link `parent -> child`.
#[derive(Debug, Clone, PartialEq)]
pub struct CausalEdge {
    pub from: String,
    pub to: String,
    pub weight: f64,
}

/// Structural Causal Model over named scalar variables (`f64`).
///
/// Each node's structural equation is:
/// `X_i = base_i + noise_i + sum_{p in parents(i)} w_{p->i} * X_p`.
#[derive(Debug, Clone, Default)]
pub struct CausalDag {
    bases: BTreeMap<String, f64>,
    parents: BTreeMap<String, Vec<(String, f64)>>,
    children: BTreeMap<String, Vec<String>>,
}

impl CausalDag {
    /// Creates an empty causal DAG.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a variable with structural baseline `base`.
    pub fn add_node(&mut self, name: &str, base: f64) -> Result<(), CausalError> {
        if !base.is_finite() {
            return Err(CausalError::NonFiniteValue);
        }
        if self.bases.contains_key(name) {
            return Err(CausalError::DuplicateNode(name.to_string()));
        }
        self.bases.insert(name.to_string(), base);
        self.parents.insert(name.to_string(), Vec::new());
        self.children.insert(name.to_string(), Vec::new());
        Ok(())
    }

    /// Adds a directed causal edge `from -> to`, rejecting cycles.
    pub fn add_edge(&mut self, from: &str, to: &str, weight: f64) -> Result<(), CausalError> {
        if !weight.is_finite() {
            return Err(CausalError::NonFiniteValue);
        }
        if !self.bases.contains_key(from) {
            return Err(CausalError::UnknownNode(from.to_string()));
        }
        if !self.bases.contains_key(to) {
            return Err(CausalError::UnknownNode(to.to_string()));
        }
        if from == to || self.reaches(to, from) {
            return Err(CausalError::WouldCreateCycle {
                from: from.to_string(),
                to: to.to_string(),
            });
        }
        if let Some(p) = self.parents.get_mut(to) {
            p.push((from.to_string(), weight));
        }
        if let Some(c) = self.children.get_mut(from) {
            c.push(to.to_string());
        }
        Ok(())
    }

    fn reaches(&self, start: &str, target: &str) -> bool {
        let mut visited = BTreeSet::new();
        let mut queue = VecDeque::new();
        queue.push_back(start.to_string());
        while let Some(cur) = queue.pop_front() {
            if cur == target {
                return true;
            }
            if !visited.insert(cur.clone()) {
                continue;
            }
            if let Some(kids) = self.children.get(&cur) {
                for k in kids {
                    if !visited.contains(k) {
                        queue.push_back(k.clone());
                    }
                }
            }
        }
        false
    }

    /// Returns a deterministic topological ordering of all nodes.
    pub fn topological_order(&self) -> Result<Vec<String>, CausalError> {
        let mut indegree: BTreeMap<String, usize> = self
            .parents
            .iter()
            .map(|(k, p)| (k.clone(), p.len()))
            .collect();
        let mut queue = VecDeque::new();
        for (k, &deg) in &indegree {
            if deg == 0 {
                queue.push_back(k.clone());
            }
        }
        let mut order = Vec::with_capacity(self.bases.len());
        while let Some(node) = queue.pop_front() {
            order.push(node.clone());
            if let Some(kids) = self.children.get(&node) {
                for kid in kids {
                    if let Some(deg) = indegree.get_mut(kid) {
                        *deg -= 1;
                        if *deg == 0 {
                            queue.push_back(kid.clone());
                        }
                    }
                }
            }
        }
        if order.len() != self.bases.len() {
            return Err(CausalError::WouldCreateCycle {
                from: "<cycle>".to_string(),
                to: "<cycle>".to_string(),
            });
        }
        Ok(order)
    }

    /// Evaluates the structural equations under exogenous `noises` and optional
    /// Pearl `do(X = x)` interventions (which sever incoming edges to intervened nodes).
    pub fn evaluate(
        &self,
        noises: &BTreeMap<String, f64>,
        interventions: &BTreeMap<String, f64>,
    ) -> Result<BTreeMap<String, f64>, CausalError> {
        for &v in noises.values().chain(interventions.values()) {
            if !v.is_finite() {
                return Err(CausalError::NonFiniteValue);
            }
        }
        for k in interventions.keys() {
            if !self.bases.contains_key(k) {
                return Err(CausalError::UnknownNode(k.clone()));
            }
        }
        let order = self.topological_order()?;
        let mut values = BTreeMap::new();
        for name in order {
            if let Some(&forced) = interventions.get(&name) {
                values.insert(name, forced);
                continue;
            }
            let base = self.bases.get(&name).copied().unwrap_or(0.0);
            let noise = noises.get(&name).copied().unwrap_or(0.0);
            let mut sum = base + noise;
            if let Some(ps) = self.parents.get(&name) {
                for (parent, w) in ps {
                    let pv = values.get(parent).copied().unwrap_or(0.0);
                    sum += w * pv;
                }
            }
            values.insert(name, sum);
        }
        Ok(values)
    }

    /// Computes Pearl's Average Causal Effect `E[Y | do(X = x1)] - E[Y | do(X = x0)]`
    /// over a sample of exogenous noise vectors.
    pub fn average_causal_effect(
        &self,
        treatment: &str,
        outcome: &str,
        x0: f64,
        x1: f64,
        noise_samples: &[BTreeMap<String, f64>],
    ) -> Result<f64, CausalError> {
        if !self.bases.contains_key(treatment) {
            return Err(CausalError::UnknownNode(treatment.to_string()));
        }
        if !self.bases.contains_key(outcome) {
            return Err(CausalError::UnknownNode(outcome.to_string()));
        }
        if !x0.is_finite() || !x1.is_finite() || noise_samples.is_empty() {
            return Err(CausalError::NonFiniteValue);
        }
        let mut int0 = BTreeMap::new();
        int0.insert(treatment.to_string(), x0);
        let mut int1 = BTreeMap::new();
        int1.insert(treatment.to_string(), x1);

        let mut diff_sum = 0.0f64;
        for noise in noise_samples {
            let y0 = self.evaluate(noise, &int0)?[outcome];
            let y1 = self.evaluate(noise, &int1)?[outcome];
            diff_sum += y1 - y0;
        }
        Ok(diff_sum / noise_samples.len() as f64)
    }

    /// Counterfactual query: given observed `observed_values`, abduces exogenous
    /// noises `U`, applies `do(intervention)`, and predicts counterfactual outcomes.
    pub fn counterfactual(
        &self,
        observed_values: &BTreeMap<String, f64>,
        intervention: &BTreeMap<String, f64>,
    ) -> Result<BTreeMap<String, f64>, CausalError> {
        let mut abduced_noise = BTreeMap::new();
        for (name, &base) in &self.bases {
            let obs = observed_values
                .get(name)
                .copied()
                .ok_or_else(|| CausalError::UnknownNode(name.clone()))?;
            if !obs.is_finite() {
                return Err(CausalError::NonFiniteValue);
            }
            let mut parent_contrib = 0.0f64;
            if let Some(ps) = self.parents.get(name) {
                for (p, w) in ps {
                    let pv = observed_values
                        .get(p)
                        .copied()
                        .ok_or_else(|| CausalError::UnknownNode(p.clone()))?;
                    parent_contrib += w * pv;
                }
            }
            abduced_noise.insert(name.clone(), obs - base - parent_contrib);
        }
        self.evaluate(&abduced_noise, intervention)
    }

    /// Checks whether `a` has a directed causal path to `b`.
    #[must_use]
    pub fn has_causal_path(&self, a: &str, b: &str) -> bool {
        self.bases.contains_key(a) && self.bases.contains_key(b) && self.reaches(a, b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn do_intervention_separates_confounder() {
        let mut dag = CausalDag::new();
        dag.add_node("confounder", 0.0).unwrap();
        dag.add_node("treatment", 0.0).unwrap();
        dag.add_node("outcome", 0.0).unwrap();
        dag.add_edge("confounder", "treatment", 2.0).unwrap();
        dag.add_edge("confounder", "outcome", 3.0).unwrap();
        // Zero direct causal effect from treatment -> outcome.
        let samples: Vec<_> = [-1.0, 0.0, 1.0, 2.0]
            .into_iter()
            .map(|c| BTreeMap::from([("confounder".to_string(), c)]))
            .collect();
        let ace = dag
            .average_causal_effect("treatment", "outcome", 0.0, 5.0, &samples)
            .unwrap();
        assert!(ace.abs() < 1e-12, "confounded ACE should be 0, got {ace}");
    }

    #[test]
    fn rejects_cycle() {
        let mut dag = CausalDag::new();
        dag.add_node("a", 0.0).unwrap();
        dag.add_node("b", 0.0).unwrap();
        dag.add_edge("a", "b", 1.0).unwrap();
        assert!(matches!(
            dag.add_edge("b", "a", 1.0),
            Err(CausalError::WouldCreateCycle { .. })
        ));
    }
}
