#![forbid(unsafe_code)]
//! Wengert-tape reverse-mode automatic differentiation.
//!
//! Every forward operation appends a node to a [`Tape`]. Because a node is
//! always created *after* its parents, a plain reverse sweep over the node
//! arena is a valid topological order for [`Tape::backward`].

use std::fmt;

pub use vveslin_tensor::Tensor;
use vveslin_tensor::TensorError;

// ---------------------------------------------------------------------------
// Errors and identifiers
// ---------------------------------------------------------------------------

/// Dense index into a [`Tape`]'s node arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VarId(pub usize);

/// Errors produced by tape construction and differentiation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AutogradError {
    /// A [`VarId`] does not refer to a node on this tape.
    InvalidVar,
    /// Operand shapes are incompatible for the requested operation.
    ShapeMismatch,
    /// A gradient contained NaN or infinity during the reverse sweep.
    NonFiniteGradient,
    /// A wrapped tensor error.
    Tensor(TensorError),
}

impl fmt::Display for AutogradError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AutogradError::InvalidVar => f.write_str("invalid variable id"),
            AutogradError::ShapeMismatch => f.write_str("autograd shape mismatch"),
            AutogradError::NonFiniteGradient => f.write_str("gradient contains NaN or infinity"),
            AutogradError::Tensor(e) => write!(f, "tensor error: {e}"),
        }
    }
}

impl std::error::Error for AutogradError {}

impl From<TensorError> for AutogradError {
    fn from(value: TensorError) -> Self {
        AutogradError::Tensor(value)
    }
}

// ---------------------------------------------------------------------------
// Tape internals
// ---------------------------------------------------------------------------

/// The operation that produced a node, remembered for the reverse sweep.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Op {
    Input,
    Param,
    Add(VarId, VarId),
    Sub(VarId, VarId),
    Mul(VarId, VarId),
    MatMul(VarId, VarId),
    Relu(VarId),
    Tanh(VarId),
    Sum(VarId),
    MseLoss(VarId, VarId),
}

#[derive(Debug, Clone)]
struct Node {
    value: Tensor,
    op: Op,
}

/// A Wengert tape: an append-only arena of forward values and their ops.
#[derive(Debug, Clone, Default)]
pub struct Tape {
    nodes: Vec<Node>,
}

impl Tape {
    /// Create an empty tape.
    pub fn new() -> Self {
        Self { nodes: Vec::new() }
    }

    fn push(&mut self, value: Tensor, op: Op) -> VarId {
        let id = VarId(self.nodes.len());
        self.nodes.push(Node { value, op });
        id
    }

    fn node(&self, id: VarId) -> Result<&Node, AutogradError> {
        self.nodes.get(id.0).ok_or(AutogradError::InvalidVar)
    }

    fn value_of(&mut self, id: VarId) -> Result<Tensor, AutogradError> {
        Ok(self.node(id)?.value.clone())
    }

    /// Register a leaf input, rejecting non-finite data.
    pub fn input(&mut self, value: Tensor) -> Result<VarId, AutogradError> {
        value.check_finite()?;
        Ok(self.push(value, Op::Input))
    }

    /// Register a learnable parameter leaf, rejecting non-finite data.
    pub fn param(&mut self, value: Tensor) -> Result<VarId, AutogradError> {
        value.check_finite()?;
        Ok(self.push(value, Op::Param))
    }

    /// Elementwise `a + b`.
    pub fn add(&mut self, a: VarId, b: VarId) -> Result<VarId, AutogradError> {
        let va = self.value_of(a)?;
        let vb = self.value_of(b)?;
        let out = va.add(&vb)?;
        Ok(self.push(out, Op::Add(a, b)))
    }

    /// Elementwise `a - b`.
    pub fn sub(&mut self, a: VarId, b: VarId) -> Result<VarId, AutogradError> {
        let va = self.value_of(a)?;
        let vb = self.value_of(b)?;
        let out = va.sub(&vb)?;
        Ok(self.push(out, Op::Sub(a, b)))
    }

    /// Elementwise `a * b`.
    pub fn mul(&mut self, a: VarId, b: VarId) -> Result<VarId, AutogradError> {
        let va = self.value_of(a)?;
        let vb = self.value_of(b)?;
        let out = va.mul(&vb)?;
        Ok(self.push(out, Op::Mul(a, b)))
    }

    /// Matrix product of two 2-D operands.
    pub fn matmul(&mut self, a: VarId, b: VarId) -> Result<VarId, AutogradError> {
        let va = self.value_of(a)?;
        let vb = self.value_of(b)?;
        let out = va.matmul(&vb)?;
        Ok(self.push(out, Op::MatMul(a, b)))
    }

    /// Elementwise ReLU.
    pub fn relu(&mut self, a: VarId) -> Result<VarId, AutogradError> {
        let va = self.value_of(a)?;
        let out = va.relu();
        Ok(self.push(out, Op::Relu(a)))
    }

    /// Elementwise hyperbolic tangent.
    pub fn tanh(&mut self, a: VarId) -> Result<VarId, AutogradError> {
        let va = self.value_of(a)?;
        let out = va.tanh();
        Ok(self.push(out, Op::Tanh(a)))
    }

    /// Sum every element into a scalar tensor of shape `[1]`.
    pub fn sum(&mut self, a: VarId) -> Result<VarId, AutogradError> {
        let va = self.value_of(a)?;
        let out = Tensor::from_vec(vec![va.sum()], vec![1])?;
        Ok(self.push(out, Op::Sum(a)))
    }

    /// Mean squared error `mean((pred - target)^2)` as a scalar tensor.
    pub fn mse_loss(&mut self, pred: VarId, target: VarId) -> Result<VarId, AutogradError> {
        let vp = self.value_of(pred)?;
        let vt = self.value_of(target)?;
        let diff = vp.sub(&vt)?;
        let sq = diff.mul(&diff)?;
        let n = sq.len() as f32;
        let out = Tensor::from_vec(vec![sq.sum() / n], vec![1])?;
        Ok(self.push(out, Op::MseLoss(pred, target)))
    }

    /// Borrow the forward value of a node.
    pub fn value(&self, id: VarId) -> Result<&Tensor, AutogradError> {
        Ok(&self.node(id)?.value)
    }

    /// Reverse-mode sweep seeded at `loss`, returning every gradient.
    pub fn backward(&self, loss: VarId) -> Result<GradReport, AutogradError> {
        let loss_node = self.node(loss)?;
        let mut grads: Vec<Option<Tensor>> = vec![None; self.nodes.len()];
        grads[loss.0] = Some(Tensor::ones(loss_node.value.shape().to_vec())?);

        for (id, node) in self.nodes.iter().enumerate().take(loss.0 + 1).rev() {
            let Some(g) = grads[id].clone() else {
                continue;
            };
            match node.op {
                Op::Input | Op::Param => {}
                Op::Add(a, b) => {
                    accum(&mut grads, a, g.clone())?;
                    accum(&mut grads, b, g)?;
                }
                Op::Sub(a, b) => {
                    accum(&mut grads, a, g.clone())?;
                    accum(&mut grads, b, g.scale(-1.0)?)?;
                }
                Op::Mul(a, b) => {
                    let av = &self.nodes[a.0].value;
                    let bv = &self.nodes[b.0].value;
                    let da = g.mul(bv)?;
                    let db = g.mul(av)?;
                    accum(&mut grads, a, da)?;
                    accum(&mut grads, b, db)?;
                }
                Op::MatMul(a, b) => {
                    let av = &self.nodes[a.0].value;
                    let bv = &self.nodes[b.0].value;
                    let da = g.matmul(&bv.transpose_2d()?)?;
                    let db = av.transpose_2d()?.matmul(&g)?;
                    accum(&mut grads, a, da)?;
                    accum(&mut grads, b, db)?;
                }
                Op::Relu(a) => {
                    let av = &self.nodes[a.0].value;
                    let mask: Vec<f32> = av
                        .to_vec()
                        .into_iter()
                        .map(|x| if x > 0.0 { 1.0 } else { 0.0 })
                        .collect();
                    let mask = Tensor::from_vec(mask, av.shape().to_vec())?;
                    accum(&mut grads, a, g.mul(&mask)?)?;
                }
                Op::Tanh(a) => {
                    let av = &self.nodes[a.0].value;
                    let deriv: Vec<f32> = av
                        .to_vec()
                        .into_iter()
                        .map(|x| {
                            let t = x.tanh();
                            1.0 - t * t
                        })
                        .collect();
                    let deriv = Tensor::from_vec(deriv, av.shape().to_vec())?;
                    accum(&mut grads, a, g.mul(&deriv)?)?;
                }
                Op::Sum(a) => {
                    let av = &self.nodes[a.0].value;
                    let gv = g.to_vec()[0];
                    let expanded = Tensor::ones(av.shape().to_vec())?.scale(gv)?;
                    accum(&mut grads, a, expanded)?;
                }
                Op::MseLoss(pred, target) => {
                    let pv = &self.nodes[pred.0].value;
                    let tv = &self.nodes[target.0].value;
                    let diff = pv.sub(tv)?;
                    let gv = g.to_vec()[0];
                    let factor = 2.0 * gv / diff.len() as f32;
                    accum(&mut grads, pred, diff.scale(factor)?)?;
                    accum(&mut grads, target, diff.scale(-factor)?)?;
                }
            }
        }

        for g in grads.iter().flatten() {
            g.check_finite()
                .map_err(|_| AutogradError::NonFiniteGradient)?;
        }

        Ok(GradReport { grads })
    }
}

fn accum(grads: &mut [Option<Tensor>], id: VarId, contrib: Tensor) -> Result<(), AutogradError> {
    let next = match &grads[id.0] {
        Some(prev) => prev.add(&contrib)?,
        None => contrib,
    };
    grads[id.0] = Some(next);
    Ok(())
}

// ---------------------------------------------------------------------------
// Gradient report
// ---------------------------------------------------------------------------

/// Gradients produced by [`Tape::backward`].
#[derive(Debug, Clone)]
pub struct GradReport {
    grads: Vec<Option<Tensor>>,
}

impl GradReport {
    /// The gradient of the loss with respect to `id`, if it is reachable.
    pub fn grad(&self, id: VarId) -> Option<&Tensor> {
        self.grads.get(id.0).and_then(|g| g.as_ref())
    }

    /// The surprise `S_t = || grad ||_2` of `id`, computed in `f64`.
    ///
    /// Returns `None` when the gradient is absent or not finite.
    pub fn surprise(&self, id: VarId) -> Option<f32> {
        let g = self.grad(id)?;
        let mut acc = 0.0f64;
        for x in g.to_vec() {
            if !x.is_finite() {
                return None;
            }
            let x = x as f64;
            acc += x * x;
        }
        let norm = acc.sqrt();
        if norm.is_finite() {
            Some(norm as f32)
        } else {
            None
        }
    }
}
