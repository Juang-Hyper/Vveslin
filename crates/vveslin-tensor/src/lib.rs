#![deny(clippy::undocumented_unsafe_blocks)]
//! Safe tensor primitives wrapping the SIMD kernels in [`simd`].
//!
//! This crate deliberately contains **zero `unsafe` code**. Every low-level
//! operation is delegated to `simd.rs`, which owns all the pointer arithmetic.

pub mod simd;
pub use simd::*;

use std::fmt;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Errors produced by tensor operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorError {
    /// Tensor shapes are not compatible for the requested operation.
    ShapeMismatch,
    /// An index or slice bound fell outside the tensor.
    OutOfBounds,
    /// NaN or infinity was encountered where finite data is required.
    NonFiniteInput,
    /// A tensor with a zero-sized dimension was used.
    EmptyTensor,
    /// Quantization parameters or buffers are invalid.
    InvalidQuantization,
    /// Strides are not consistent with a dense contiguous layout.
    StrideViolation,
}

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match self {
            TensorError::ShapeMismatch => "tensor shapes do not match",
            TensorError::OutOfBounds => "index or slice is out of bounds",
            TensorError::NonFiniteInput => "input contains NaN or infinity",
            TensorError::EmptyTensor => "tensor is empty",
            TensorError::InvalidQuantization => "invalid quantization parameters",
            TensorError::StrideViolation => "strides violate contiguity requirements",
        };
        f.write_str(msg)
    }
}

impl std::error::Error for TensorError {}

// ---------------------------------------------------------------------------
// Tensor
// ---------------------------------------------------------------------------

/// A dense, optionally strided n-dimensional tensor of `f32` values.
///
/// Data is shared via [`std::sync::Arc`], which allows zero-copy views.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    data: std::sync::Arc<Vec<f32>>,
    offset: usize,
    shape: Vec<usize>,
    strides: Vec<usize>,
}

impl Tensor {
    /// Build a tensor from owned data and a shape.
    ///
    /// The shape must be non-empty, must not contain a zero dimension, and its
    /// product must equal `data.len()`.
    pub fn from_vec(data: Vec<f32>, shape: Vec<usize>) -> Result<Self, TensorError> {
        let len = validate_shape(&shape)?;
        if len != data.len() {
            return Err(TensorError::ShapeMismatch);
        }
        let strides = contiguous_strides(&shape, 1);
        Ok(Self {
            data: std::sync::Arc::new(data),
            offset: 0,
            shape,
            strides,
        })
    }

    /// Create a tensor filled with zeros.
    pub fn zeros(shape: Vec<usize>) -> Result<Self, TensorError> {
        let len = validate_shape(&shape)?;
        Self::from_vec(vec![0.0; len], shape)
    }

    /// Create a tensor filled with ones.
    pub fn ones(shape: Vec<usize>) -> Result<Self, TensorError> {
        let len = validate_shape(&shape)?;
        Self::from_vec(vec![1.0; len], shape)
    }

    /// The logical shape of the tensor.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// The element strides, measured in `f32` units.
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    /// Total number of logical elements.
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    /// Whether the tensor holds zero elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether the tensor is laid out densely in row-major order.
    pub fn is_contiguous(&self) -> bool {
        if self.shape.is_empty() || self.shape.contains(&0) {
            return false;
        }
        let expected = contiguous_strides(&self.shape, 1);
        expected == self.strides
    }

    /// Whether the underlying data starts at the very beginning of the buffer.
    fn starts_at_origin(&self) -> bool {
        self.offset == 0
    }

    /// Materialise the tensor into a freshly allocated `Vec` in logical order.
    pub fn to_vec(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.len());
        if self.is_empty() {
            return out;
        }
        let rank = self.shape.len();
        let mut idx = vec![0usize; rank];
        for _ in 0..self.len() {
            let mut flat = self.offset;
            for (d, &i) in idx.iter().enumerate() {
                flat += i * self.strides[d];
            }
            out.push(self.data[flat]);
            // advance the odometer
            for d in (0..rank).rev() {
                idx[d] += 1;
                if idx[d] < self.shape[d] {
                    break;
                }
                idx[d] = 0;
            }
        }
        out
    }

    /// Borrow the tensor as a contiguous slice when possible.
    pub fn as_contiguous_slice(&self) -> Option<&[f32]> {
        if !self.is_contiguous() || !self.starts_at_origin() {
            return None;
        }
        let end = self.offset + self.len();
        self.data.get(self.offset..end)
    }

    /// Zero-copy view along `dim` covering the half-open range `start..end`.
    pub fn view_slice(&self, dim: usize, start: usize, end: usize) -> Result<Self, TensorError> {
        if dim >= self.shape.len() {
            return Err(TensorError::OutOfBounds);
        }
        let dim_len = self.shape[dim];
        if start >= end || end > dim_len {
            return Err(TensorError::OutOfBounds);
        }
        let mut shape = self.shape.clone();
        let mut offset = self.offset;
        shape[dim] = end - start;
        offset += start * self.strides[dim];
        Ok(Self {
            data: std::sync::Arc::clone(&self.data),
            offset,
            shape,
            strides: self.strides.clone(),
        })
    }

    /// Zero-copy transpose of a 2-D tensor by swapping shape and strides.
    pub fn transpose_2d(&self) -> Result<Self, TensorError> {
        if self.shape.len() != 2 {
            return Err(TensorError::ShapeMismatch);
        }
        let shape = vec![self.shape[1], self.shape[0]];
        let strides = vec![self.strides[1], self.strides[0]];
        Ok(Self {
            data: std::sync::Arc::clone(&self.data),
            offset: self.offset,
            shape,
            strides,
        })
    }

    /// Reinterpret the logical layout with a new shape, requiring contiguity.
    pub fn reshape(&self, new_shape: Vec<usize>) -> Result<Self, TensorError> {
        let new_len = validate_shape(&new_shape)?;
        if new_len != self.len() {
            return Err(TensorError::ShapeMismatch);
        }
        if !self.is_contiguous() {
            return Err(TensorError::StrideViolation);
        }
        let strides = contiguous_strides(&new_shape, 1);
        Ok(Self {
            data: std::sync::Arc::clone(&self.data),
            offset: self.offset,
            shape: new_shape,
            strides,
        })
    }

    /// Read a single element by multi-dimensional index.
    pub fn get(&self, idx: &[usize]) -> Result<f32, TensorError> {
        if idx.len() != self.shape.len() {
            return Err(TensorError::ShapeMismatch);
        }
        let mut flat = self.offset;
        for (d, &i) in idx.iter().enumerate() {
            if i >= self.shape[d] {
                return Err(TensorError::OutOfBounds);
            }
            flat += i * self.strides[d];
        }
        self.data.get(flat).copied().ok_or(TensorError::OutOfBounds)
    }

    /// Elementwise addition of two same-shaped tensors.
    pub fn add(&self, other: &Self) -> Result<Self, TensorError> {
        self.zip_map(other, |a, b| a + b)
    }

    /// Elementwise subtraction of two same-shaped tensors.
    pub fn sub(&self, other: &Self) -> Result<Self, TensorError> {
        self.zip_map(other, |a, b| a - b)
    }

    /// Elementwise multiplication of two same-shaped tensors.
    pub fn mul(&self, other: &Self) -> Result<Self, TensorError> {
        self.zip_map(other, |a, b| a * b)
    }

    fn zip_map<F: Fn(f32, f32) -> f32>(&self, other: &Self, f: F) -> Result<Self, TensorError> {
        if self.shape != other.shape {
            return Err(TensorError::ShapeMismatch);
        }
        let lhs = self.to_vec();
        let rhs = other.to_vec();
        // Fast path: both contiguous and origin-anchored.
        if let (Some(a), Some(b)) = (self.as_contiguous_slice(), other.as_contiguous_slice()) {
            let out: Vec<f32> = a.iter().zip(b.iter()).map(|(&x, &y)| f(x, y)).collect();
            return Self::from_vec(out, self.shape.clone());
        }
        let out: Vec<f32> = lhs.iter().zip(rhs.iter()).map(|(&x, &y)| f(x, y)).collect();
        Self::from_vec(out, self.shape.clone())
    }

    /// Multiply every element by `s`.
    pub fn scale(&self, s: f32) -> Result<Self, TensorError> {
        if !s.is_finite() {
            return Err(TensorError::NonFiniteInput);
        }
        let out: Vec<f32> = self.to_vec().into_iter().map(|x| x * s).collect();
        Self::from_vec(out, self.shape.clone())
    }

    /// Elementwise ReLU.
    pub fn relu(&self) -> Self {
        let out: Vec<f32> = self.to_vec().into_iter().map(|x| x.max(0.0)).collect();
        // Shape was validated on construction, so this cannot fail.
        Self::from_vec(out, self.shape.clone()).expect("shape invariant")
    }

    /// Elementwise hyperbolic tangent.
    pub fn tanh(&self) -> Self {
        let out: Vec<f32> = self.to_vec().into_iter().map(f32::tanh).collect();
        Self::from_vec(out, self.shape.clone()).expect("shape invariant")
    }

    /// Sum of all elements.
    pub fn sum(&self) -> f32 {
        self.to_vec().iter().sum()
    }

    /// Dot product of two same-length tensors.
    pub fn dot(&self, other: &Self) -> Result<f32, TensorError> {
        if self.shape != other.shape {
            return Err(TensorError::ShapeMismatch);
        }
        if let (Some(a), Some(b)) = (self.as_contiguous_slice(), other.as_contiguous_slice()) {
            return Ok(simd::dot_f32(a, b));
        }
        let a = self.to_vec();
        let b = other.to_vec();
        Ok(simd::dot_f32(&a, &b))
    }

    /// Matrix multiplication of two 2-D tensors.
    pub fn matmul(&self, other: &Self) -> Result<Self, TensorError> {
        if self.shape.len() != 2 || other.shape.len() != 2 {
            return Err(TensorError::ShapeMismatch);
        }
        let (m, k) = (self.shape[0], self.shape[1]);
        let (k2, n) = (other.shape[0], other.shape[1]);
        if k != k2 {
            return Err(TensorError::ShapeMismatch);
        }
        let a = self.to_vec();
        let b = other.to_vec();
        let mut out = vec![0.0f32; m * n];
        simd::tiled_gemm_f32(m, n, k, &a, &b, &mut out);
        Self::from_vec(out, vec![m, n])
    }

    /// Reject any NaN or infinite element.
    pub fn check_finite(&self) -> Result<(), TensorError> {
        if self.to_vec().iter().all(|x| x.is_finite()) {
            Ok(())
        } else {
            Err(TensorError::NonFiniteInput)
        }
    }

    /// Return a copy with elements of magnitude below `threshold` set to zero.
    ///
    /// Non-finite values are passed through unchanged only if they are finite;
    /// NaN/Inf are preserved as-is here (they are not subnormals).
    pub fn flush_subnormals(&self, threshold: f32) -> Self {
        let out: Vec<f32> = self
            .to_vec()
            .into_iter()
            .map(|x| {
                if x.is_finite() && x.abs() < threshold {
                    0.0
                } else {
                    x
                }
            })
            .collect();
        Self::from_vec(out, self.shape.clone()).expect("shape invariant")
    }
}

// ---------------------------------------------------------------------------
// Shape helpers
// ---------------------------------------------------------------------------

fn validate_shape(shape: &[usize]) -> Result<usize, TensorError> {
    if shape.is_empty() {
        return Err(TensorError::EmptyTensor);
    }
    let mut product = 1usize;
    for &d in shape {
        if d == 0 {
            return Err(TensorError::EmptyTensor);
        }
        product = product.checked_mul(d).ok_or(TensorError::OutOfBounds)?;
    }
    Ok(product)
}

fn contiguous_strides(shape: &[usize], elem: usize) -> Vec<usize> {
    let mut strides = vec![0usize; shape.len()];
    let mut acc = elem;
    for d in (0..shape.len()).rev() {
        strides[d] = acc;
        acc *= shape[d];
    }
    strides
}

// ---------------------------------------------------------------------------
// Quantized I8
// ---------------------------------------------------------------------------

/// Symmetrically quantized `i8` matrix with a per-tensor scale.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantizedI8Matrix {
    pub rows: usize,
    pub cols: usize,
    pub scale: f32,
    pub data: Vec<i8>,
}

impl QuantizedI8Matrix {
    /// Quantize a row-major `rows x cols` slice into `i8`.
    pub fn quantize(src: &[f32], rows: usize, cols: usize) -> Result<Self, TensorError> {
        if rows == 0 || cols == 0 {
            return Err(TensorError::EmptyTensor);
        }
        if rows.checked_mul(cols) != Some(src.len()) {
            return Err(TensorError::ShapeMismatch);
        }
        if src.iter().any(|x| !x.is_finite()) {
            return Err(TensorError::NonFiniteInput);
        }
        let (data, scale) = simd::quantize_i8_sym(src);
        if data.len() != src.len() {
            return Err(TensorError::InvalidQuantization);
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err(TensorError::InvalidQuantization);
        }
        Ok(Self {
            rows,
            cols,
            scale,
            data,
        })
    }

    /// Reconstruct the `f32` values.
    pub fn dequantize(&self) -> Vec<f32> {
        simd::dequantize_i8_sym(&self.data, self.scale)
    }

    /// Multiply an `m x self.rows` activation block by this matrix.
    ///
    /// Returns an `m x self.cols` row-major result.
    pub fn matmul_f32(&self, a: &[f32], m: usize) -> Result<Vec<f32>, TensorError> {
        if m == 0 {
            return Err(TensorError::EmptyTensor);
        }
        let expected = m.checked_mul(self.rows).ok_or(TensorError::ShapeMismatch)?;
        if a.len() != expected {
            return Err(TensorError::ShapeMismatch);
        }
        if a.iter().any(|x| !x.is_finite()) {
            return Err(TensorError::NonFiniteInput);
        }
        // a is m x self.rows, weights are self.rows x self.cols.
        Ok(simd::matmul_i8_f32_acc(
            m, self.cols, self.rows, a, &self.data, self.scale,
        ))
    }
}

// ---------------------------------------------------------------------------
// Quantized I4
// ---------------------------------------------------------------------------

/// Symmetrically quantized 4-bit matrix, two values packed per byte.
#[derive(Debug, Clone)]
pub struct QuantizedI4Matrix {
    pub rows: usize,
    pub cols: usize,
    pub scale: f32,
    pub packed: Vec<u8>,
}

impl QuantizedI4Matrix {
    /// Quantize a row-major `rows x cols` slice into packed `i4`.
    pub fn quantize(src: &[f32], rows: usize, cols: usize) -> Result<Self, TensorError> {
        if rows == 0 || cols == 0 {
            return Err(TensorError::EmptyTensor);
        }
        if rows.checked_mul(cols) != Some(src.len()) {
            return Err(TensorError::ShapeMismatch);
        }
        if src.iter().any(|x| !x.is_finite()) {
            return Err(TensorError::NonFiniteInput);
        }
        let (packed, scale, _len) = simd::quantize_i4_packed(src);
        let expected_bytes = src.len().div_ceil(2);
        if packed.len() != expected_bytes {
            return Err(TensorError::InvalidQuantization);
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err(TensorError::InvalidQuantization);
        }
        Ok(Self {
            rows,
            cols,
            scale,
            packed,
        })
    }

    /// Reconstruct the `f32` values.
    pub fn dequantize(&self) -> Vec<f32> {
        let need = self.rows.saturating_mul(self.cols);
        simd::dequantize_i4_packed(&self.packed, self.scale, need)
    }

    /// Multiply an `m x self.rows` activation block by this matrix.
    ///
    /// Accumulates in `f32` on top of the dequantized weights.
    pub fn matmul_f32(&self, a: &[f32], m: usize) -> Result<Vec<f32>, TensorError> {
        if m == 0 {
            return Err(TensorError::EmptyTensor);
        }
        let expected = m.checked_mul(self.rows).ok_or(TensorError::ShapeMismatch)?;
        if a.len() != expected {
            return Err(TensorError::ShapeMismatch);
        }
        if a.iter().any(|x| !x.is_finite()) {
            return Err(TensorError::NonFiniteInput);
        }
        let w = self.dequantize();
        let mut out = vec![0.0f32; m * self.cols];
        for r in 0..m {
            let arow = &a[r * self.rows..(r + 1) * self.rows];
            let orow = &mut out[r * self.cols..(r + 1) * self.cols];
            for (k, &av) in arow.iter().enumerate() {
                if av == 0.0 {
                    continue;
                }
                let wrow = &w[k * self.cols..(k + 1) * self.cols];
                for (c, &wv) in wrow.iter().enumerate() {
                    orow[c] += av * wv;
                }
            }
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Surprise-split weights
// ---------------------------------------------------------------------------

/// Weight container that keeps a compressed matrix next to a dense surprise
/// gradient buffer.
#[derive(Debug, Clone, PartialEq)]
pub struct SurpriseSplitWeights {
    /// Compressed weight matrix (`i8` storage).
    pub weights: QuantizedI8Matrix,
    /// Dense gradient signal used by the surprise metric.
    pub surprise_grad: Vec<f32>,
}

impl SurpriseSplitWeights {
    /// Build from an `i8` matrix and a matching gradient buffer.
    pub fn new(weights: QuantizedI8Matrix, surprise_grad: Vec<f32>) -> Result<Self, TensorError> {
        if surprise_grad.len() != weights.rows * weights.cols {
            return Err(TensorError::ShapeMismatch);
        }
        if surprise_grad.iter().any(|x| !x.is_finite()) {
            return Err(TensorError::NonFiniteInput);
        }
        Ok(Self {
            weights,
            surprise_grad,
        })
    }

    /// Overflow-safe L2 norm of the surprise gradient.
    pub fn surprise_norm(&self) -> Result<f32, TensorError> {
        let mut acc = 0.0f64;
        for &x in &self.surprise_grad {
            if !x.is_finite() {
                return Err(TensorError::NonFiniteInput);
            }
            acc += (x as f64) * (x as f64);
        }
        let norm = acc.sqrt();
        if !norm.is_finite() {
            return Err(TensorError::NonFiniteInput);
        }
        Ok(norm as f32)
    }

    /// Replace the gradient buffer and return the new surprise norm.
    pub fn update_surprise(&mut self, grad: &[f32]) -> Result<f32, TensorError> {
        if grad.len() != self.surprise_grad.len() {
            return Err(TensorError::ShapeMismatch);
        }
        if grad.iter().any(|x| !x.is_finite()) {
            return Err(TensorError::NonFiniteInput);
        }
        self.surprise_grad.clear();
        self.surprise_grad.extend_from_slice(grad);
        self.surprise_norm()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    #[test]
    fn from_vec_validates_shape() {
        assert!(Tensor::from_vec(vec![1.0, 2.0], vec![2]).is_ok());
        assert_eq!(
            Tensor::from_vec(vec![1.0, 2.0], vec![3]),
            Err(TensorError::ShapeMismatch)
        );
        assert_eq!(
            Tensor::from_vec(vec![], vec![0]),
            Err(TensorError::EmptyTensor)
        );
        assert_eq!(
            Tensor::from_vec(vec![], vec![]),
            Err(TensorError::EmptyTensor)
        );
    }

    #[test]
    fn zeros_and_ones() {
        let z = Tensor::zeros(vec![2, 3]).unwrap();
        assert_eq!(z.len(), 6);
        assert!(z.to_vec().iter().all(|&x| x == 0.0));
        let o = Tensor::ones(vec![4]).unwrap();
        assert!(o.to_vec().iter().all(|&x| x == 1.0));
    }

    #[test]
    fn zero_copy_view_slices_share_storage() {
        let t = Tensor::from_vec((0..12).map(|i| i as f32).collect(), vec![3, 4]).unwrap();
        let v = t.view_slice(0, 1, 3).unwrap();
        assert_eq!(v.shape(), &[2, 4]);
        assert_eq!(v.to_vec(), vec![4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]);
        // Strong count grows: proves Arc sharing, no copy.
        assert!(std::sync::Arc::strong_count(&t.data) >= 2);

        let v2 = t.view_slice(1, 1, 3).unwrap();
        assert_eq!(v2.shape(), &[3, 2]);
        assert_eq!(v2.to_vec(), vec![1.0, 2.0, 5.0, 6.0, 9.0, 10.0]);

        assert_eq!(t.view_slice(0, 2, 2), Err(TensorError::OutOfBounds));
        assert_eq!(t.view_slice(0, 0, 4), Err(TensorError::OutOfBounds));
        assert_eq!(t.view_slice(9, 0, 1), Err(TensorError::OutOfBounds));
    }

    #[test]
    fn transpose_is_zero_copy() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]).unwrap();
        let tr = t.transpose_2d().unwrap();
        assert_eq!(tr.shape(), &[3, 2]);
        assert_eq!(tr.strides(), &[1, 3]);
        assert!(!tr.is_contiguous());
        assert_eq!(tr.to_vec(), vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
        assert!(std::sync::Arc::strong_count(&t.data) >= 2);
        assert_eq!(tr.get(&[2, 1]), Ok(6.0));
        // Round trip back.
        let back = tr.transpose_2d().unwrap();
        assert_eq!(back.shape(), t.shape());
        assert_eq!(back.to_vec(), t.to_vec());
    }

    #[test]
    fn reshape_preserves_data() {
        let t = Tensor::from_vec((0..6).map(|i| i as f32).collect(), vec![2, 3]).unwrap();
        let r = t.reshape(vec![3, 2]).unwrap();
        assert_eq!(r.shape(), &[3, 2]);
        assert_eq!(r.to_vec(), t.to_vec());
        assert_eq!(t.reshape(vec![5]), Err(TensorError::ShapeMismatch));
    }

    #[test]
    fn get_and_elementwise() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
        let b = Tensor::from_vec(vec![10.0, 20.0, 30.0, 40.0], vec![2, 2]).unwrap();
        assert_eq!(a.get(&[1, 0]), Ok(3.0));
        assert_eq!(a.get(&[2, 0]), Err(TensorError::OutOfBounds));
        assert_eq!(a.get(&[0]), Err(TensorError::ShapeMismatch));

        assert_eq!(a.add(&b).unwrap().to_vec(), vec![11.0, 22.0, 33.0, 44.0]);
        assert_eq!(b.sub(&a).unwrap().to_vec(), vec![9.0, 18.0, 27.0, 36.0]);
        assert_eq!(a.mul(&b).unwrap().to_vec(), vec![10.0, 40.0, 90.0, 160.0]);
        assert_eq!(a.scale(2.0).unwrap().to_vec(), vec![2.0, 4.0, 6.0, 8.0]);
    }

    #[test]
    fn relu_tanh_sum() {
        let t = Tensor::from_vec(vec![-1.0, 0.0, 2.0], vec![3]).unwrap();
        assert_eq!(t.relu().to_vec(), vec![0.0, 0.0, 2.0]);
        assert!(approx(t.tanh().to_vec()[2], 2.0f32.tanh(), 1e-6));
        assert_eq!(t.sum(), 1.0);
    }

    #[test]
    fn dot_products_match_contiguous_and_strided() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![4]).unwrap();
        let b = Tensor::from_vec(vec![5.0, 6.0, 7.0, 8.0], vec![4]).unwrap();
        assert_eq!(a.dot(&b).unwrap(), 70.0);

        let m = Tensor::from_vec((0..8).map(|i| i as f32).collect(), vec![2, 4]).unwrap();
        let col = m.view_slice(1, 0, 2).unwrap(); // [0,1],[4,5]
        let col2 = m.view_slice(1, 0, 2).unwrap();
        assert_eq!(col.dot(&col2).unwrap(), 0.0 + 1.0 + 16.0 + 25.0);
    }

    #[test]
    fn matmul_matches_reference() {
        // A: 2x3, B: 3x2
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]).unwrap();
        let b = Tensor::from_vec(vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0], vec![3, 2]).unwrap();
        let c = a.matmul(&b).unwrap();
        assert_eq!(c.shape(), &[2, 2]);
        // [1*7+2*9+3*11, 1*8+2*10+3*12] = [58, 64]
        // [4*7+5*9+6*11, 4*8+5*10+6*12] = [139, 154]
        assert_eq!(c.to_vec(), vec![58.0, 64.0, 139.0, 154.0]);

        let bad = Tensor::from_vec(vec![1.0, 2.0], vec![1, 2]).unwrap();
        assert_eq!(a.matmul(&bad), Err(TensorError::ShapeMismatch));
    }

    #[test]
    fn matmul_of_transposed_operand() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]).unwrap();
        let b = Tensor::from_vec(vec![7.0, 9.0, 11.0, 8.0, 10.0, 12.0], vec![2, 3]).unwrap();
        // a * b^T -> 2x2
        let c = a.matmul(&b.transpose_2d().unwrap()).unwrap();
        assert_eq!(c.to_vec(), vec![58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn quantized_i8_roundtrip_and_matmul() {
        let w: Vec<f32> = vec![0.1, -0.2, 0.3, -0.4, 0.5, -0.6];
        let q = QuantizedI8Matrix::quantize(&w, 2, 3).unwrap();
        assert_eq!(q.rows, 2);
        assert_eq!(q.cols, 3);
        assert_eq!(q.data.len(), 6);
        let dq = q.dequantize();
        for (a, b) in w.iter().zip(dq.iter()) {
            assert!((a - b).abs() < 0.02, "{a} vs {b}");
        }

        // a: 1x2 times w: 2x3 -> 1x3
        let a = vec![1.0f32, 2.0];
        let out = q.matmul_f32(&a, 1).unwrap();
        assert_eq!(out.len(), 3);
        // reference uses dequantized weights
        let expect0 = 1.0 * dq[0] + 2.0 * dq[3];
        let expect1 = 1.0 * dq[1] + 2.0 * dq[4];
        let expect2 = 1.0 * dq[2] + 2.0 * dq[5];
        assert!(approx(out[0], expect0, 1e-5));
        assert!(approx(out[1], expect1, 1e-5));
        assert!(approx(out[2], expect2, 1e-5));
    }

    #[test]
    fn quantized_i8_rejects_bad_input() {
        assert_eq!(
            QuantizedI8Matrix::quantize(&[1.0, 2.0], 3, 1),
            Err(TensorError::ShapeMismatch)
        );
        assert_eq!(
            QuantizedI8Matrix::quantize(&[f32::NAN, 1.0], 2, 1),
            Err(TensorError::NonFiniteInput)
        );
        assert_eq!(
            QuantizedI8Matrix::quantize(&[], 0, 1),
            Err(TensorError::EmptyTensor)
        );
    }

    #[test]
    fn quantized_i4_roundtrip_and_matmul() {
        let w: Vec<f32> = vec![0.1, -0.2, 0.3, -0.4, 0.5, -0.6];
        let q = QuantizedI4Matrix::quantize(&w, 2, 3).unwrap();
        assert_eq!(q.packed.len(), 3); // 6 values / 2 per byte
        let dq = q.dequantize();
        for (a, b) in w.iter().zip(dq.iter()) {
            assert!((a - b).abs() < 0.15, "{a} vs {b}");
        }

        let a = vec![1.0f32, 2.0];
        let out = q.matmul_f32(&a, 1).unwrap();
        assert_eq!(out.len(), 3);
        let expect0 = 1.0 * dq[0] + 2.0 * dq[3];
        assert!(approx(out[0], expect0, 1e-5));
    }

    #[test]
    fn surprise_split_norm_and_update() {
        let w = vec![0.1f32, -0.2, 0.3, -0.4];
        let q = QuantizedI8Matrix::quantize(&w, 2, 2).unwrap();
        let grad = vec![3.0f32, 4.0, 0.0, 0.0];
        let mut s = SurpriseSplitWeights::new(q, grad).unwrap();
        assert!(approx(s.surprise_norm().unwrap(), 5.0, 1e-6));

        // Overflow-safe: large values should still produce finite f64-based norm.
        let big = vec![1e30f32, 1e30, 0.0, 0.0];
        let norm = s.update_surprise(&big).unwrap();
        assert!(norm.is_finite());

        assert_eq!(
            s.update_surprise(&[1.0, 2.0]),
            Err(TensorError::ShapeMismatch)
        );
        assert!(s.surprise_norm().is_ok());
    }

    #[test]
    fn surprise_split_rejects_nan() {
        let q = QuantizedI8Matrix::quantize(&[0.1, 0.2], 1, 2).unwrap();
        assert_eq!(
            SurpriseSplitWeights::new(q.clone(), vec![f32::NAN, 0.0]),
            Err(TensorError::NonFiniteInput)
        );
        let mut s = SurpriseSplitWeights::new(q, vec![0.5, 0.5]).unwrap();
        assert_eq!(
            s.update_surprise(&[f32::INFINITY, 0.0]),
            Err(TensorError::NonFiniteInput)
        );
    }

    #[test]
    fn check_finite_and_flush_subnormals() {
        let t = Tensor::from_vec(vec![1e-40, 1.0, -2.0], vec![3]).unwrap();
        t.check_finite().unwrap();
        let f = t.flush_subnormals(1e-30);
        assert_eq!(f.to_vec(), vec![0.0, 1.0, -2.0]);

        let bad = Tensor::from_vec(vec![f32::NAN], vec![1]).unwrap();
        assert_eq!(bad.check_finite(), Err(TensorError::NonFiniteInput));
    }

    #[test]
    fn contiguous_slice_fast_path() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0], vec![3]).unwrap();
        assert!(t.as_contiguous_slice().is_some());
        let v = t.view_slice(0, 1, 3).unwrap();
        assert!(v.as_contiguous_slice().is_none()); // offset != 0
    }
}
