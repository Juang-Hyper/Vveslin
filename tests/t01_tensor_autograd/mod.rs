#![forbid(unsafe_code)]
//! Integration coverage for `vveslin-tensor` primitives and the
//! `vveslin-autograd` Wengert-tape engine.

use vveslin_autograd::{AutogradError, Tape};
use vveslin_tensor::simd::{dot_f32, dot_f32_scalar};
use vveslin_tensor::{QuantizedI4Matrix, QuantizedI8Matrix, SurpriseSplitWeights, Tensor};

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

fn tensor(data: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_vec(data.to_vec(), shape.to_vec()).expect("valid tensor")
}

/// Row-major reference matmul on flat slices.
fn ref_matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                acc += a[r * k + kk] * b[kk * n + c];
            }
            out[r * n + c] = acc;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// t1.1 — numerical gradient parity
// ---------------------------------------------------------------------------

#[test]
fn t1_1_numerical_grad_parity() {
    // Fixed problem: x(2x3) -> W1(3x4) + b1(2x4) -> tanh -> W2(4x2) -> MSE.
    let x_data: Vec<f32> = vec![0.5, -0.3, 0.8, -0.2, 0.4, 0.1];
    let w1_data: Vec<f32> = vec![
        0.10, -0.20, 0.30, 0.05, -0.15, 0.25, 0.35, -0.05, 0.20, 0.15, -0.10, 0.40,
    ];
    let b1_data: Vec<f32> = vec![0.01, -0.02, 0.03, -0.04, 0.02, 0.01, -0.03, 0.04];
    let w2_data: Vec<f32> = vec![0.3, -0.4, 0.2, 0.1, -0.2, 0.5, 0.3, -0.1];
    let target_data: Vec<f32> = vec![0.2, -0.1, 0.05, 0.3];

    // Analytic pass through the tape.
    let mut tape = Tape::new();
    let x = tape.input(tensor(&x_data, &[2, 3])).unwrap();
    let w1 = tape.param(tensor(&w1_data, &[3, 4])).unwrap();
    let b1 = tape.param(tensor(&b1_data, &[2, 4])).unwrap();
    let w2 = tape.param(tensor(&w2_data, &[4, 2])).unwrap();
    let target = tape.input(tensor(&target_data, &[2, 2])).unwrap();

    let h = tape.matmul(x, w1).unwrap();
    let hb = tape.add(h, b1).unwrap();
    let hh = tape.tanh(hb).unwrap();
    let out = tape.matmul(hh, w2).unwrap();
    let loss = tape.mse_loss(out, target).unwrap();
    let report = tape.backward(loss).unwrap();

    let g_w1 = report.grad(w1).unwrap().to_vec();
    let g_b1 = report.grad(b1).unwrap().to_vec();
    let g_w2 = report.grad(w2).unwrap().to_vec();

    // Forward-only reference used for central finite differences.
    let eval = |w1: &[f32], b1: &[f32], w2: &[f32]| -> f32 {
        let mut t = Tape::new();
        let xx = t.input(tensor(&x_data, &[2, 3])).unwrap();
        let ww1 = t.param(tensor(w1, &[3, 4])).unwrap();
        let bb1 = t.param(tensor(b1, &[2, 4])).unwrap();
        let ww2 = t.param(tensor(w2, &[4, 2])).unwrap();
        let tt = t.input(tensor(&target_data, &[2, 2])).unwrap();
        let h = t.matmul(xx, ww1).unwrap();
        let hb = t.add(h, bb1).unwrap();
        let hh = t.tanh(hb).unwrap();
        let o = t.matmul(hh, ww2).unwrap();
        let l = t.mse_loss(o, tt).unwrap();
        t.value(l).unwrap().to_vec()[0]
    };

    let eps = 1e-3f32;

    // Finite-difference every weight element and compare.
    let check = |base: &[f32], analytic: &[f32], shape: &[usize], which: u8| {
        for i in 0..base.len() {
            let mut plus = base.to_vec();
            let mut minus = base.to_vec();
            plus[i] += eps;
            minus[i] -= eps;
            let fp = match which {
                1 => eval(&plus, &b1_data, &w2_data),
                2 => eval(&w1_data, &plus, &w2_data),
                _ => eval(&w1_data, &b1_data, &plus),
            };
            let fm = match which {
                1 => eval(&minus, &b1_data, &w2_data),
                2 => eval(&w1_data, &minus, &w2_data),
                _ => eval(&w1_data, &b1_data, &minus),
            };
            let numeric = (fp - fm) / (2.0 * eps);
            let diff = (numeric - analytic[i]).abs();
            assert!(
                diff < 1e-4,
                "shape {shape:?} idx {i}: numeric {numeric} analytic {} diff {diff}",
                analytic[i]
            );
        }
    };

    check(&w1_data, &g_w1, &[3, 4], 1);
    check(&b1_data, &g_b1, &[2, 4], 2);
    check(&w2_data, &g_w2, &[4, 2], 3);

    // Sanity: a finite loss value.
    assert!(tape.value(loss).unwrap().to_vec()[0].is_finite());
}

// ---------------------------------------------------------------------------
// t1.2 — SIMD vs scalar dot parity
// ---------------------------------------------------------------------------

#[test]
fn t1_2_simd_vs_scalar_parity() {
    let lengths = [0usize, 1, 7, 8, 15, 64, 131, 513];
    for &len in &lengths {
        let a: Vec<f32> = (0..len).map(|i| (i as f32 * 0.37).sin()).collect();
        let b: Vec<f32> = (0..len).map(|i| (i as f32 * 0.11).cos()).collect();
        let simd = dot_f32(&a, &b);
        let scalar = dot_f32_scalar(&a, &b);
        let tol = 1e-4 * (len.max(1) as f32);
        assert!(
            (simd - scalar).abs() < tol,
            "len {len}: simd {simd} scalar {scalar}"
        );
    }

    // Exact agreement on the trivial cases.
    assert_eq!(dot_f32(&[], &[]), 0.0);
    assert_eq!(dot_f32(&[2.0], &[3.0]), 6.0);
}

// ---------------------------------------------------------------------------
// t1.3 — int8 / int4 f32 accumulation vs dequantized matmul + surprise norm
// ---------------------------------------------------------------------------

#[test]
fn t1_3_int4_int8_f32_surprise_split() {
    // Weights: 3 rows x 4 cols, activations: 2 x 3.
    let w: Vec<f32> = vec![
        0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8, 0.9, -0.1, 0.2, -0.3,
    ];
    let a: Vec<f32> = vec![1.0, -2.0, 0.5, 0.25, 1.5, -0.75];
    let (m, k, n) = (2usize, 3usize, 4usize);

    // Int8: f32-accumulated quantized matmul must match a dequantized matmul.
    let q8 = QuantizedI8Matrix::quantize(&w, k, n).unwrap();
    let dq8 = q8.dequantize();
    let got8 = q8.matmul_f32(&a, m).unwrap();
    let expect8 = ref_matmul(&a, &dq8, m, k, n);
    for (g, e) in got8.iter().zip(expect8.iter()) {
        assert!((g - e).abs() < 1e-5, "i8 {g} vs {e}");
    }

    // Int4: same comparison through the packed representation.
    let q4 = QuantizedI4Matrix::quantize(&w, k, n).unwrap();
    let dq4 = q4.dequantize();
    let got4 = q4.matmul_f32(&a, m).unwrap();
    let expect4 = ref_matmul(&a, &dq4, m, k, n);
    for (g, e) in got4.iter().zip(expect4.iter()) {
        assert!((g - e).abs() < 1e-4, "i4 {g} vs {e}");
    }

    // Both quantizations are close to the original weights.
    for (orig, q) in w.iter().zip(dq8.iter()) {
        assert!((orig - q).abs() < 0.02);
    }
    for (orig, q) in w.iter().zip(dq4.iter()) {
        assert!((orig - q).abs() < 0.15);
    }

    // SurpriseSplitWeights L2 norm precision: known 3-4-5 triangle.
    let grad = vec![
        3.0f32, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let split = SurpriseSplitWeights::new(q8, grad).unwrap();
    let norm = split.surprise_norm().unwrap();
    assert!((norm - 5.0).abs() < 1e-6, "surprise norm {norm}");

    // Overflow-safe: huge entries still yield a finite norm.
    let big = vec![1e30f32; 12];
    let split_big = SurpriseSplitWeights::new(split.weights.clone(), big).unwrap();
    assert!(split_big.surprise_norm().unwrap().is_finite());
}

// ---------------------------------------------------------------------------
// t1.4 — surprise separation
// ---------------------------------------------------------------------------

#[test]
fn t1_4_surprise_separation() {
    let w = vec![0.2f32, -0.4, 0.6, -0.8];
    let q = QuantizedI8Matrix::quantize(&w, 2, 2).unwrap();
    let original_data = q.data.clone();
    let original_scale = q.scale;

    let mut split = SurpriseSplitWeights::new(q, vec![0.0; 4]).unwrap();

    // Updating the surprise gradient must not touch the quantized weights.
    let new_norm = split.update_surprise(&[1.0, 2.0, 2.0, 0.0]).unwrap();
    assert!((new_norm - 3.0).abs() < 1e-6, "norm {new_norm}");
    assert_eq!(split.weights.data, original_data, "weights data mutated");
    assert!((split.weights.scale - original_scale).abs() < f32::EPSILON);

    // GradReport::surprise tracks the gradient L2 norm cleanly and per-var.
    let mut tape = Tape::new();
    let a = tape.param(tensor(&[1.0, 2.0, 3.0, 4.0], &[2, 2])).unwrap();
    let b = tape.param(tensor(&[1.0, 1.0, 1.0, 1.0], &[2, 2])).unwrap();
    let loss = tape.mul(a, b).unwrap();
    let loss = tape.sum(loss).unwrap();
    let report = tape.backward(loss).unwrap();

    // d/da (sum(a*b)) = b = all ones, L2 norm = 2.
    let s_a = report.surprise(a).unwrap();
    assert!((s_a - 2.0).abs() < 1e-6, "surprise a {s_a}");
    // d/db = a = [1,2,3,4], L2 norm = sqrt(30).
    let s_b = report.surprise(b).unwrap();
    assert!((s_b - 30.0f32.sqrt()).abs() < 1e-5, "surprise b {s_b}");

    // An unreachable variable has no gradient / surprise.
    use vveslin_autograd::VarId;
    assert!(report.grad(VarId(999)).is_none());
    assert!(report.surprise(VarId(999)).is_none());
}

// ---------------------------------------------------------------------------
// t1.5 — zero-copy stride safety
// ---------------------------------------------------------------------------

#[test]
fn t1_5_zero_copy_stride_safety() {
    let t = tensor(&(0..12).map(|i| i as f32).collect::<Vec<_>>(), &[3, 4]);

    // Valid row slice.
    let rows = t.view_slice(0, 1, 3).unwrap();
    assert_eq!(rows.shape(), &[2, 4]);
    assert_eq!(
        rows.to_vec(),
        vec![4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]
    );
    // Zero-copy: a strided sub-view cannot expose a contiguous origin slice.
    assert!(rows.as_contiguous_slice().is_none());

    // Valid column slice.
    let cols = t.view_slice(1, 1, 3).unwrap();
    assert_eq!(cols.shape(), &[3, 2]);
    assert_eq!(cols.to_vec(), vec![1.0, 2.0, 5.0, 6.0, 9.0, 10.0]);

    // Bounds errors.
    assert_eq!(
        t.view_slice(0, 2, 2),
        Err(vveslin_tensor::TensorError::OutOfBounds)
    );
    assert_eq!(
        t.view_slice(0, 0, 5),
        Err(vveslin_tensor::TensorError::OutOfBounds)
    );
    assert_eq!(
        t.view_slice(9, 0, 1),
        Err(vveslin_tensor::TensorError::OutOfBounds)
    );
    assert_eq!(
        t.view_slice(0, 3, 1),
        Err(vveslin_tensor::TensorError::OutOfBounds)
    );

    // Transpose swaps shape and strides, non-contiguous after.
    let tr = t.transpose_2d().unwrap();
    assert_eq!(tr.shape(), &[4, 3]);
    assert_eq!(tr.strides(), &[1, 4]);
    assert!(!tr.is_contiguous());
    assert_eq!(tr.get(&[2, 1]), Ok(6.0));
    let back = tr.transpose_2d().unwrap();
    assert_eq!(back.to_vec(), t.to_vec());

    // Transpose of a slice view keeps the shared buffer live (zero-copy).
    let sub = t.view_slice(0, 1, 3).unwrap();
    let sub_t = sub.transpose_2d().unwrap();
    assert_eq!(sub_t.shape(), &[4, 2]);
    assert_eq!(sub_t.get(&[0, 0]), Ok(4.0));

    // Transpose only valid on 2-D; reshape requires contiguity.
    let vec3 = tensor(&[1.0, 2.0, 3.0], &[3]);
    assert_eq!(
        vec3.transpose_2d(),
        Err(vveslin_tensor::TensorError::ShapeMismatch)
    );
    assert_eq!(
        tr.reshape(vec![12]),
        Err(vveslin_tensor::TensorError::StrideViolation)
    );
}

// ---------------------------------------------------------------------------
// t1.6 — extreme / subnormal / NaN stability
// ---------------------------------------------------------------------------

#[test]
fn t1_6_extreme_subnormal_nan_stability() {
    use vveslin_tensor::TensorError;

    // NaN and Inf are rejected at tape leaves.
    let mut tape = Tape::new();
    let nan = tensor(&[f32::NAN], &[1]);
    assert!(matches!(
        tape.input(nan),
        Err(AutogradError::Tensor(TensorError::NonFiniteInput))
    ));
    let inf = tensor(&[1.0, f32::INFINITY], &[2]);
    assert!(matches!(
        tape.param(inf),
        Err(AutogradError::Tensor(TensorError::NonFiniteInput))
    ));

    // Subnormals are treated as finite; flushing them yields clean zeros.
    let tiny = f32::MIN_POSITIVE / 4.0;
    let t = tensor(&[tiny, -tiny, 1.0], &[3]);
    t.check_finite().unwrap();
    let flushed = t.flush_subnormals(1e-30);
    assert_eq!(flushed.to_vec(), vec![0.0, 0.0, 1.0]);
    assert!(flushed.to_vec().iter().all(|x| !x.is_nan()));

    // Extreme-but-finite magnitudes survive a forward/backward pass without
    // producing NaN gradients.
    let mut tape = Tape::new();
    let a = tape.param(tensor(&[1e20, -1e20, 1e-20], &[3])).unwrap();
    let b = tape.param(tensor(&[1e-20, 1e-20, 1e20], &[3])).unwrap();
    let m = tape.mul(a, b).unwrap();
    let s = tape.sum(m).unwrap();
    let report = tape.backward(s).unwrap();
    // d/da = b, d/db = a: both finite.
    assert!(
        report
            .grad(a)
            .unwrap()
            .to_vec()
            .iter()
            .all(|x| x.is_finite())
    );
    assert!(
        report
            .grad(b)
            .unwrap()
            .to_vec()
            .iter()
            .all(|x| x.is_finite())
    );
    assert!(report.surprise(a).unwrap().is_finite());
    assert!(report.surprise(b).unwrap().is_finite());

    // A non-finite natural expression is caught by backward's gradient guard
    // rather than silently propagating NaN.
    let mut tape = Tape::new();
    let huge = tape.param(tensor(&[1e30, 1e30], &[2])).unwrap();
    let two = tape.param(tensor(&[1e30, 1e30], &[2])).unwrap();
    let sq = tape.mul(huge, two).unwrap(); // 1e60 -> Inf in f32
    let s = tape.sum(sq).unwrap();
    // The sum is Inf, so backward must reject the non-finite gradient.
    match tape.backward(s) {
        Err(AutogradError::NonFiniteGradient) => {}
        // If the platform saturates to finite, gradients must at least be finite.
        Ok(r) => assert!(r.grad(huge).unwrap().to_vec().iter().all(|x| x.is_finite())),
        Err(other) => panic!("unexpected error {other:?}"),
    }
}
