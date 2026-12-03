//! Portable SIMD kernels for `vveslin-tensor`.
//!
//! Design constraints:
//!
//! * **Zero external crates.** Only `core` / `std` are used.
//! * **Runtime dispatch on x86_64.** The AVX2 kernels are only called after
//!   `is_x86_feature_detected!("avx2")` succeeds, so the binary stays usable on
//!   CPUs that predate AVX2 (and on non-x86 targets).
//! * **Scalar reference paths.** [`dot_f32_scalar`] is a plain, safe
//!   implementation kept around so the SIMD path can be parity-tested against
//!   it.
//! * Every `unsafe` block carries a `// SAFETY:` comment stating the invariant
//!   that makes it sound.

#![allow(clippy::needless_range_loop)]

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// Width of the cache tile used by [`tiled_gemm_f32`].
pub const GEMM_TILE: usize = 32;

// ---------------------------------------------------------------------------
// Dot product
// ---------------------------------------------------------------------------

/// Computes the dot product of two equally sized `f32` slices.
///
/// Uses AVX2 when the CPU supports it at runtime, otherwise falls back to
/// [`dot_f32_scalar`].
///
/// # Panics
///
/// Panics if `a.len() != b.len()`.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dot_f32: slice length mismatch");

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: the runtime feature check above guarantees AVX2 is
            // available on this CPU before entering the `#[target_feature]`
            // function. `dot_f32_avx2` receives slices that have already been
            // proven equal-length and it bounds every load by `len`.
            return unsafe { dot_f32_avx2(a, b) };
        }
    }

    dot_f32_scalar(a, b)
}

/// Pure, safe scalar dot product. Reference implementation for parity tests.
///
/// Uses four independent accumulators so the compiler can still emit decent
/// code, but performs no explicit intrinsics.
///
/// # Panics
///
/// Panics if `a.len() != b.len()`.
pub fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dot_f32_scalar: slice length mismatch");

    let len = a.len();
    let chunks = len / 4;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    for i in 0..chunks {
        let j = i * 4;
        acc0 += a[j] * b[j];
        acc1 += a[j + 1] * b[j + 1];
        acc2 += a[j + 2] * b[j + 2];
        acc3 += a[j + 3] * b[j + 3];
    }

    let mut sum = (acc0 + acc1) + (acc2 + acc3);
    for i in (chunks * 4)..len {
        sum += a[i] * b[i];
    }
    sum
}

/// AVX2 dot product: 8 lanes per iteration plus an exact scalar tail.
///
/// # Safety
///
/// The caller must ensure AVX2 is available at runtime and that `a.len() ==
/// b.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len();
    let chunks = len / 8;

    let mut acc = _mm256_setzero_ps();

    // SAFETY: `chunks * 8 <= len` holds by construction of `chunks`, so every
    // 8-lane unaligned load at offset `i * 8` reads within the bounds of both
    // slices (`a.len() == b.len()` is a precondition of this function). The
    // pointers come from live, shared references valid for the whole call.
    unsafe {
        let pa = a.as_ptr();
        let pb = b.as_ptr();

        for i in 0..chunks {
            let off = i * 8;
            let va = _mm256_loadu_ps(pa.add(off));
            let vb = _mm256_loadu_ps(pb.add(off));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(va, vb));
        }
    }

    // SAFETY: AVX2 is active on this function (`#[target_feature(enable = "avx2")]`).
    let mut sum = unsafe { hsum256_ps(acc) };

    // Exact scalar tail so no element is skipped or double counted.
    for i in (chunks * 8)..len {
        sum += a[i] * b[i];
    }

    sum
}

/// Horizontal sum of an 8-lane `f32` vector.
///
/// # Safety
///
/// The caller must ensure AVX2 is available at runtime.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let mut s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
    _mm_cvtss_f32(s)
}

// ---------------------------------------------------------------------------
// AXPY: y += alpha * x
// ---------------------------------------------------------------------------

/// Computes `y[i] += alpha * x[i]` for every `i`.
///
/// # Panics
///
/// Panics if `x.len() != y.len()`.
#[inline]
pub fn axpy_f32(alpha: f32, x: &[f32], y: &mut [f32]) {
    assert_eq!(x.len(), y.len(), "axpy_f32: slice length mismatch");

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was just detected at runtime. The slices are equal
            // in length and immutable/mutable borrows prove they do not alias,
            // so the vector loads and stores stay in bounds and in disjoint
            // memory.
            unsafe { axpy_f32_avx2(alpha, x, y) };
            return;
        }
    }

    axpy_f32_scalar(alpha, x, y);
}

/// Safe scalar AXPY. Reference implementation.
///
/// # Panics
///
/// Panics if `x.len() != y.len()`.
pub fn axpy_f32_scalar(alpha: f32, x: &[f32], y: &mut [f32]) {
    assert_eq!(x.len(), y.len(), "axpy_f32_scalar: slice length mismatch");
    for (yi, xi) in y.iter_mut().zip(x.iter()) {
        *yi += alpha * xi;
    }
}

/// AVX2 AXPY with a scalar tail.
///
/// # Safety
///
/// The caller must ensure AVX2 is available at runtime, `x.len() == y.len()`,
/// and that `x` and `y` do not overlap.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn axpy_f32_avx2(alpha: f32, x: &[f32], y: &mut [f32]) {
    let len = x.len();
    let chunks = len / 8;
    let va = _mm256_set1_ps(alpha);

    // SAFETY: `chunks * 8 <= len`, so each 8-lane load from `x` and each
    // load/store pair at the same offset in `y` is in bounds. `x` and `y` are
    // disjoint by Rust's aliasing rules (`&[f32]` vs `&mut [f32]`).
    unsafe {
        let px = x.as_ptr();
        let py = y.as_mut_ptr();

        for i in 0..chunks {
            let off = i * 8;
            let xv = _mm256_loadu_ps(px.add(off));
            let yv = _mm256_loadu_ps(py.add(off));
            let r = _mm256_add_ps(yv, _mm256_mul_ps(va, xv));
            _mm256_storeu_ps(py.add(off), r);
        }
    }

    for i in (chunks * 8)..len {
        y[i] += alpha * x[i];
    }
}

// ---------------------------------------------------------------------------
// Cache-tiled GEMM
// ---------------------------------------------------------------------------

/// ``C += A * B`` for row-major matrices.
///
/// * `a` is `m x k`
/// * `b` is `k x n`
/// * `c` is `m x n` and is **accumulated into**
///
/// The loops are blocked into [`GEMM_TILE`] x [`GEMM_TILE] tiles so that the
/// working set stays inside L1/L2. Each inner reduction gathers a `k`-tile of a
/// column of `b` into a small contiguous buffer and then uses [`dot_f32`], which
/// means the AVX2 path is used for the arithmetic without any strided loads.
///
/// # Panics
///
/// Panics if `a`, `b` or `c` do not have the expected lengths.
pub fn tiled_gemm_f32(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    assert_eq!(a.len(), m * k, "tiled_gemm_f32: `a` must be m*k");
    assert_eq!(b.len(), k * n, "tiled_gemm_f32: `b` must be k*n");
    assert_eq!(c.len(), m * n, "tiled_gemm_f32: `c` must be m*n");

    // Tile accumulators: one for the output tile, one scratch buffer used to
    // make a column of `b` contiguous. Both are small enough for the stack.
    let mut acc = [[0.0f32; GEMM_TILE]; GEMM_TILE];
    let mut bcol = [0.0f32; GEMM_TILE];

    let mut i0 = 0;
    while i0 < m {
        let i1 = (i0 + GEMM_TILE).min(m);
        let tile_rows = i1 - i0;

        let mut j0 = 0;
        while j0 < n {
            let j1 = (j0 + GEMM_TILE).min(n);
            let tile_cols = j1 - j0;

            for r in 0..tile_rows {
                for col in 0..tile_cols {
                    acc[r][col] = 0.0;
                }
            }

            let mut p0 = 0;
            while p0 < k {
                let p1 = (p0 + GEMM_TILE).min(k);
                let tile_k = p1 - p0;

                for col in 0..tile_cols {
                    // Gather `b[p0..p1, j0+col]` into a contiguous buffer.
                    for t in 0..tile_k {
                        bcol[t] = b[(p0 + t) * n + (j0 + col)];
                    }
                    let b_slice = &bcol[..tile_k];

                    for r in 0..tile_rows {
                        let start = (i0 + r) * k + p0;
                        let a_slice = &a[start..start + tile_k];
                        acc[r][col] += dot_f32(a_slice, b_slice);
                    }
                }

                p0 = p1;
            }

            for r in 0..tile_rows {
                let row = (i0 + r) * n;
                for col in 0..tile_cols {
                    c[row + j0 + col] += acc[r][col];
                }
            }

            j0 = j1;
        }

        i0 = i1;
    }
}

// ---------------------------------------------------------------------------
// Quantization
// ---------------------------------------------------------------------------

/// Symmetric per-tensor `f32 -> i8` quantization.
///
/// Returns `(q, scale)` such that `x ~= q[i] as f32 * scale`. The quantized
/// values use the full signed range `[-127, 127]` (`-128` is avoided so that
/// negation stays symmetric).
///
/// A constant-zero (or non-finite) input yields all-zero codes and `scale = 0`.
pub fn quantize_i8_sym(src: &[f32]) -> (Vec<i8>, f32) {
    let mut amax = 0.0f32;
    for &v in src {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }

    if amax <= 0.0 || !amax.is_finite() {
        return (vec![0i8; src.len()], 0.0);
    }

    let scale = amax / 127.0;
    let inv = 1.0 / scale;

    let mut q = Vec::with_capacity(src.len());
    for &v in src {
        let r = (v * inv).round().clamp(-127.0, 127.0);
        q.push(r as i8);
    }

    (q, scale)
}

/// Dequantizes codes produced by [`quantize_i8_sym`].
pub fn dequantize_i8_sym(q: &[i8], scale: f32) -> Vec<f32> {
    q.iter().map(|&v| v as f32 * scale).collect()
}

/// Symmetric `f32 -> i4` quantization, two codes packed per byte.
///
/// The low nibble holds the even-indexed element, the high nibble the
/// odd-indexed one. Codes live in `[-8, 7]` (two's complement, 4 bit).
///
/// Returns `(packed, scale, original_len)`; an odd trailing element leaves the
/// upper nibble of the last byte at zero.
pub fn quantize_i4_packed(src: &[f32]) -> (Vec<u8>, f32, usize) {
    let len = src.len();
    let packed_len = len.div_ceil(2);

    let mut amax = 0.0f32;
    for &v in src {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }

    if amax <= 0.0 || !amax.is_finite() {
        return (vec![0u8; packed_len], 0.0, len);
    }

    let scale = amax / 7.0;
    let inv = 1.0 / scale;

    let mut packed = vec![0u8; packed_len];

    for (i, &v) in src.iter().enumerate() {
        let code = (v * inv).round().clamp(-8.0, 7.0) as i8;
        let nibble = (code as u8) & 0x0F;
        let byte = i >> 1;
        if i & 1 == 0 {
            packed[byte] = nibble;
        } else {
            packed[byte] |= nibble << 4;
        }
    }

    (packed, scale, len)
}

/// Unpacks the first `len` codes produced by [`quantize_i4_packed`].
pub fn dequantize_i4_packed(packed: &[u8], scale: f32, len: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let byte = packed[i >> 1];
        let raw = if i & 1 == 0 { byte & 0x0F } else { byte >> 4 };
        // Sign-extend the 4-bit two's complement value.
        let code = if raw & 0x08 != 0 {
            (raw as i32) - 16
        } else {
            raw as i32
        };
        out.push(code as f32 * scale);
    }
    out
}

// ---------------------------------------------------------------------------
// Int8 weights x f32 activations
// ---------------------------------------------------------------------------

/// ``C = A * dequant(B_q)`` with an `f32` accumulator.
///
/// * `a` is `m x k`, `f32`
/// * `b_q` is `k x n`, symmetric `i8` codes (see [`quantize_i8_sym`])
/// * the result is `m x n`
///
/// The integer products are accumulated in `f32` and the single per-tensor
/// `b_scale` is applied once at the end of each row, which keeps the error of
/// the dequantization inside the accumulation.
///
/// # Panics
///
/// Panics if `a.len() != m * k` or `b_q.len() != k * n`.
pub fn matmul_i8_f32_acc(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b_q: &[i8],
    b_scale: f32,
) -> Vec<f32> {
    assert_eq!(a.len(), m * k, "matmul_i8_f32_acc: `a` must be m*k");
    assert_eq!(b_q.len(), k * n, "matmul_i8_f32_acc: `b_q` must be k*n");

    let mut out = vec![0.0f32; m * n];

    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let o_row = &mut out[i * n..(i + 1) * n];

        for p in 0..k {
            let av = a_row[p];
            if av == 0.0 {
                continue;
            }
            let b_row = &b_q[p * n..(p + 1) * n];
            for j in 0..n {
                o_row[j] += av * b_row[j] as f32;
            }
        }

        for j in 0..n {
            o_row[j] *= b_scale;
        }
    }

    out
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs()))
    }

    fn ramp(len: usize, f: impl Fn(usize) -> f32) -> Vec<f32> {
        (0..len).map(f).collect()
    }

    #[test]
    fn dot_simd_matches_scalar() {
        for len in [0usize, 1, 3, 7, 8, 9, 16, 31, 64, 257, 1000] {
            let a = ramp(len, |i| (i as f32 * 0.37).sin());
            let b = ramp(len, |i| (i as f32 * 0.11).cos() + 1.5);
            let simd = dot_f32(&a, &b);
            let scalar = dot_f32_scalar(&a, &b);
            assert!(close(simd, scalar, 1e-5), "len={len}: {simd} != {scalar}");
        }
    }

    #[test]
    fn dot_known_values() {
        let a = [1.0f32, 2.0, 3.0, 4.0];
        let b = [5.0f32, 6.0, 7.0, 8.0];
        assert_eq!(dot_f32_scalar(&a, &b), 70.0);
        assert!(close(dot_f32(&a, &b), 70.0, 1e-6));
    }

    #[test]
    fn axpy_accumulates() {
        let x: Vec<f32> = (0..37).map(|i| i as f32).collect();
        let mut y = vec![1.0f32; 37];
        axpy_f32(0.5, &x, &mut y);
        for i in 0..37 {
            let expect = 1.0 + 0.5 * i as f32;
            assert!(close(y[i], expect, 1e-6), "i={i}: {} != {expect}", y[i]);
        }
    }

    #[test]
    fn gemm_matches_naive() {
        let (m, n, k) = (37usize, 41usize, 29usize);
        let a: Vec<f32> = ramp(m * k, |i| (i as f32 * 0.013).cos());
        let b: Vec<f32> = ramp(k * n, |i| (i as f32 * 0.021).sin());

        let mut c = vec![0.0f32; m * n];
        tiled_gemm_f32(m, n, k, &a, &b, &mut c);

        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for p in 0..k {
                    acc += a[i * k + p] * b[p * n + j];
                }
                assert!(
                    close(c[i * n + j], acc, 1e-4),
                    "({i},{j}): {} != {acc}",
                    c[i * n + j]
                );
            }
        }
    }

    #[test]
    fn i8_roundtrip_is_bounded() {
        let src = ramp(300, |i| ((i as f32) - 150.0) / 37.0);
        let (q, scale) = quantize_i8_sym(&src);
        assert_eq!(q.len(), src.len());
        assert!(q.iter().all(|&v| (-127..=127).contains(&v)));
        let back = dequantize_i8_sym(&q, scale);
        for i in 0..src.len() {
            assert!(
                (back[i] - src[i]).abs() <= scale * 0.5 + 1e-6,
                "i={i}: {} vs {}",
                back[i],
                src[i]
            );
        }
    }

    #[test]
    fn i8_handles_zero_input() {
        let (q, scale) = quantize_i8_sym(&[0.0, 0.0, 0.0]);
        assert_eq!(scale, 0.0);
        assert!(q.iter().all(|&v| v == 0));
        assert_eq!(dequantize_i8_sym(&q, scale), vec![0.0, 0.0, 0.0]);
    }

    #[test]
    fn i4_packing_roundtrip() {
        let src: Vec<f32> = vec![1.0, -1.0, 0.5, -0.25, 0.0, 0.75, -0.9];
        let (packed, scale, len) = quantize_i4_packed(&src);
        assert_eq!(len, src.len());
        assert_eq!(packed.len(), src.len().div_ceil(2));
        let back = dequantize_i4_packed(&packed, scale, len);
        assert_eq!(back.len(), len);
        for i in 0..len {
            assert!(
                (back[i] - src[i]).abs() <= scale * 0.5 + 1e-6,
                "i={i}: {} vs {}",
                back[i],
                src[i]
            );
        }
    }

    #[test]
    fn int8_matmul_matches_f32_path() {
        let (m, n, k) = (7usize, 5usize, 9usize);
        let a: Vec<f32> = ramp(m * k, |i| (i as f32 * 0.3).sin());
        let b: Vec<f32> = ramp(k * n, |i| (i as f32 * 0.7).cos());

        let (b_q, b_scale) = quantize_i8_sym(&b);
        let fast = matmul_i8_f32_acc(m, n, k, &a, &b_q, b_scale);
        let b_deq = dequantize_i8_sym(&b_q, b_scale);

        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for p in 0..k {
                    acc += a[i * k + p] * b_deq[p * n + j];
                }
                assert!(
                    close(fast[i * n + j], acc, 1e-4),
                    "({i},{j}): {} != {acc}",
                    fast[i * n + j]
                );
            }
        }
    }
}
