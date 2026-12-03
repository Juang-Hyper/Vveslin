#![forbid(unsafe_code)]

//! T12.3 / T12.4: E-Graph operator fusion equivalence & bandwidth reduction.

use vveslin_compiler::{ActivationKind, EGraphOptimizer, KernelGraph, execute_unfused};
use vveslin_gpu::{ComputeBackendKind, GpuComputeBackend, GpuHealth};
use vveslin_tensor::simd::tiled_gemm_f32;

#[test]
fn t12_1_dynamic_opencl_vulkan_load_and_1tick_fallback() {
    let mut probed = GpuComputeBackend::probe_and_init();
    // Whether host has OpenCL/Vulkan driver or not, 1-tick compute succeeds deterministically.
    let res = probed
        .matmul_f32(2, 2, 2, &[1.0, 2.0, 3.0, 4.0], &[5.0, 6.0, 7.0, 8.0])
        .unwrap();
    assert_eq!(res, vec![19.0, 22.0, 43.0, 50.0]);

    let mut fallback = GpuComputeBackend::new_forced_fallback();
    assert_eq!(fallback.backend_kind(), ComputeBackendKind::CpuSimdFallback);
    assert_eq!(fallback.health(), GpuHealth::FallbackCpu);
    let res2 = fallback
        .matmul_f32(2, 2, 2, &[1.0, 2.0, 3.0, 4.0], &[5.0, 6.0, 7.0, 8.0])
        .unwrap();
    assert_eq!(res, res2);
}

#[test]
fn t12_2_gpu_vs_cpu_numerical_parity() {
    let mut gpu = GpuComputeBackend::probe_and_init();
    let (m, n, k) = (9usize, 7usize, 11usize);
    let a: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.13).sin()).collect();
    let b: Vec<f32> = (0..k * n).map(|i| ((i as f32) * 0.21).cos()).collect();

    let gpu_out = gpu.matmul_f32(m, n, k, &a, &b).unwrap();
    let mut cpu_out = vec![0.0f32; m * n];
    tiled_gemm_f32(m, n, k, &a, &b, &mut cpu_out);

    for (g, c) in gpu_out.iter().zip(cpu_out.iter()) {
        assert!((g - c).abs() < 1e-5, "GPU/CPU parity mismatch: {g} vs {c}");
    }
}

#[test]
fn t12_5_gpu_device_lost_recovery() {
    let mut gpu = GpuComputeBackend::probe_and_init();
    gpu.simulate_device_lost();
    assert_eq!(gpu.health(), GpuHealth::DeviceLost);
    assert_eq!(gpu.backend_kind(), ComputeBackendKind::CpuSimdFallback);

    // Execution must still complete in the very same tick via CPU SIMD fallback.
    let dot = gpu.dot_f32(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]).unwrap();
    assert!((dot - 32.0).abs() < 1e-5);

    let recovered = gpu.recover_device();
    assert!(matches!(
        recovered,
        ComputeBackendKind::OpenCl
            | ComputeBackendKind::Vulkan
            | ComputeBackendKind::CpuSimdFallback
    ));
}

#[test]
fn t12_3_egraph_fusion_equivalence() {
    // Chain 1: MatMul -> AddBias -> Tanh -> QuantizeI8
    let mut g = KernelGraph::new();
    let a = g.add_input(3, 4);
    let b = g.add_input(4, 5);
    let bias = g.add_input(1, 5);
    let mm = g.add_matmul(a, b).unwrap();
    let ab = g.add_bias(mm, bias).unwrap();
    let act = g.add_activation(ab, ActivationKind::Tanh).unwrap();
    let q = g.add_quantize(act).unwrap();

    let plan = EGraphOptimizer::optimize(&g, q).unwrap();
    assert!(plan.is_fused(), "Tanh+Quant chain must fuse");

    let lhs = vec![
        0.1f32, -0.2, 0.3, 0.4, //
        -0.5, 0.6, -0.7, 0.8, //
        0.9, -1.0, 1.1, -1.2,
    ];
    // Reproduce the plan's synthesized weight/bias tensors for the unfused
    // reference so both paths operate on identical data.
    let rhs = synth(4, 5);
    let bias_data = synth(1, 5);

    let fused = plan.execute(&[&lhs]).unwrap();
    let unfused = execute_unfused(&g, q, &[&lhs, &rhs, &bias_data]).unwrap();

    assert_eq!(fused.rows, unfused.rows);
    assert_eq!(fused.cols, unfused.cols);
    for (x, y) in fused.f32_values.iter().zip(unfused.f32_values.iter()) {
        assert!((x - y).abs() < 1e-5, "f32 mismatch {x} vs {y}");
    }
    assert_eq!(
        fused.i8_values.as_ref().unwrap().0,
        unfused.i8_values.as_ref().unwrap().0,
        "i8 codes must match exactly"
    );

    // Chain 2: MatMul -> AddBias -> Relu (no quantize)
    let mut g2 = KernelGraph::new();
    let a2 = g2.add_input(2, 3);
    let b2 = g2.add_input(3, 4);
    let bias2 = g2.add_input(1, 4);
    let mm2 = g2.add_matmul(a2, b2).unwrap();
    let ab2 = g2.add_bias(mm2, bias2).unwrap();
    let act2 = g2.add_activation(ab2, ActivationKind::Relu).unwrap();

    let plan2 = EGraphOptimizer::optimize(&g2, act2).unwrap();
    assert!(plan2.is_fused(), "Relu chain must fuse");

    let lhs2 = vec![0.2f32, -0.4, 0.6, -0.8, 1.0, -1.2];
    let rhs2 = synth(3, 4);
    let bias2_data = synth(1, 4);

    let fused2 = plan2.execute(&[&lhs2]).unwrap();
    let unfused2 = execute_unfused(&g2, act2, &[&lhs2, &rhs2, &bias2_data]).unwrap();

    assert!(fused2.i8_values.is_none());
    for (x, y) in fused2.f32_values.iter().zip(unfused2.f32_values.iter()) {
        assert!((x - y).abs() < 1e-5, "relu f32 mismatch {x} vs {y}");
    }
}

#[test]
fn t12_4_fusion_bandwidth_reduction() {
    // Multi-stage linear + bias + activation + quantize.
    let mut g = KernelGraph::new();
    let a = g.add_input(64, 128);
    let b = g.add_input(128, 256);
    let bias = g.add_input(1, 256);
    let mm = g.add_matmul(a, b).unwrap();
    let ab = g.add_bias(mm, bias).unwrap();
    let act = g.add_activation(ab, ActivationKind::Relu).unwrap();
    let q = g.add_quantize(act).unwrap();

    let plan = EGraphOptimizer::optimize(&g, q).unwrap();
    assert!(plan.is_fused());

    let unfused = plan.unfused_intermediate_bytes();
    let fused = plan.fused_intermediate_bytes();

    assert!(
        fused * 2 <= unfused,
        "fused ({fused}) must be at least 2x smaller than unfused ({unfused})"
    );
}

// Mirror of the compiler crate's deterministic synth so the
// reference path receives identical weight/bias payloads.
fn synth(rows: usize, cols: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * cols);
    for i in 0..rows * cols {
        let v = ((i as u64).wrapping_mul(2654435761) % 1000) as f32 / 1000.0 - 0.5;
        out.push(v);
    }
    out
}
