# 06 — E-Graph Operator Fusion & Dynamic OpenCL/Vulkan GPU

Implemented across `vveslin-tensor`, `vveslin-compiler`, `vveslin-autograd`, and `vveslin-gpu`.

- **SIMD & Quantization (`vveslin-tensor`)**: AVX2/scalar runtime-dispatched `dot_f32` and `tiled_gemm_f32`, `QuantizedI8Matrix`, packed nibble `QuantizedI4Matrix` with `f32` accumulation, zero-copy `Arc<Vec<f32>>` strided `Tensor` views, and `SurpriseSplitWeights` keeping high-precision `f32` surprise gradients separate from quantized weights.
- **Wengert Tape (`vveslin-autograd`)**: Computes exact reverse-mode gradients and per-parameter surprise $S_t = \|\nabla_W \mathcal{L}\|_2$.
- **E-Graph Fusion (`vveslin-compiler`)**: `EGraphOptimizer::optimize` collapses `MatMul -> AddBias -> Activation -> [QuantizeI8]` into a single-pass `FusedLinearKernel`, matching `execute_unfused` while eliminating intermediate RAM traffic.
- **Dynamic GPU Probe (`vveslin-gpu`)**: `GpuComputeBackend::probe_and_init` uses `vveslin_os_sys::DynamicLibrary` (`OpenCL.dll`/`libOpenCL.so` or `vulkan-1.dll`/`libvulkan.so.1`), falls back to CPU SIMD in 1 tick when driverless or on `simulate_device_lost`, and supports `recover_device`.
