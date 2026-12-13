# Glacier.Compute Benchmarks

All measurements below were collected on physical hardware with zero simulated steps.

## Test Environment

- **CPU:** AMD Ryzen AI 9 HX 370 (12 cores / 24 threads, Zen 5, AVX-512)
- **RAM:** 31 GB
- **OS:** Windows 11 (`10.0.26300.10253`)
- **Runtime:** `.NET 10.0.16` (`.NET SDK 11.0.101`, X64 RyuJIT x86-64-v4)
- **ROCm / HIP Target:** Fedora 45 EVO-X1 (`hipcc` ROCm `7.2.53211` / `clang 22.0.0`, AMD Radeon 890M `gfx1150`, Wave32)

## Reproduce Locally

```bash
# Quick diagnostic suite
dotnet run --project benchmarks/Glacier.Compute.Benchmarks/Glacier.Compute.Benchmarks.csproj -c Release -- --quick

# BenchmarkDotNet short run for IR compiler, fusion, memory planner, MSL, and HIP
dotnet run --project benchmarks/Glacier.Compute.Benchmarks/Glacier.Compute.Benchmarks.csproj -c Release -- --job short --filter *CompilerAndIrBenchmarks* *AssemblerBenchmarks*

# Full BenchmarkDotNet suite
dotnet run --project benchmarks/Glacier.Compute.Benchmarks/Glacier.Compute.Benchmarks.csproj -c Release -- --full
```

---

## 1. BenchmarkDotNet Results: SSA IR Compiler, Fusion, Memory Planner & Multi-Backend Lowering (`--job short`)

Measured with `BenchmarkDotNet v0.15.8` (`IterationCount=3, WarmupCount=3, LaunchCount=1`, `[MemoryDiagnoser]`):

| Method | Mean | StdDev | Gen0 | Gen1 | Allocated |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `StaticMemoryPlanner_PlanFused` | **307.1 ns** | 4.57 ns | 0.2675 | 0.0010 | 2.19 KB |
| `MslEmitter_FusedGemmEpilogue` (`simdgroup_matrix`) | **601.9 ns** | 67.54 ns | 1.9283 | 0.0296 | 15.79 KB |
| `HipEmitter_FusedGemmEpilogue` (Wave32/64 GEMM) | **661.9 ns** | 26.60 ns | 1.8501 | 0.0286 | 15.13 KB |
| `HipEmitter_FusedResidualLayerNorm` (`warpSize`) | **692.9 ns** | 43.58 ns | 2.4204 | 0.1097 | 19.82 KB |
| `MslEmitter_FusedResidualLayerNorm` (`simd_sum`) | **1,096.8 ns** | 384.62 ns | 2.2774 | 0.1030 | 18.60 KB |
| `LowerFusedResLayerNorm_PtxSpirvMslHip` | **4,420.1 ns** | 137.64 ns | 6.4697 | 0.4578 | 52.88 KB |
| `LowerFusedGemm_PtxSpirvMslHip` | **4,770.6 ns** | 453.39 ns | 5.8212 | 0.3815 | 47.63 KB |
| `OperatorFusion_TransformerBlock` | **8,175.9 ns** | 320.69 ns | 5.3711 | 0.1373 | 43.88 KB |
| `GraphCompiler_FullEndToEnd_PtxSpirvMsl` (4 backends) | **47,930.9 ns** | 4,931.31 ns | 59.7534 | 16.2354 | 488.68 KB |

### BenchmarkDotNet Results: In-Memory Shader Bytecode Assemblers (`--job short`)

| Method | Mean | StdDev | Gen0 | Gen1 | Allocated |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `PipelineCachedCompile` | **53.68 ns** | 0.427 ns | — | — | 0 B |
| `PackageDxbcContainer` | **403.85 ns** | 15.814 ns | 0.0229 | — | 192 B |
| `EmitSpirv16_ZeroAllocSpan` | **589.66 ns** | 46.565 ns | — | — | 0 B |
| `EmitSpirv16` | **685.80 ns** | 15.288 ns | 0.4148 | 0.0048 | 3,472 B |
| `EmitPtx80` | **1,324.58 ns** | 143.114 ns | 0.7324 | — | 6,128 B |
| `EmitHipWavePortable` | **1,733.07 ns** | 293.403 ns | 1.7395 | 0.0534 | 14,584 B |

---

## 2. Quick Diagnostic Results (`--quick`, Release)

### In-Memory Shader Bytecode Assembler (`10,000` iterations, 32-instruction compute kernel)

| Benchmark | Measured Latency | Throughput |
| :--- | ---: | ---: |
| `PtxEmitter.Emit` (PTX 8.0 JIT text) | **4,047.29 ns / kernel** | `247.08K ops/sec` |
| `HipEmitter.Emit` (Wave32/64 HIP C++) | **7,344.65 ns / kernel** | `136.15K ops/sec` |
| `SpirvBinaryEmitter.EmitModule` (SPIR-V 1.6 words) | **1,643.30 ns / module** | `608.53K ops/sec` |
| `DxbcContainerBuilder.PackagePrecompiledShader` | **787.46 ns / container** | `1,269.91K ops/sec` |
| `ShaderPipeline.Compile` (cached lookup) | **332.37 ns / lookup** | `3,008.70K ops/sec` |

### Multi-Tier Arena Sub-Allocators

| Tier / Operation | Iterations | Measured Latency | Notes |
| :--- | :---: | ---: | :--- |
| `SlabAllocator` (1 KB alloc + free) | 50,000 | **44.24 ns / cycle** | 0 driver calls; O(1) log2 bin + wait-free `Interlocked.And` free |
| `BuddyAllocator` (256 KB alloc + free) | 50,000 | **174.88 ns / cycle** | Hierarchical bitset companion coalescing (`Lock`) |
| `VirtualMemoryReservoir` (1 MB commit + free) | 2,000 | **3.42 μs / cycle** | Zero-RSS reserve, OS page commit/decommit |
| `RingScratchWorkspace` (4 KB pointer bump) | 50,000 | **91.02 ns / bump** | Lock-protected wrap-safe ring with O(1) FIFO tail release |

### SIMD Vector Accumulation & Ring AllReduce

| Benchmark | Scope | Iterations | Measured Result |
| :--- | :--- | :---: | :--- |
| `SimdAccumulator.Accumulate` (`Sum`) | `65,536` floats (`256 KB`) | 10,000 | **3.56 μs** (**147.28 GB/s**) |
| `DistributedAllReduce.ExecuteClusterAsync` | 4-node in-memory ring, `256 KB` | 200 | **0.144 ms / step** |

---

## 3. Shader Toolchain Validation & Real GPU Parity Results

Validated all lowered fused kernels (`FusedGemmEpilogue` with GELU/ReLU/SiLU/None, `FusedResidualLayerNorm` PostNormAdd and PreNormAdd, `FusedElementwiseChain`, FP16/BF16 kernels, and low-level `Instruction` stream) from `GraphCompiler.Compile` and `HipEmitter`:

| Backend | Tool & Version | Command / Target | Result |
| :--- | :--- | :--- | :--- |
| **PTX 8.0** | `ptxas` (`CUDA 13.3 V13.3.33`) | `ptxas -arch=sm_90 <kernel>.ptx -o <kernel>.cubin` | **4 / 4 passed (`exit=0`)** |
| **SPIR-V 1.6** | `spirv-val` (`SPIRV-Tools v2026.1`) | `spirv-val --target-env spv1.6 <kernel>.spv` | **4 / 4 passed (`exit=0`)** |
| **SPIR-V (Vulkan 1.3)** | `spirv-val` (`SPIRV-Tools v2026.1`) | `spirv-val --target-env vulkan1.3 <kernel>.spv` | **4 / 4 passed (`exit=0`)** |
| **AMD HIP (Wave32)** | `/usr/bin/hipcc` (`ROCm 7.2.53211`) | `hipcc -Wall -Wextra -Werror --offload-arch=gfx1150,gfx1100,gfx1200 --genco` | **17 / 17 per arch passed (`exit=0`)** |
| **AMD HIP (Wave64)** | `/usr/bin/hipcc` (`ROCm 7.2.53211`) | `hipcc -Wall -Wextra -Werror --offload-arch=gfx90a,gfx942 --genco` | **17 / 17 per arch passed (`exit=0`)** |
| **AMD HIP (Code Object v5)** | `/usr/bin/hipcc` (`ROCm 7.2.53211`) | `hipcc -mcode-object-version=5 --offload-arch=gfx1150,gfx942 --genco` | **17 / 17 per arch passed (`exit=0`)** |
| **Metal 3.1 MSL** | Structurally tested only | `Glacier.Compute.Tests` (`MslAndMultiBackendLoweringTests`) | Not yet compiled by `xcrun metal` |

### Real Hardware Execution Parity (`AMD Radeon 890M`, `gfx1150`, `warpSize=32`)

Executed compiled `.hsaco` modules on physical EVO-X1 Radeon 890M hardware via `hipModuleLoad` and `hipModuleLaunchKernel`, comparing every step against `IrReferenceEvaluator`:

| Pipeline / Step | Tensor Elements | Max Abs Err | L2 Rel Err |
| :--- | ---: | ---: | ---: |
| `ffn_small` (`4x8 -> 8x16 -> 16x8`) Step 0 `FusedGemmEpilogue(Gelu)` | 64 | `2.384e-07` | `1.098e-07` |
| `ffn_small` Step 1 `FusedGemmEpilogue(None)` | 32 | `4.768e-07` | `1.313e-07` |
| `ffn_small` Step 2 `FusedResidualLayerNorm(PostNormAdd)` | 32 | `1.192e-07` | `8.028e-08` |
| `ffn_small` Step 3 `FusedElementwiseChain(Silu)` | 32 | `5.960e-08` | `9.084e-08` |
| `ffn_large` (`40x96 -> 96x160 -> 160x96`) Step 0 `FusedGemmEpilogue(Gelu)` | 6,400 | `2.861e-06` | `1.875e-07` |
| `ffn_large` Step 1 `FusedGemmEpilogue(None)` | 3,840 | `1.144e-05` | `2.962e-07` |
| `ffn_large` Step 2 `FusedResidualLayerNorm(PostNormAdd)` | 3,840 | `9.537e-07` | `2.004e-07` |
| `ffn_large` Step 3 `FusedElementwiseChain(Silu)` | 3,840 | `3.576e-07` | `2.048e-07` |
| `prenorm_relu_silu` (`17x64 -> 64x48 -> 48x64`) Step 0 `PreNormAdd` | 1,088 | `2.384e-07` | `5.290e-08` |
| `prenorm_relu_silu` Step 1 `FusedGemmEpilogue(Relu)` | 816 | `1.431e-06` | `1.428e-07` |
| `prenorm_relu_silu` Step 2 `FusedGemmEpilogue(Silu)` | 1,088 | `3.815e-06` | `1.886e-07` |
