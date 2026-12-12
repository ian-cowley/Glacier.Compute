# Glacier.Compute Benchmarks

All measurements below were collected on physical hardware with zero simulated steps.

## Test Environment

- **CPU:** AMD Ryzen AI 9 HX 370 (12 cores / 24 threads, Zen 5, AVX-512)
- **RAM:** 31 GB
- **OS:** Windows 11 (`10.0.26300.9974`)
- **Runtime:** `.NET 10.0.15` (`.NET SDK 11.0.100`, X64 RyuJIT x86-64-v4)

## Reproduce Locally

```bash
# Quick diagnostic suite
dotnet run --project benchmarks/Glacier.Compute.Benchmarks/Glacier.Compute.Benchmarks.csproj -c Release -- --quick

# BenchmarkDotNet short run for IR compiler, fusion, memory planner, and MSL
dotnet run --project benchmarks/Glacier.Compute.Benchmarks/Glacier.Compute.Benchmarks.csproj -c Release -- --job short --filter *CompilerAndIrBenchmarks*

# Full BenchmarkDotNet suite
dotnet run --project benchmarks/Glacier.Compute.Benchmarks/Glacier.Compute.Benchmarks.csproj -c Release -- --full
```

---

## 1. BenchmarkDotNet Results: SSA IR Compiler, Fusion, Memory Planner & Multi-Backend Lowering (`--job short`)

Measured with `BenchmarkDotNet v0.15.8` (`IterationCount=3, WarmupCount=3, LaunchCount=1`, `[MemoryDiagnoser]`):

| Method | Mean | StdDev | Gen0 | Gen1 | Allocated |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `StaticMemoryPlanner_PlanFused` | **368.9 ns** | 15.91 ns | 0.2675 | 0.0010 | 2.19 KB |
| `MslEmitter_FusedGemmEpilogue` (`simdgroup_matrix`) | **1,256.8 ns** | 298.56 ns | 1.9283 | 0.0296 | 15.79 KB |
| `MslEmitter_FusedResidualLayerNorm` (`simd_sum`) | **1,642.8 ns** | 91.83 ns | 2.2774 | 0.1030 | 18.60 KB |
| `LowerFusedResLayerNorm_PtxSpirvMsl` | **4,381.0 ns** | 671.51 ns | 4.0359 | 0.2365 | 32.99 KB |
| `LowerFusedGemm_PtxSpirvMsl` | **6,942.7 ns** | 282.18 ns | 3.9673 | 0.2594 | 32.42 KB |
| `OperatorFusion_TransformerBlock` | **8,425.0 ns** | 60.40 ns | 5.3711 | 0.1373 | 43.88 KB |
| `GraphCompiler_FullEndToEnd_PtxSpirvMsl` | **45,104.9 ns** | 412.89 ns | 41.1987 | 6.8359 | 337.15 KB |

---

## 2. Quick Diagnostic Results (`--quick`, Release)

### In-Memory Shader Bytecode Assembler (`10,000` iterations, 32-instruction compute kernel)

| Benchmark | Measured Latency | Throughput |
| :--- | ---: | ---: |
| `PtxEmitter.Emit` (PTX 8.0 JIT text) | **2,812.24 ns / kernel** | `355.59K ops/sec` |
| `SpirvBinaryEmitter.EmitModule` (SPIR-V 1.6 words) | **1,619.56 ns / module** | `617.45K ops/sec` |
| `DxbcContainerBuilder.PackagePrecompiledShader` | **627.93 ns / container** | `1,592.53K ops/sec` |
| `ShaderPipeline.Compile` (cached lookup) | **306.70 ns / lookup** | `3,260.52K ops/sec` |

### Multi-Tier Arena Sub-Allocators

| Tier / Operation | Iterations | Measured Latency | Notes |
| :--- | :---: | ---: | :--- |
| `SlabAllocator` (1 KB alloc + free) | 50,000 | **42.84 ns / cycle** | 0 driver calls; O(1) log2 bin + wait-free `Interlocked.And` free |
| `BuddyAllocator` (256 KB alloc + free) | 50,000 | **158.19 ns / cycle** | Hierarchical bitset companion coalescing (`Lock`) |
| `VirtualMemoryReservoir` (1 MB commit + free) | 2,000 | **2.99–4.85 μs / cycle** | Zero-RSS reserve, OS page commit/decommit |
| `RingScratchWorkspace` (4 KB pointer bump) | 50,000 | **75.22 ns / bump** | Lock-protected wrap-safe ring with O(1) FIFO tail release |

### SIMD Vector Accumulation & Ring AllReduce

| Benchmark | Scope | Iterations | Measured Result |
| :--- | :--- | :---: | :--- |
| `SimdAccumulator.Accumulate` (`Sum`) | `65,536` floats (`256 KB`) | 10,000 | **3.24 μs** (**161.63 GB/s**) |
| `DistributedAllReduce.ExecuteClusterAsync` | 4-node in-memory ring, `256 KB` | 200 | **0.139 ms / step** |

---

## 3. Shader Toolchain Validation Results

Validated all 4 lowered fused kernels (`FusedGemmEpilogue` with GELU, `FusedGemmEpilogue` without bias activation, `FusedResidualLayerNorm`, and `FusedElementwiseChain`) from `GraphCompiler.Compile`:

| Backend | Tool & Version | Command / Target | Result |
| :--- | :--- | :--- | :--- |
| **PTX 8.0** | `ptxas` (`CUDA 13.3 V13.3.33`) | `ptxas -arch=sm_90 <kernel>.ptx -o <kernel>.cubin` | **4 / 4 passed (`exit=0`)** |
| **SPIR-V 1.6** | `spirv-val` (`SPIRV-Tools v2026.1`) | `spirv-val --target-env spv1.6 <kernel>.spv` | **4 / 4 passed (`exit=0`)** |
| **SPIR-V (Vulkan 1.3)** | `spirv-val` (`SPIRV-Tools v2026.1`) | `spirv-val --target-env vulkan1.3 <kernel>.spv` | **4 / 4 passed (`exit=0`)** |
| **Metal 3.1 MSL** | Structurally tested only | `Glacier.Compute.Tests` (`MslAndMultiBackendLoweringTests`) | Not yet compiled by `xcrun metal` |
