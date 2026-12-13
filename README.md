![Glacier.Compute Banner](assets/banner.jpg)

# Glacier.Compute

[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)

`Glacier.Compute` is a pure C# SSA graph compiler, shader bytecode assembler, arena sub-allocator, and ring AllReduce library for .NET 10+.

Use it to differentiate and fuse compute graphs, pack static arenas without aliasing, and emit PTX 8.0, SPIR-V 1.6, Metal 3.1, or AMD HIP C++ shaders in memory.

## Install

```bash
dotnet add package Glacier.Compute
```

## Quick Start

```csharp
using System.Collections.Generic;
using Glacier.Compute.Compiler;
using Glacier.Compute.Ir;
using Glacier.Compute.Memory;

// 1. Build an SSA compute graph
var builder = new IrGraphBuilder("transformer_mlp");
IrValue x = builder.Input("x", IrShape.Matrix(4, 8));
IrValue w = builder.Input("w", IrShape.Matrix(8, 8));
IrValue bias = builder.Input("bias", IrShape.Vector(8));

IrValue hidden = builder.Gelu(builder.Add(builder.MatMul(x, w), bias));
IrValue output = builder.Add(builder.LayerNorm(hidden), x);
IrGraph graph = builder.Build(output);

// 2. Fold constants, fuse operators, plan static memory, and lower to PTX + SPIR-V + MSL + HIP
CompiledGraphPlan plan = GraphCompiler.Compile(graph);
string metalLibrary = plan.CombinedMslLibrary;
string hipLibrary = plan.CombinedHipLibrary;
string ptxStep0 = plan.Steps[0].Kernel.PtxAssembly!;
ReadOnlyMemory<byte> spirvStep0 = plan.Steps[0].Kernel.SpirvBytecode!.Value;

// 3. Bind the planned arena into a multi-tier DeviceMemoryPool
using var pool = new DeviceMemoryPool(buddyArenaBytes: 16 * 1024 * 1024);
using ArenaLease arena = plan.MemoryPlan.BindArena(pool);
```

## What You Can Do

| Subsystem | Capabilities | Key Types |
| :--- | :--- | :--- |
| **SSA Graph IR & Autodiff** | Builds typed SSA graphs, runs reverse-mode differentiation, and evaluates reference outputs on CPU | `IrGraph`, `IrGraphBuilder`, `IrAutodiff`, `IrReferenceEvaluator` |
| **Optimizing Compiler** | Runs constant folding, dead code elimination, GEMM/LayerNorm/elementwise fusion, and static arena planning | `GraphCompiler`, `ConstantFoldingPass`, `DeadCodeEliminationPass`, `OperatorFusionPass`, `StaticMemoryPlanner` |
| **Multi-Backend Assembler** | Emits PTX 8.0, validated SPIR-V 1.6, Metal 3.1 MSL, Wave32/Wave64 AMD HIP C++, and DXBC containers | `PtxEmitter`, `SpirvBinaryEmitter`, `MslEmitter`, `HipEmitter`, `DxbcContainerBuilder`, `ShaderPipeline` |
| **Multi-Tier Arena Allocator** | Sub-allocates caller-owned VRAM or unmanaged host memory across slabs, buddy blocks, virtual pages, and rings | `DeviceMemoryPool`, `SlabAllocator`, `BuddyAllocator`, `VirtualMemoryReservoir`, `RingScratchWorkspace` |
| **Distributed Ring AllReduce** | Runs scatter-reduce and all-gather over in-memory channels or TCP sockets with SIMD accumulation | `DistributedAllReduce`, `DistributedContext`, `SimdAccumulator`, `InMemoryRingTransport`, `RingSocketTransport` |

## Architecture Overview

```mermaid
%%{init: {'theme': 'dark', 'themeVariables': { 'darkMode': true }}}%%
flowchart LR
    IR["SSA IrGraph\n(IrGraphBuilder / IrAutodiff)"] --> Passes["Compiler Passes\n(ConstantFold, DCE, Fusion)"]
    Passes --> Planner["StaticMemoryPlanner\n(Non-Aliasing Arena)"]
    Passes --> Lowering["IrBackendLowering\n(PTX 8.0 / SPIR-V 1.6 / MSL 3.1 / HIP)"]
    Planner --> Pool["DeviceMemoryPool\n(Slab / Buddy / Virtual / Ring)"]
    Lowering --> Targets["GPU Targets\n(CUDA / Vulkan / Metal 3.1 / ROCm HIP)"]

    style IR fill:#1f6feb,stroke:#58a6ff,stroke-width:2px,color:#ffffff
    style Passes fill:#1f6feb,stroke:#58a6ff,stroke-width:2px,color:#ffffff
    style Planner fill:#238636,stroke:#3fb950,stroke-width:2px,color:#ffffff
    style Pool fill:#238636,stroke:#3fb950,stroke-width:2px,color:#ffffff
    style Lowering fill:#8957e5,stroke:#bc8cff,stroke-width:2px,color:#ffffff
    style Targets fill:#8957e5,stroke:#bc8cff,stroke-width:2px,color:#ffffff
```

## Platform & Compatibility

- Targets `.NET 10` (`<IsAotCompatible>true</IsAotCompatible>`, `<TreatWarningsAsErrors>true</TreatWarningsAsErrors>`) with zero third-party runtime dependencies.
- `GraphCompiler`, `IrAutodiff`, `PtxEmitter`, `SpirvBinaryEmitter`, `MslEmitter`, `HipEmitter`, and `DeviceMemoryPool` run on Windows and Linux without an installed GPU SDK.
- `CudaDriver` dynamically loads `nvcuda.dll` or `libcuda.so.1` through `delegate* unmanaged` pointers.
- Direct IR-to-DXIL generation (`ShaderBytecodeBuilder.BuildDxil`) throws `NotSupportedException` because retail D3D12 drivers require external DXC signing.

## Backend Toolchain Validation

| Backend | Validation Status | Details |
| :--- | :--- | :--- |
| **NVIDIA PTX 8.0 (`PtxEmitter`)** | Verified locally (`ptxas` `exit=0`) | Assembled all 4 lowered Transformer FFN kernels via CUDA `13.3` `ptxas -arch=sm_90` |
| **Khronos SPIR-V 1.6 (`SpirvBinaryEmitter`)** | Verified locally (`spirv-val` `exit=0`) | Validated all 4 lowered kernels via `SPIRV-Tools v2026.1` (`spv1.6` and `vulkan1.3`) |
| **AMD HIP C++ (`HipEmitter`)** | Compiled & executed on hardware | Compiled 17 modules with `-Wall -Wextra -Werror` via ROCm `7.2` `hipcc` (`gfx1150`/`gfx1100`/`gfx1200` Wave32 and `gfx90a`/`gfx942` Wave64); executed lowered FFN pipelines on Radeon 890M (`gfx1150`) with `L2 rel err <= 2.96e-7` against `IrReferenceEvaluator` |
| **Apple Metal 3.1 MSL (`MslEmitter`)** | Structurally tested only | Verified via xUnit pattern checks; not yet compiled by `xcrun metal` on macOS |

## Benchmarks

Measured with `BenchmarkDotNet v0.15.8` (`--job short`) and `--quick` on an AMD Ryzen AI 9 HX 370 (`.NET 10.0.16`, `.NET SDK 11.0.101`, Windows 11):

| Operation | Measured Result | Allocated | Notes |
| :--- | ---: | ---: | :--- |
| `StaticMemoryPlanner.Plan` (fused block) | **307.1 ns** | 2.19 KB | Closed-interval liveness + 256 B arena packing |
| `MslEmitter.EmitFusedGemmEpilogue` | **601.9 ns** | 15.79 KB | Metal 3.1 `simdgroup_matrix<float, 8, 8>` shader |
| `HipEmitter.EmitFusedGemmEpilogue` | **661.9 ns** | 15.13 KB | Wave32/Wave64 shared-memory 32x32 tiled GEMM + epilogue |
| `HipEmitter.EmitFusedResidualLayerNorm` | **692.9 ns** | 19.82 KB | Wave32/Wave64 `warpSize` butterfly reduction + `rsqrtf` |
| `MslEmitter.EmitFusedResidualLayerNorm` | **1,096.8 ns** | 18.60 KB | Metal 3.1 `simd_sum` + `rsqrt` kernel |
| `OperatorFusionPass.Run` (Transformer block) | **8,175.9 ns** | 43.88 KB | Fuses GEMM+Bias+GELU, Residual+LayerNorm, and chains |
| `GraphCompiler.Compile` (end-to-end 4 backends) | **47,930.9 ns** | 488.68 KB | Optimization, planning, PTX 8.0, SPIR-V 1.6, MSL 3.1, and HIP |
| `HipEmitter.Emit` (32 instructions) | **1,733.07 ns** | 14.58 KB | Wave32/Wave64-portable HIP C++ (`--job short`) |
| `PtxEmitter.Emit` (32 instructions) | **1,324.58 ns** | 6.13 KB | Single-pass `SkipLocalsInit` PTX 8.0 (`--job short`) |
| `SpirvBinaryEmitter.EmitModule` (32 instructions) | **685.80 ns** | 3.47 KB | Pre-encoded SPIR-V 1.6 word stream (`--job short`) |
| `SlabAllocator` (1 KB alloc + free) | **44.24 ns** | 0 B | Wait-free `Interlocked.And` bitmask free (`--quick`) |
| `BuddyAllocator` (256 KB alloc + free) | **174.88 ns** | 0 B | Hierarchical bitset + companion coalescing (`--quick`) |
| `SimdAccumulator.Accumulate` (64K floats) | **3.56 μs** | 0 B | `Vector512` -> `Vector256` -> `Vector128` (`147.28 GB/s`) |

See [docs/benchmarks.md](docs/benchmarks.md) for full BenchmarkDotNet tables and reproduction commands.

## Documentation

- [User Manual](docs/manual.md) — SSA IR, autodiff, fusion passes, memory planning, Metal 3.1 MSL, AMD HIP C++, and ring AllReduce
- [Architecture](docs/architecture.md) — IR compiler pipeline, C4 diagrams, backend emitters, and memory layout
- [Benchmarks](docs/benchmarks.md) — hardware environment, BenchmarkDotNet results, and CLI recipes
- [Changelog](CHANGELOG.md) — release notes

## License & Credits

Licensed under the [MIT License](LICENSE). Copyright (c) 2026 Ian Cowley.

Developed by Ian Cowley, Antigravity (Google DeepMind) and Claude.
