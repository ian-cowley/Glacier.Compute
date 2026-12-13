![Glacier.Compute Banner](assets/banner.jpg)

# Glacier.Compute

[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)
[![Glacier Ecosystem](https://img.shields.io/badge/Glacier-Ecosystem-06b6d4.svg)](https://github.com/ian-cowley/Glacier.Ecosystem)

`Glacier.Compute` is a pure C# SSA graph compiler, shader bytecode assembler, multi-tier arena sub-allocator, and Ring AllReduce library for `.NET 10+`.

With zero third-party dependencies, it differentiates and fuses SSA compute graphs (`IrGraphBuilder`, `IrAutodiff`, `OperatorFusionPass`), packs non-aliasing static arenas (`StaticMemoryPlanner`), emits PTX 8.0, SPIR-V 1.6, Metal 3.1 MSL, and Wave32/Wave64 AMD HIP C++ kernels in memory, and manages external VRAM or unmanaged host heaps through `DeviceMemoryPool`.

![Glacier.Compute Architecture](assets/architecture.jpg)

## Quick Start

```bash
dotnet add package Glacier.Compute
```

```csharp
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

// 2. Fold constants, fuse operators, plan static memory, and emit PTX + SPIR-V + MSL + HIP
CompiledGraphPlan plan = GraphCompiler.Compile(graph);
string hipLibrary = plan.CombinedHipLibrary;
ReadOnlyMemory<byte> spirvStep0 = plan.Steps[0].Kernel.SpirvBytecode!.Value;

// 3. Bind the planned arena into a multi-tier DeviceMemoryPool
using var pool = new DeviceMemoryPool(buddyArenaBytes: 16 * 1024 * 1024);
using ArenaLease arena = plan.MemoryPlan.BindArena(pool);
```

## Highlights

Measured with `BenchmarkDotNet v0.15.8` (`--job short` / `--quick`) on an AMD Ryzen AI 9 HX 370 (`.NET 10.0.16`, Windows 11):

| Subsystem / Benchmark | Validation / Scope | Measured Result | Key Types |
| :--- | :--- | ---: | :--- |
| **`GraphCompiler.Compile`** | End-to-end 4 backends (PTX, SPIR-V, MSL, HIP) | **47.93 us** (`488.68 KB`) | `GraphCompiler`, `OperatorFusionPass` |
| **`StaticMemoryPlanner.Plan`** | Closed-interval liveness + 256 B packing | **307.1 ns** (`2.19 KB`) | `StaticMemoryPlanner`, `ArenaLease` |
| **Backend Validation** | `ptxas` (`sm_90`), `spirv-val`, Radeon 890M `hipcc` (`<= 2.96e-7` L2 err); Metal tested structurally | **685.8 ns** SPIR-V / **661.9 ns** HIP FFN | `PtxEmitter`, `SpirvBinaryEmitter`, `HipEmitter`, `MslEmitter` |
| **`SlabAllocator` / `BuddyAllocator`** | Wait-free 1 KB / companion 256 KB alloc+free | **44.24 ns** / **174.88 ns** (`0 B` alloc) | `DeviceMemoryPool`, `VirtualMemoryReservoir` |
| **`SimdAccumulator.Accumulate`** | 64K floats (`Vector512` -> `Vector256` -> `Vector128`) | **3.56 us** (`0 B`, `147.28 GB/s`) | `DistributedAllReduce`, `RingSocketTransport` |

Note: `ShaderBytecodeBuilder.BuildDxil` throws `NotSupportedException` because retail Direct3D 12 drivers require external DXC cryptographic signing (`DxbcContainerBuilder` packages precompiled DXIL). See [docs/benchmarks.md](docs/benchmarks.md) for complete tables.

## Go Deeper

- [Getting Started Tutorial](docs/tutorials/01_getting_started.md) — SSA IR graph construction, compilation, and arena binding
- [User Manual](docs/manual.md) — autodiff, fusion passes, PTX/SPIR-V/MSL/HIP emission, allocators, and Ring AllReduce
- [Architecture](docs/architecture.md) — IR compiler pipeline, Mermaid flows, backend emitters, and allocator tiers
- [Benchmarks](docs/benchmarks.md) — BenchmarkDotNet tables and reproduction CLI commands
- [Changelog](CHANGELOG.md) — release history

## Part of the Glacier Ecosystem

`Glacier.Compute` powers kernel emission, arena allocation, and collective math across the [Glacier Ecosystem](https://github.com/ian-cowley/Glacier.Ecosystem):

| Repository | Integration |
| :--- | :--- |
| **[Glacier.Ecosystem](https://github.com/ian-cowley/Glacier.Ecosystem)** | Catalog, Rosetta Stone, architecture blueprint, and multi-package tutorials across all Glacier repos |
| **[Glacier.Gpu](https://github.com/ian-cowley/Glacier.Gpu)** | Executes emitted PTX, SPIR-V, and HIP kernels via `GlacierComputeBridge` |
| **[Glacier.Tensor](https://github.com/ian-cowley/Glacier.Tensor)** | Connects `GlacierDistributedTensorExtensions` to Ring AllReduce collectives |
| **[Glacier.Cluster](https://github.com/ian-cowley/Glacier.Cluster)** | Multi-node DAG scheduler and `RingAllReduceCoordinator` over TCP sockets |

## Credits & Support

Created by **Ian Cowley** — **[Glacier Software](https://glaciersoftware.dev/)** · MIT License ([LICENSE](LICENSE))

Developed by Ian Cowley, Antigravity (Google DeepMind), and Claude.

- **Website & Docs:** [glaciersoftware.dev](https://glaciersoftware.dev/)
- **All Repositories:** [github.com/ian-cowley](https://github.com/ian-cowley)
- **GitHub Sponsors:** [github.com/sponsors/ian-cowley](https://github.com/sponsors/ian-cowley)
- **Buy Me a Coffee:** [buymeacoffee.com/glaciersoftware](https://buymeacoffee.com/glaciersoftware)
