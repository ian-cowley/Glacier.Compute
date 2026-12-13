# Getting Started with Glacier.Compute

This guide walks through installing `Glacier.Compute`, building a typed SSA compute graph, lowering it into PTX 8.0, SPIR-V 1.6, Metal 3.1 MSL, and AMD HIP C++ in memory, and binding the planned static arena into `DeviceMemoryPool`.

## Prerequisites

- [.NET 10 SDK](https://dotnet.microsoft.com/download/dotnet/10.0) or newer
- Windows, Linux, or macOS (graph compilation, IR autodiff, shader emission, and memory planners run without an installed GPU SDK)

## Step 1: Add the Package

```bash
dotnet new console -n ComputeQuickStart
cd ComputeQuickStart
dotnet add package Glacier.Compute
```

## Step 2: Build, Compile & Bind an SSA Compute Graph

Replace `Program.cs` with the following snippet:

```csharp
using Glacier.Compute.Compiler;
using Glacier.Compute.Ir;
using Glacier.Compute.Memory;

// 1. Define a Transformer MLP block in SSA IR
var builder = new IrGraphBuilder("transformer_mlp");
IrValue x = builder.Input("x", IrShape.Matrix(4, 8));
IrValue w = builder.Input("w", IrShape.Matrix(8, 8));
IrValue bias = builder.Input("bias", IrShape.Vector(8));

IrValue hidden = builder.Gelu(builder.Add(builder.MatMul(x, w), bias));
IrValue output = builder.Add(builder.LayerNorm(hidden), x);
IrGraph graph = builder.Build(output);

// 2. Fold constants, fuse operators, plan non-aliasing memory, and emit 4 GPU backends
CompiledGraphPlan plan = GraphCompiler.Compile(graph);
Console.WriteLine($"Steps: {plan.Steps.Count}, Arena bytes: {plan.MemoryPlan.TotalArenaBytes}");
Console.WriteLine($"HIP kernel chars: {plan.CombinedHipLibrary.Length}, MSL chars: {plan.CombinedMslLibrary.Length}");

// 3. Bind the planned arena into a multi-tier DeviceMemoryPool
using var pool = new DeviceMemoryPool(buddyArenaBytes: 16 * 1024 * 1024);
using ArenaLease arena = plan.MemoryPlan.BindArena(pool);
```

Run it with `dotnet run -c Release`.

## Step 3: Run the Test Suite

From a clone of `Glacier.Compute`, run the full compiler, assembler, allocator, and Ring AllReduce verification suite:

```bash
dotnet test Glacier.Compute.slnx -c Release
```

## Next Steps

- Read the [User Manual](../manual.md) for `IrAutodiff`, `OperatorFusionPass`, `PtxEmitter`, `SpirvBinaryEmitter`, `HipEmitter`, `MslEmitter`, and `DistributedAllReduce`.
- Explore [Architecture](../architecture.md) for SSA invariants, static liveness interval packing, and multi-tier allocator design.
- Check [Benchmarks](../benchmarks.md) for BenchmarkDotNet compiler, emitter, and allocator measurements.
