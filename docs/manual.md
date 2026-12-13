# Glacier.Compute User Manual

## Contents

1. [Installation & Requirements](#1-installation--requirements)
2. [SSA Graph IR & Autodiff (`Glacier.Compute.Ir`)](#2-ssa-graph-ir--autodiff-glaciercomputeir)
3. [Compiler Passes & Static Memory Planner (`Glacier.Compute.Compiler`)](#3-compiler-passes--static-memory-planner-glaciercomputecompiler)
4. [Shader Bytecode Assemblers (`Glacier.Compute.Assembler`)](#4-shader-bytecode-assemblers-glaciercomputeassembler)
5. [Shader Pipeline & Caching (`Glacier.Compute.Pipeline`)](#5-shader-pipeline--caching-glaciercomputepipeline)
6. [Multi-Tier Memory Sub-Allocators (`Glacier.Compute.Memory`)](#6-multi-tier-memory-sub-allocators-glaciercomputememory)
7. [Distributed Ring AllReduce (`Glacier.Compute.Distrib`)](#7-distributed-ring-allreduce-glaciercomputedistrib)
8. [Building & Testing](#8-building--testing)

---

## 1. Installation & Requirements

```bash
dotnet add package Glacier.Compute
```

- **Target framework:** `.NET 10` (`net10.0`) with `<IsAotCompatible>true</IsAotCompatible>`.
- **Dependencies:** Zero external NuGet packages. `CudaDriver` loads `nvcuda.dll` or `libcuda.so.1` dynamically when available.

---

## 2. SSA Graph IR & Autodiff (`Glacier.Compute.Ir`)

### Build an SSA Compute Graph (`IrGraphBuilder`)

1. Create an `IrGraphBuilder` with a descriptive graph name.
2. Declare external tensor inputs and constants.
3. Chain typed operations (`MatMul`, `Add`, `LayerNorm`, `Gelu`, `Silu`, `Softmax`, `Sum`, `Mean`).
4. Call `Build(outputValues)` to validate SSA invariants and topological order.

```csharp
using Glacier.Compute.Ir;

var builder = new IrGraphBuilder("mlp_forward");
IrValue x = builder.Input("x", IrShape.Matrix(2, 4));
IrValue w = builder.Input("w", IrShape.Matrix(4, 3));
IrValue bias = builder.Input("bias", IrShape.Vector(3));

IrValue logits = builder.Gelu(builder.Add(builder.MatMul(x, w), bias));
IrValue loss = builder.Sum(builder.Sum(builder.Mul(logits, logits), axis: 1), axis: 0);
IrGraph forwardGraph = builder.Build(loss);
```

### Differentiate Forward Graphs (`IrAutodiff`)

Use `IrAutodiff.Differentiate` to build a self-contained reverse-mode SSA graph. Execute either the forward or backward graph on CPU with `IrReferenceEvaluator`:

```csharp
using System.Collections.Generic;
using Glacier.Compute.Ir;

IrAutodiffResult autodiff = IrAutodiff.Differentiate(
    forwardGraph,
    targetOutput: loss,
    wrtInputs: new[] { x, w, bias });

var inputs = new Dictionary<string, float[]>
{
    ["x"] = new float[8],
    ["w"] = new float[12],
    ["bias"] = new float[3]
};

IrEvaluationResult grads = IrReferenceEvaluator.Evaluate(autodiff.BackwardGraph, inputs);
float[] gradW = grads.GetOutput("grad_w");
```

---

## 3. Compiler Passes & Static Memory Planner (`Glacier.Compute.Compiler`)

### Run Optimization Passes

Use `GraphCompiler.Compile` to run the full optimization pipeline, or invoke passes individually:

| Pass | Transformation | Output / Effect |
| :--- | :--- | :--- |
| `ConstantFoldingPass` | Evaluates constant subgraphs and removes identities (`x + 0`, `x * 1`, `Neg(Neg(x))`) | Replaces constant trees with `IrOpCode.Constant` |
| `DeadCodeEliminationPass` | Removes unreachable nodes from `graph.Outputs` | Shrinks node count before fusion and planning |
| `OperatorFusionPass` | Fuses `MatMul + Bias + Act`, `LayerNorm + ResidualAdd`, and elementwise DAGs | Emits `FusedGemmEpilogue`, `FusedResidualLayerNorm`, `FusedElementwiseChain` |
| `StaticMemoryPlanner` | Packs `[FirstDefStep, LastUseStep]` intervals into 256-byte aligned offsets | Zero aliasing across live tensors + peak memory savings |

```csharp
using System.Collections.Generic;
using Glacier.Compute.Compiler;
using Glacier.Compute.Memory;

CompiledGraphPlan plan = GraphCompiler.Compile(forwardGraph);

// Verify fused vs unfused numerical equivalence
bool ok = plan.VerifyEquivalence(inputs, tolerance: 1e-4f, out float maxError);

// Bind the static arena into a DeviceMemoryPool
using var pool = new DeviceMemoryPool(buddyArenaBytes: 8 * 1024 * 1024);
using ArenaLease arena = plan.MemoryPlan.BindArena(pool);
```

---

## 4. Shader Bytecode Assemblers (`Glacier.Compute.Assembler`)

### Low-Level `Instruction` Opcodes (`ComputeOpcode`)

Each `Instruction` packs `(Opcode, OperandA, OperandB, Destination)` over 64 `float` registers (`f0..f63`) and 64 `uint` index registers (`r0..r63`):

| Category | `ComputeOpcode` Members |
| :--- | :--- |
| **Control & Indexing** | `Nop`, `LocalId`, `GlobalId`, `BarrierSync`, `Return` |
| **Arithmetic** | `Add`, `Sub`, `Mul`, `Div`, `Fma`, `Neg`, `Abs`, `Min`, `Max` |
| **Transcendental** | `Sqrt`, `Rsqrt`, `Exp`, `Log`, `Tanh` |
| **Memory & Atomics** | `LoadGlobal`, `StoreGlobal`, `LoadShared`, `StoreShared`, `LoadConstant`, `AtomicAdd` |
| **Warp Collective** | `ShflSyncBfly` |

### Emitting NVIDIA PTX 8.0 (`PtxEmitter` & `PtxKernelBuilder`)

```csharp
using Glacier.Compute.Assembler.Ptx;

string ptx = PtxEmitter.Emit(instructions, kernelName: "vec_add", targetArch: "sm_90");

string customPtx = new PtxKernelBuilder("axpy_kernel")
    .SetTargetArch("sm_89")
    .AddParameter(".u64", "param_x")
    .AddParameter(".u64", "param_y")
    .SetRegisterCounts(b32: 16, b64: 8, f32: 16)
    .SetSharedMemoryBytes(4096)
    .EmitFma("%f2", "%f0", "%f1", "%f2")
    .EmitBarrier()
    .Build();
```

### Emitting & Validating SPIR-V 1.6 (`SpirvBinaryEmitter` & `SpirvValidator`)

```csharp
using Glacier.Compute;
using Glacier.Compute.Assembler.SpirV;

var emitter = new SpirvBinaryEmitter();
ReadOnlyMemory<byte> spirv = emitter.EmitModule(ShaderStage.Compute, instructions, localSizeX: 64);

if (!SpirvValidator.Validate(spirv.Span, out string? error))
{
    throw new InvalidOperationException($"Invalid SPIR-V module: {error}");
}
```

### Emitting Apple Metal 3.1 MSL (`MslEmitter`)

> [!NOTE]
> Metal 3.1 shader output is structurally tested only in `Glacier.Compute.Tests`.
> Run `xcrun -sdk macosx metal` on macOS to compile and verify generated `.metal` files on Apple Silicon hardware.

Use `MslEmitter` to generate Metal 3.1 compute shaders from instruction spans or fused IR operators:

```csharp
using Glacier.Compute.Assembler.Metal;
using Glacier.Compute.Ir;

string mslFromInsts = MslEmitter.Emit(instructions, kernelName: "vec_add");
string gemmMsl = MslEmitter.EmitFusedGemmEpilogue(
    kernelName: "mlp_gemm_gelu",
    epilogue: FusedEpilogueKind.Gelu,
    hasBias: true,
    dataType: IrDataType.Float32);

string normMsl = MslEmitter.EmitFusedResidualLayerNorm(
    kernelName: "post_norm_add",
    mode: ResidualLayerNormMode.PostNormAdd,
    epsilon: 1e-5f);
```

### Emitting Wave32/Wave64 AMD HIP C++ (`HipEmitter`)

Use `HipEmitter` to generate Wave32/Wave64-portable AMD HIP C++ kernels for RDNA (`gfx1150`, `gfx1100`, `gfx1200`) and CDNA (`gfx90a`, `gfx942`):

```csharp
using Glacier.Compute.Assembler.Hip;
using Glacier.Compute.Ir;

string hipFromInsts = HipEmitter.Emit(instructions, kernelName: "vec_add", targetArch: "gfx1150");
string gemmHip = HipEmitter.EmitFusedGemmEpilogue(
    kernelName: "mlp_gemm_gelu",
    epilogue: FusedEpilogueKind.Gelu,
    hasBias: true,
    dataType: IrDataType.Float32,
    targetArch: "gfx942");

string normHip = HipEmitter.EmitFusedResidualLayerNorm(
    kernelName: "post_norm_add",
    mode: ResidualLayerNormMode.PostNormAdd,
    epsilon: 1e-5f,
    targetArch: "gfx1150");
```

Compile generated `.hip.cpp` files into `.hsaco` device binaries with `hipcc --genco`:

```bash
hipcc --offload-arch=gfx1150 --genco kernel.hip.cpp -o kernel_wave32.hsaco
hipcc --offload-arch=gfx942 --genco kernel.hip.cpp -o kernel_wave64.hsaco
```

### Packaging Precompiled DXBC Containers (`DxbcContainerBuilder`)

Direct IR-to-DXIL emission throws `NotSupportedException` because retail D3D12 drivers require external DXC signing. Package precompiled LLVM 3.7 bitcode payloads with `PackagePrecompiledShader`:

```csharp
using Glacier.Compute;
using Glacier.Compute.Assembler.Dxbc;

ReadOnlyMemory<byte> dxbc = DxbcContainerBuilder.PackagePrecompiledShader(
    ShaderStage.Compute,
    precompiledBitcodeBytes,
    threadsX: 64,
    threadsY: 1,
    threadsZ: 1);
```

---

## 5. Shader Pipeline & Caching (`Glacier.Compute.Pipeline`)

`ShaderPipeline` compiles and caches `ComputeKernel` objects in a bounded LRU cache (`DefaultMaxCachedKernels = 1024`):

```csharp
using Glacier.Compute;
using Glacier.Compute.Pipeline;

var pipeline = new ShaderPipeline(builder: null, maxCachedKernels: 512);
ComputeKernel kernel = pipeline.Compile("vector_add", ShaderStage.Compute, instructions);
```

---

## 6. Multi-Tier Memory Sub-Allocators (`Glacier.Compute.Memory`)

Every allocator supports standalone host memory and external GPU VRAM arenas via `(IntPtr baseAddress, ulong byteLength, Action<IntPtr>? releaseAction)`:

```csharp
using Glacier.Compute;
using Glacier.Compute.Assembler.Ptx;
using Glacier.Compute.Memory;

if (CudaDriver.IsAvailable)
{
    CudaDriver.cuMemAlloc(out IntPtr vramPtr, 128UL * 1024 * 1024);
    using var gpuPool = new DeviceMemoryPool(vramPtr, 128UL * 1024 * 1024, p => CudaDriver.cuMemFree(p));

    DevicePointer small = gpuPool.Allocate(4096, MemoryCategory.SlabSmall);
    DevicePointer medium = gpuPool.Allocate(1024 * 1024, MemoryCategory.BuddyMedium);
    DevicePointer large = gpuPool.Allocate(16 * 1024 * 1024, MemoryCategory.LargeVirtual);

    using (ScratchWorkspace ws = gpuPool.RentScratchWorkspace(65536))
    {
        IntPtr tempDeviceAddr = ws.Pointer;
    }

    gpuPool.Free(large);
    gpuPool.Free(medium);
    gpuPool.Free(small);
}
```

| Allocator | Size Range & Behavior | Key Members |
| :--- | :--- | :--- |
| **`SlabAllocator`** | 9 bins (`256 B` to `64 KB`); O(1) `log2` bin lookup + wait-free free | `Allocate`, `Free`, `Contains`, `ActiveAllocatedBytes` |
| **`BuddyAllocator`** | `128 KB` to `32 MB` (`9` orders); hierarchical bitsets + `Lock` coalescing | `Allocate`, `Free`, `Contains`, `AllocatedBytes` |
| **`VirtualMemoryReservoir`** | Zero-RSS reserve (`VirtualAlloc` / `mmap`) with on-demand commit | `Allocate`, `Free`, `Contains`, `TotalCommittedBytes` |
| **`RingScratchWorkspace`** | Circular 64 B aligned scratch ring with O(1) FIFO tail release | `Allocate`, `TryAllocate`, `Free`, `CurrentOffset` |

---

## 7. Distributed Ring AllReduce (`Glacier.Compute.Distrib`)

```csharp
using Glacier.Compute;
using Glacier.Compute.Distrib;

IDistributedContext[] cluster = DistributedAllReduce.CreateLocalCluster(worldSize: 4);
try
{
    var buffers = new Memory<float>[4];
    for (int r = 0; r < 4; r++)
    {
        float[] data = new float[65536];
        Array.Fill(data, r + 1.0f);
        buffers[r] = data;
    }

    await DistributedAllReduce.ExecuteClusterAsync(cluster, buffers, ReductionOp.Sum);
}
finally
{
    foreach (var ctx in cluster) ctx.Dispose();
}
```

---

## 8. Building & Testing

```bash
dotnet build Glacier.Compute.slnx -c Release
dotnet test Glacier.Compute.slnx -c Release --no-build
```
