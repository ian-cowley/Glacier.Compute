# Glacier.Compute Architecture

<p align="center">
  <img src="../assets/architecture.jpg" alt="Glacier.Compute Architecture" width="100%" />
</p>

## 1. Design Constraints

1. **Zero Package Dependencies:** `Glacier.Compute` targets `.NET 10` (`<IsAotCompatible>true</IsAotCompatible>`, `<TreatWarningsAsErrors>true</TreatWarningsAsErrors>`) with zero third-party runtime packages.
2. **Honest Backend Boundaries:** The compiler emits PTX 8.0 text, SPIR-V 1.6 binary modules, Metal 3.1 MSL source, and AMD HIP C++ source in memory without external tools. Direct IR-to-DXIL emission throws `NotSupportedException` because retail Direct3D 12 drivers enforce cryptographic `dxil.dll` signing.
3. **Host Metadata Only on External Arenas:** All four allocators store bitmasks, order lists, and ring cursors in host memory without dereferencing device addresses. Callers can therefore manage CUDA VRAM pointers, Vulkan device allocations, or unmanaged host heaps through the same API.

---

## 2. SSA IR & Optimizing Compiler (`Glacier.Compute.Ir` & `Glacier.Compute.Compiler`)

### 2.1 System Context & Compilation Flow

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {
  'background': '#0f1014',
  'primaryColor': '#181a20',
  'primaryTextColor': '#e5e7eb',
  'primaryBorderColor': '#06b6d4',
  'lineColor': '#8b93a3',
  'secondaryColor': '#131419',
  'tertiaryColor': '#1e2028',
  'fontFamily': 'Inter, Segoe UI, sans-serif'
}}}%%
flowchart TD
    Builder["IrGraphBuilder\n(Typed SSA Nodes & Shapes)"] --> Graph["IrGraph\n(Topological SSA DAG)"]
    Builder --> Autodiff["IrAutodiff\n(Reverse-Mode VJP Graph)"]
    Autodiff --> Graph

    Graph --> DCE1["DeadCodeEliminationPass"]
    DCE1 --> CF["ConstantFoldingPass"]
    CF --> Fusion["OperatorFusionPass\n(GEMM Epilogue / ResLN / ElemChain)"]
    Fusion --> DCE2["DeadCodeEliminationPass"]

    DCE2 --> Planner["StaticMemoryPlanner\n(256 B Non-Aliasing Arena)"]
    DCE2 --> Lower["IrBackendLowering"]

    Lower --> PTX["PtxEmitter\n(PTX 8.0)"]
    Lower --> SPIRV["SpirvBinaryEmitter\n(SPIR-V 1.6)"]
    Lower --> MSL["MslEmitter\n(Metal 3.1 simdgroup_matrix)"]
    Lower --> HIP["HipEmitter\n(AMD HIP Wave32 / Wave64)"]

    style Builder fill:#181a20,stroke:#06b6d4,stroke-width:2px,color:#e5e7eb
    style Autodiff fill:#181a20,stroke:#06b6d4,stroke-width:2px,color:#e5e7eb
    style Graph fill:#181a20,stroke:#06b6d4,stroke-width:2px,color:#e5e7eb
    style DCE1 fill:#181a20,stroke:#06b6d4,stroke-width:2px,color:#e5e7eb
    style CF fill:#181a20,stroke:#06b6d4,stroke-width:2px,color:#e5e7eb
    style Fusion fill:#181a20,stroke:#06b6d4,stroke-width:2px,color:#e5e7eb
    style DCE2 fill:#181a20,stroke:#06b6d4,stroke-width:2px,color:#e5e7eb
    style Planner fill:#131419,stroke:#0891b2,stroke-width:2px,color:#e5e7eb
    style Lower fill:#1e2028,stroke:#8b5cf6,stroke-width:2px,color:#e5e7eb
    style PTX fill:#1e2028,stroke:#8b5cf6,stroke-width:2px,color:#e5e7eb
    style SPIRV fill:#1e2028,stroke:#8b5cf6,stroke-width:2px,color:#e5e7eb
    style MSL fill:#1e2028,stroke:#8b5cf6,stroke-width:2px,color:#e5e7eb
    style HIP fill:#1e2028,stroke:#8b5cf6,stroke-width:2px,color:#e5e7eb
```

### 2.2 SSA Representation & Reverse-Mode Autodiff

- `IrValue` assigns every tensor a unique SSA integer ID, static `IrShape`, `IrDataType`, and defining `ProducerNodeId`.
- `IrGraph` enforces acyclic single-assignment dominance via Kahn topological sorting inside `Validate()`.
- `IrAutodiff.Differentiate` replays forward nodes into a new `IrGraphBuilder` and sweeps backwards in reverse topological order. It emits pure SSA IR gradients for `MatMul`, `LayerNorm`, `Softmax`, activations (`Relu`, `Gelu`, `Silu`, `Sigmoid`, `Tanh`), and broadcasted arithmetic.

### 2.3 Optimization Passes & Operator Fusion

`GraphCompiler.Compile` runs `DeadCodeEliminationPass`, `ConstantFoldingPass`, `OperatorFusionPass`, and a final `DeadCodeEliminationPass`:

1. **`ConstantFoldingPass`:** Evaluates subgraphs with constant inputs via `IrReferenceEvaluator` and removes algebraic identities (`x + 0`, `x - 0`, `x * 1`, `x * 0`, `x / 1`, `Neg(Neg(x))`).
2. **`OperatorFusionPass`:** Matches single-consumer patterns in two phases:
   - Fuses `MatMul + Bias + GELU/ReLU/SiLU` (and `MatMul + Bias` or `MatMul + Activation`) into `FusedGemmEpilogue`.
   - Fuses `LayerNorm + ResidualAdd` (both `PostNormAdd` and `PreNormAdd`) into `FusedResidualLayerNorm`.
   - Clusters maximal convex elementwise DAGs where all intermediate consumers stay inside the cluster into `FusedElementwiseChain`.

### 2.4 Static Arena Memory Planning (`StaticMemoryPlanner`)

`StaticMemoryPlanner` computes closed-inclusive liveness intervals `[FirstDefStep, LastUseStep]` over topological step indices. Graph outputs extend to `NodeCount` so no output aliases an intermediate buffer or another output.

The planner sorts intervals by byte footprint descending and packs each tensor into the lowest 256-byte aligned offset disjoint from all time-overlapping intervals. `StaticMemoryPlan.BindArena(DeviceMemoryPool)` allocates the peak arena once and returns sub-allocated `DevicePointer` handles through `ArenaLease`.

---

## 3. Shader Bytecode Emitters (`Glacier.Compute.Assembler`)

### 3.1 Low-Level Instruction Stream & Cache Lookup

`Instruction` packs `(Opcode, OperandA, OperandB, Destination)` into 16 bytes over 64 virtual `float` registers (`f0..f63`) and 64 virtual `uint` registers (`r0..r63`). `ShaderPipeline` hashes `(ShaderStage, flagsMask, instructions)` and looks up cached `ComputeKernel` entries through `GetAlternateLookup<KernelLookupKey>()`.

### 3.2 NVIDIA PTX 8.0 (`PtxEmitter`, `PtxKernelBuilder`, `CudaDriver`)

- `PtxEmitter.Emit` emits `.version 8.0` kernels targeting `sm_90` by default with four kernel parameters and 4 KB of `.shared` memory (`smem_workspace[4096]`). It uses `[SkipLocalsInit]` and a stack-allocated `SpanCharWriter` (`stackalloc char[4096]`, spilling to `ArrayPool<char>.Shared`).
- `CuDriver` loads `nvcuda.dll` or `libcuda.so.1` lazily via `NativeLibrary.TryLoad` and invokes `delegate* unmanaged` native function pointers with stack-allocated UTF-8 strings.

### 3.3 Khronos SPIR-V 1.6 (`SpirvBinaryEmitter`, `SpirvValidator`)

1. **Header:** Magic `0x07230203`, Version `0x00010600` (1.6), Generator `0x00130000`, `Bound`, Schema `0`.
2. **Capabilities & Extensions:** Declares `CapabilityShader`; adds `CapabilityGroupNonUniformShuffle` (`65`) for `ShflSyncBfly`, and `CapabilityAtomicFloat32AddEXT` (`6033`) plus `"SPV_EXT_shader_atomic_float_add"` for `AtomicAdd`.
3. **Math Intrinsics:** Imports `GLSL.std.450` for `Fma`, `FAbs`, `FMin`, `FMax`, `Sqrt`, `InverseSqrt`, `Exp`, `Log`, and `Tanh`.
4. **Descriptor Layout:** Binds `StorageBuffer` (`set = 0, binding = 0..2`) for `input_a`, `input_b`, and `output`, `PushConstant` for `param_n`, and `Workgroup` shared memory (`float[1024]`) on demand.
5. **Validation:** `SpirvValidator.Validate` verifies header words, `0 < id < bound` operand invariants, structured selection merges, and single `OpReturn` termination.

### 3.4 Apple Metal 3.1 MSL (`MslEmitter`)

> [!NOTE]
> `MslEmitter` output is structurally tested only in xUnit and has not yet been compiled by `xcrun metal` on Apple hardware.
> Local `ptxas` (`CUDA 13.3`) and `spirv-val` (`SPIRV-Tools v2026.1`) validated all lowered PTX 8.0 and SPIR-V 1.6 kernels with `exit=0`.

`MslEmitter` emits pure `-std=metal3.1` compute shaders in memory:

- **`MslEmitter.Emit`:** Translates low-level `Instruction` streams to `kernel void` shaders with bounds checks, `threadgroup` memory, `threadgroup_barrier`, `simd_shuffle_xor`, and `atomic_fetch_add_explicit`.
- **`MslEmitter.EmitFusedGemmEpilogue`:** Generates 32x32 tiled GEMM kernels over 4 simdgroups (128 threads) using `<metal_simdgroup_matrix>` (`simdgroup_matrix<float, 8, 8>`, `make_filled_simdgroup_matrix`, `simdgroup_load`, `simdgroup_multiply_accumulate`, `simdgroup_store`) with inline bias and `ReLU`/`GELU`/`SiLU` epilogues.
- **`MslEmitter.EmitFusedResidualLayerNorm`:** Generates row-parallel LayerNorm kernels using `<metal_simdgroup>` `simd_sum` reductions, cross-simdgroup `threadgroup` staging, and `rsqrt` normalization for both `PostNormAdd` and `PreNormAdd`.

### 3.5 Wave32/Wave64 AMD HIP C++ (`HipEmitter`)

`HipEmitter` emits portable AMD HIP C++ kernels with unmangled `extern "C" __global__` entry points:

- **Wavefront Parameterization:** The header resolves `GLACIER_HIP_WAVEFRONT_SIZE` via `__AMDGCN_WAVEFRONT_SIZE` and target ISA guards (`__GFX10__`, `__GFX11__`, `__GFX12__` vs `__GFX9__`), and uses runtime `warpSize` (`GLACIER_HIP_WARP_SIZE`) in `glacier_wave_reduce_sum` and `__shfl_xor`.
- **`HipEmitter.Emit`:** Translates low-level `Instruction` streams to HIP kernels with `__shared__` memory (`1024` floats), `__syncthreads()`, `warpSize`-parameterized `__shfl_xor`, and `atomicAdd`.
- **`HipEmitter.EmitFusedGemmEpilogue`:** Generates shared-memory `32x32` tiled GEMM kernels over `256` threads (`16x16`) with FP32 register accumulators, inline bias, `ReLU`/`GELU`/`SiLU` epilogues, and `float`/`__half`/`__hip_bfloat16` support.
- **`HipEmitter.EmitFusedResidualLayerNorm`:** Generates row-parallel normalization kernels using `glacier_wave_reduce_sum`, cross-wave `__shared__` staging (`GLACIER_HIP_MAX_WAVES_PER_BLOCK = 32`), and `rsqrtf` for `PostNormAdd` and `PreNormAdd`.

### 3.6 DXBC Packager (`DxbcContainerBuilder`, `DxbcContainerReader`)

`DxbcContainerBuilder.PackagePrecompiledShader` wraps precompiled DXC LLVM 3.7 bitcode (`0xDEC04342` / `0x0B17C0DE`) in `DXIL` and `PSV0` chunks inside a single `Span<byte>` with `MD5.HashData` integrity verification.

---

## 4. Multi-Tier Memory Architecture (`Glacier.Compute.Memory`)

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {
  'background': '#0f1014',
  'primaryColor': '#181a20',
  'primaryTextColor': '#e5e7eb',
  'primaryBorderColor': '#06b6d4',
  'lineColor': '#8b93a3',
  'secondaryColor': '#131419',
  'tertiaryColor': '#1e2028',
  'fontFamily': 'Inter, Segoe UI, sans-serif'
}}}%%
flowchart TD
    Pool["DeviceMemoryPool\n(External VRAM or Host Arena)"] --> Slab["SlabAllocator\n(256 B .. 64 KB, 9 Bins, Lock-Free CAS)"]
    Pool --> Buddy["BuddyAllocator\n(128 KB .. 32 MB, 9 Orders, XOR Coalescing)"]
    Pool --> Virtual["VirtualMemoryReservoir\n(VirtualAlloc / mmap Zero-RSS Reserve)"]
    Pool --> Ring["RingScratchWorkspace\n(64 B Aligned Circular Ring)"]

    style Pool fill:#131419,stroke:#0891b2,stroke-width:2px,color:#e5e7eb
    style Slab fill:#181a20,stroke:#06b6d4,stroke-width:2px,color:#e5e7eb
    style Buddy fill:#181a20,stroke:#06b6d4,stroke-width:2px,color:#e5e7eb
    style Virtual fill:#181a20,stroke:#06b6d4,stroke-width:2px,color:#e5e7eb
    style Ring fill:#181a20,stroke:#06b6d4,stroke-width:2px,color:#e5e7eb
```

When given an external arena `(baseAddress, byteLength, releaseAction)`, `DeviceMemoryPool` partitions the range into 64 KB-aligned disjoint sub-arenas (~12.5% `SlabTier`, ~12.5% `ScratchTier`, ~50% `BuddyTier`, ~25% `VirtualTier`). In standalone host mode:

- `SlabAllocator` selects bins in O(1) via `log2`, allocates bins lazily, and frees slots through wait-free `Interlocked.And`.
- `BuddyAllocator` manages leaf blocks with dense hierarchical bitsets up to 32 GB (`262,144` blocks) and `Lock`-guarded companion coalescing.
- `VirtualMemoryReservoir` reserves pages without RSS commit (`MEM_RESERVE` / `mmap(PROT_NONE)`) and commits or decommits on demand.
- `RingScratchWorkspace` tracks physical wrap intervals via a fast non-blocking path and O(1) FIFO tail lease release.

---

## 5. Distributed Ring AllReduce (`Glacier.Compute.Distrib`)

`DistributedContext` partitions an $M$-element `Memory<float>` buffer across $N$ ranks and runs $N - 1$ scatter-reduce steps followed by $N - 1$ all-gather steps. `SimdAccumulator` reduces slices with cascading `Vector512<float>`, `Vector256<float>`, and `Vector128<float>` intrinsics over `ArrayPool<float>.Shared`-backed `InMemoryRingTransport` channels or `RingSocketTransport` TCP frames.
