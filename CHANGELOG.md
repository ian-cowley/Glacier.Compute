# Changelog

## v1.3.0 (2026-12-13)

- **Wave32/Wave64-Aware AMD HIP C++ Backend (`Glacier.Compute.Assembler.Hip`):**
  - Added `HipEmitter` and `HipWavefrontWidth` (`Auto`, `Wave32`, `Wave64`) to emit portable AMD HIP C++ compute kernels from `Instruction` spans and fused SSA `IrNode` graphs (`FusedGemmEpilogue`, `FusedResidualLayerNorm`, `FusedElementwiseChain`, `MatMul`, `LayerNorm`).
  - Parameterized wavefront width via `__AMDGCN_WAVEFRONT_SIZE` (with `__GFX10__`/`__GFX11__`/`__GFX12__` vs `__GFX9__` ISA guards) and runtime `warpSize` in `glacier_wave_reduce_sum` and `__shfl_xor`, supporting both RDNA Wave32 (`gfx1150`, `gfx1100`, `gfx1200`) and CDNA Wave64 (`gfx90a`, `gfx942`).
  - Added `IrDataTypeExtensions.ToHipTypeName()` supporting `float`, `__half` (`<hip/hip_fp16.h>`), and `__hip_bfloat16` (`<hip/hip_bf16.h>`).
  - Extended `ComputeKernel` (`HipSource`), `ShaderBytecodeBuilder` (`BuildHip`), `IrBackendLowering.LowerKernel` (`includeHip`, `hipTargetArch`), `GraphCompileOptions` (`EmitHip`, `HipTargetArch`), and `CompiledGraphPlan` (`CombinedHipLibrary`) additively.
- **Hardware Compilation & Numerical Parity Verification:**
  - Compiled all 17 emitted HIP modules cleanly with `-Wall -Wextra -Werror` via ROCm `7.2.53211` `/usr/bin/hipcc` across `gfx1150`, `gfx1100`, `gfx1200`, `gfx90a`, and `gfx942` (including `-mcode-object-version=5`).
  - Executed lowered Transformer FFN pipelines (`4x8`, `40x96`, and `17x64` `PreNormAdd` + `ReLU` + `SiLU`) via `hipModuleLoad` / `hipModuleLaunchKernel` on an AMD Radeon 890M (`gfx1150`) and verified numerical parity against `IrReferenceEvaluator` (`L2 rel err <= 2.96e-7`, `max_abs <= 1.14e-5`).
- **Benchmarks & Tests:**
  - Expanded `Glacier.Compute.Tests` to `163` passing tests (`HipAndMultiBackendLoweringTests`) with zero warnings under `<IsAotCompatible>true</IsAotCompatible>` and `<TreatWarningsAsErrors>true</TreatWarningsAsErrors>`.
  - Added HIP benchmarks to `AssemblerBenchmarks` (`EmitHipWavePortable`) and `CompilerAndIrBenchmarks` (`HipEmitter_FusedGemmEpilogue`, `HipEmitter_FusedResidualLayerNorm`).

## v1.2.0 (2026-12-12)

- **SSA Graph IR & Reverse-Mode Autodiff (`Glacier.Compute.Ir`):**
  - Added immutable SSA graph types: `IrGraph`, `IrNode`, `IrValue`, `IrOpCode`, `IrDataType`, `IrShape`, and fluent `IrGraphBuilder` with static shape inference and NumPy broadcasting.
  - Added `IrAutodiff` to differentiate forward SSA graphs into backward SSA graphs (`MatMul`, activations, `Softmax`, `LayerNorm`, reductions).
  - Added `IrReferenceEvaluator` for deterministic CPU execution and numerical equivalence verification of unfused and fused graphs.
- **Optimizing Compiler Passes & Static Memory Planner (`Glacier.Compute.Compiler`):**
  - Added `ConstantFoldingPass`, `DeadCodeEliminationPass`, and `GraphPassPipeline`.
  - Added `OperatorFusionPass` to fuse `MatMul + Bias + GELU/ReLU/SiLU` into `FusedGemmEpilogue`, `LayerNorm + ResidualAdd` (both post-norm and pre-norm) into `FusedResidualLayerNorm`, and convex elementwise DAGs into `FusedElementwiseChain`.
  - Added `StaticMemoryPlanner` for closed-interval `[FirstDefStep, LastUseStep]` liveness analysis, 256-byte aligned non-aliasing arena packing, peak memory telemetry, and `DeviceMemoryPool` arena binding (`ArenaLease`).
  - Added `GraphCompiler`, `CompiledGraphPlan`, and `IrBackendLowering` to optimize, plan, and lower graphs across all three shader backends.
- **Apple Metal 3.1 MSL Emitter (`Glacier.Compute.Assembler.Metal`):**
  - Added `MslEmitter` generating Metal 3.1 (`-std=metal3.1`) compute kernels from `Instruction` spans and fused IR nodes, including `simdgroup_matrix<float, 8, 8>` tiled `FusedGemmEpilogue`, `simd_sum` `FusedResidualLayerNorm`, and register-fused elementwise chains.
  - Extended `ComputeKernel` (`MslSource`) and `ShaderBytecodeBuilder` (`BuildMsl`) additively while keeping all existing v1.1.x signatures unchanged.
- **Benchmarks & Tests:**
  - Added `CompilerAndIrBenchmarks` (`BenchmarkDotNet`) and expanded `Glacier.Compute.Tests` to `140` passing tests (`0` warnings, Native AOT + Trim analyzer clean).

## v1.1.2 (2026-11-30)

- **Zero-Allocation / Span Shader Emitters & Cache Lookup (`PtxEmitter`, `SpirvBinaryEmitter`, `DxbcContainerBuilder`, `DxilChunkEmitter`, `ShaderPipeline`):**
  - Switched `PtxEmitter.Emit` to `[SkipLocalsInit]` with a stack-allocated `SpanCharWriter` (`stackalloc char[4096]` spilling to `ArrayPool<char>.Shared`) and span register maps (`2.81 us` / `355.6K ops/s` for 32 instructions).
  - Updated `SpirvBinaryEmitter.EmitModule` to slice `_words.AsSpan(0, _wordCount)` directly (`1.62 us` / `617.5K ops/s`), `DxbcContainerBuilder.PackagePrecompiledShader` to write `DXIL` + `PSV0` chunks and `MD5.HashData` directly into a `Span<byte>` without intermediate streams (`627.9 ns`), and `ShaderPipeline` lookup to `306.7 ns`.
- **Faster Slab, Buddy & Ring Sub-Allocators (`SlabAllocator`, `BuddyAllocator`, `RingScratchWorkspace`):**
  - Optimized `SlabAllocator` with O(1) `log2` bin selection and wait-free `Interlocked.And` free (`68.85 -> 42.84 ns`).
  - Added dense hierarchical bitsets (`_freeBits`, `_firstHintWord`, `_nonEmptyOrdersMask`, `_blockOrders`) with `Lock`-guarded companion coalescing to `BuddyAllocator` for arenas up to `32 GB` (`262,144` leaf blocks), cutting 256 KB alloc+free latency from `521.48 -> 158.19 ns`.
  - Added a fast non-blocking allocation path and O(1) FIFO tail lease release (`_leases`) to `RingScratchWorkspace` (`139.58 -> 75.22 ns`).
- **Pooled Ring AllReduce & Cascading SIMD Accumulation (`InMemoryRingTransport`, `DistributedContext`, `SimdAccumulator`):**
  - Switched `InMemoryRingTransport` to `ArrayPool<float>.Shared`-backed `PooledSlice` channels (`0.243 -> 0.139 ms/step` on 4-node 256 KB ring AllReduce) with cascading `Vector512` -> `Vector256` -> `Vector128` reductions in `SimdAccumulator` (`3.24 us`, `161.63 GB/s`).
- **Benchmarks & CI:** Updated Release measurements in `README.md` and `docs/benchmarks.md`, and trimmed `.github/workflows/publish-nuget.yml`.

## v1.1.0

- **SPIR-V 1.6 Compute Module Emission & Validation:** Added `StorageBuffer` descriptor bindings (`set=0, binding=0..2`), `PushConstant` (`param_n`), `Workgroup` shared memory, `GLSL.std.450` math instructions (`Fma`, `FAbs`, `FMin`, `FMax`, `Sqrt`, `InverseSqrt`, `Exp`, `Log`, `Tanh`), `OpGroupNonUniformShuffleXor`, `OpAtomicFAddEXT`, compute-stage built-in guards, single-block CFG termination, and `SpirvValidator` bounds checks.
- **Pre-Compiled DXBC Packaging & DXIL Boundary:** Added `DxbcContainerBuilder.PackagePrecompiledShader` and `DxilChunkEmitter.CreateDxilChunkFromBitcode` for precompiled DXC LLVM 3.7 bitcode payloads; gated un-signed direct IR-to-DXIL synthesis behind `NotSupportedException` (`ShaderPipeline.Compile` defaults `includeDxil: false`).
- **External Device Arena Sub-Allocation:** Added `(IntPtr baseAddress, ulong byteLength, Action<IntPtr>? releaseAction)` constructors on `DeviceMemoryPool`, `SlabAllocator`, `BuddyAllocator`, `VirtualMemoryReservoir`, and `RingScratchWorkspace` so callers can sub-allocate CUDA, Direct3D 12, or Vulkan device arenas without CPU pointer dereferences.
- **Lock-Free CAS `RingScratchWorkspace`:** Switched wrap-padding coordination to an atomic `Interlocked.CompareExchange` loop to prevent concurrent slice overlap.
- **Zero-RSS Unix `mmap` Reservoir & Lazy Slabs:** Implemented `mmap(PROT_NONE)` + `mprotect` + `madvise(MADV_DONTNEED)` on Linux/macOS and lazy per-bin allocation in `SlabAllocator`.
- **Native AOT & Warning Hygiene:** Enabled `<IsAotCompatible>true</IsAotCompatible>` and `<TreatWarningsAsErrors>true</TreatWarningsAsErrors>`, moving `CuDriver` bindings to `delegate* unmanaged` function pointers and `[LibraryImport]` P/Invokes.
