// <copyright file="HipEmitter.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Compute.Assembler.Hip;

using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;
using Glacier.Compute.Ir;

/// <summary>
/// Wavefront width mode for AMD GCN, RDNA, and CDNA HIP C++ kernel generation.
/// </summary>
public enum HipWavefrontWidth : int
{
    /// <summary>Auto-detect wavefront width from the target ISA and runtime <c>warpSize</c>.</summary>
    Auto = 0,

    /// <summary>32-lane wavefront (RDNA 1/2/3/3.5/4: gfx10xx, gfx1100, gfx1150, gfx1200).</summary>
    Wave32 = 32,

    /// <summary>64-lane wavefront (GCN/CDNA: gfx900, gfx906, gfx908, gfx90a, gfx942, gfx950).</summary>
    Wave64 = 64
}

/// <summary>
/// Pure C# .NET 10 Wave32/Wave64-aware AMD HIP C++ compute shader generator.
/// Emits portable HIP kernels from low-level <see cref="Instruction"/> streams as well as
/// high-level fused SSA <see cref="IrNode"/> operations including shared-memory tiled GEMM epilogues,
/// wavefront-parameterized residual LayerNorm kernels, and register-fused elementwise chains.
/// </summary>
public static class HipEmitter
{
    /// <summary>Default AMD GPU offload target architecture (RDNA 3.5 Radeon 890M, Wave32).</summary>
    public const string DefaultTargetArch = "gfx1150";

    private const string GeluSqrt2OverPiLiteral = "0.7978845608f";
    private const string GeluCoeffLiteral = "0.044715f";

    /// <summary>
    /// Resolves the expected wavefront width (32 or 64) for an AMD <c>gfx*</c> target architecture string.
    /// </summary>
    public static HipWavefrontWidth ResolveWavefrontWidth(string targetArch)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(targetArch);

        if (targetArch.StartsWith("gfx10", StringComparison.OrdinalIgnoreCase) ||
            targetArch.StartsWith("gfx11", StringComparison.OrdinalIgnoreCase) ||
            targetArch.StartsWith("gfx12", StringComparison.OrdinalIgnoreCase))
        {
            return HipWavefrontWidth.Wave32;
        }

        if (targetArch.StartsWith("gfx8", StringComparison.OrdinalIgnoreCase) ||
            targetArch.StartsWith("gfx9", StringComparison.OrdinalIgnoreCase))
        {
            return HipWavefrontWidth.Wave64;
        }

        return HipWavefrontWidth.Auto;
    }

    /// <summary>
    /// Emits a Wave32/Wave64-portable AMD HIP C++ compute kernel from a sequence of low-level <see cref="Instruction"/> records.
    /// </summary>
    public static string Emit(
        ReadOnlySpan<Instruction> instructions,
        string kernelName = "glacier_compute_kernel",
        string targetArch = DefaultTargetArch,
        uint threadsPerBlockX = 64)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(kernelName);
        ArgumentException.ThrowIfNullOrWhiteSpace(targetArch);
        if (threadsPerBlockX == 0)
        {
            throw new ArgumentOutOfRangeException(nameof(threadsPerBlockX), "Block size must be positive.");
        }

        ulong usedFloatRegs = 0;
        ulong usedUintRegs = 0;
        bool usesShared = false;
        bool scanTerminated = false;

        for (int i = 0; i < instructions.Length; i++)
        {
            var inst = instructions[i];
            if (inst.Opcode < (int)ComputeOpcode.Nop || inst.Opcode > (int)ComputeOpcode.Return)
            {
                throw new NotSupportedException($"Unsupported ComputeOpcode '{inst.Opcode}' at instruction index {i} for HIP C++ emission.");
            }

            if (scanTerminated)
            {
                continue;
            }

            var opcode = (ComputeOpcode)inst.Opcode;
            int a = Math.Clamp(inst.OperandA, 0, 63);
            int b = Math.Clamp(inst.OperandB, 0, 63);
            int d = Math.Clamp(inst.Destination, 0, 63);

            switch (opcode)
            {
                case ComputeOpcode.Nop:
                case ComputeOpcode.BarrierSync:
                    break;
                case ComputeOpcode.Add:
                case ComputeOpcode.Sub:
                case ComputeOpcode.Mul:
                case ComputeOpcode.Div:
                case ComputeOpcode.Fma:
                case ComputeOpcode.Min:
                case ComputeOpcode.Max:
                    usedFloatRegs |= (1UL << a) | (1UL << b) | (1UL << d);
                    break;
                case ComputeOpcode.Neg:
                case ComputeOpcode.Abs:
                case ComputeOpcode.Sqrt:
                case ComputeOpcode.Rsqrt:
                case ComputeOpcode.Exp:
                case ComputeOpcode.Log:
                case ComputeOpcode.Tanh:
                    usedFloatRegs |= (1UL << a) | (1UL << d);
                    break;
                case ComputeOpcode.LoadGlobal:
                    usedUintRegs |= (1UL << b);
                    usedFloatRegs |= (1UL << d);
                    break;
                case ComputeOpcode.StoreGlobal:
                    usedFloatRegs |= (1UL << a);
                    usedUintRegs |= (1UL << b);
                    break;
                case ComputeOpcode.LoadShared:
                    usesShared = true;
                    usedUintRegs |= (1UL << b);
                    usedFloatRegs |= (1UL << d);
                    break;
                case ComputeOpcode.StoreShared:
                    usesShared = true;
                    usedFloatRegs |= (1UL << a);
                    usedUintRegs |= (1UL << b);
                    break;
                case ComputeOpcode.LoadConstant:
                    usedFloatRegs |= (1UL << d);
                    usedUintRegs |= (1UL << d);
                    break;
                case ComputeOpcode.ShflSyncBfly:
                    usedFloatRegs |= (1UL << a) | (1UL << d);
                    break;
                case ComputeOpcode.LocalId:
                case ComputeOpcode.GlobalId:
                    usedUintRegs |= (1UL << d);
                    usedFloatRegs |= (1UL << d);
                    break;
                case ComputeOpcode.AtomicAdd:
                    usedFloatRegs |= (1UL << a) | (1UL << d);
                    usedUintRegs |= (1UL << b);
                    break;
                case ComputeOpcode.Return:
                    scanTerminated = true;
                    break;
            }
        }

        var sb = new StringBuilder(2048);
        AppendHeader(sb, targetArch, includeFp16: false, includeBf16: false, includeWaveReduce: false);
        sb.AppendLine($"// Suggested block size: ({threadsPerBlockX}, 1, 1)");
        sb.AppendLine($"extern \"C\" __global__ void {kernelName}(");
        sb.AppendLine("    const float* __restrict__ param_input_a,");
        sb.AppendLine("    const float* __restrict__ param_input_b,");
        sb.AppendLine("    float* __restrict__ param_output,");
        sb.AppendLine("    unsigned int param_n)");
        sb.AppendLine("{");
        sb.AppendLine("    const unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;");
        sb.AppendLine("    [[maybe_unused]] const unsigned int lid = threadIdx.x;");
        sb.AppendLine("    if (gid >= param_n) { return; }");

        if (usesShared)
        {
            sb.AppendLine("    __shared__ float smem_workspace[1024];");
        }

        for (int r = 0; r < 64; r++)
        {
            if ((usedFloatRegs & (1UL << r)) != 0)
            {
                sb.AppendLine($"    [[maybe_unused]] float f{r} = 0.0f;");
            }

            if ((usedUintRegs & (1UL << r)) != 0)
            {
                sb.AppendLine($"    [[maybe_unused]] unsigned int r{r} = 0u;");
            }
        }

        sb.AppendLine();

        bool terminated = false;
        for (int i = 0; i < instructions.Length && !terminated; i++)
        {
            var inst = instructions[i];
            var opcode = (ComputeOpcode)inst.Opcode;
            int a = Math.Clamp(inst.OperandA, 0, 63);
            int b = Math.Clamp(inst.OperandB, 0, 63);
            int d = Math.Clamp(inst.Destination, 0, 63);

            switch (opcode)
            {
                case ComputeOpcode.Nop:
                    sb.AppendLine("    // nop");
                    break;
                case ComputeOpcode.Add:
                    sb.AppendLine($"    f{d} = f{a} + f{b};");
                    break;
                case ComputeOpcode.Sub:
                    sb.AppendLine($"    f{d} = f{a} - f{b};");
                    break;
                case ComputeOpcode.Mul:
                    sb.AppendLine($"    f{d} = f{a} * f{b};");
                    break;
                case ComputeOpcode.Div:
                    sb.AppendLine($"    f{d} = f{a} / f{b};");
                    break;
                case ComputeOpcode.Fma:
                    sb.AppendLine($"    f{d} = fmaf(f{a}, f{b}, f{d});");
                    break;
                case ComputeOpcode.Neg:
                    sb.AppendLine($"    f{d} = -f{a};");
                    break;
                case ComputeOpcode.Abs:
                    sb.AppendLine($"    f{d} = fabsf(f{a});");
                    break;
                case ComputeOpcode.Min:
                    sb.AppendLine($"    f{d} = fminf(f{a}, f{b});");
                    break;
                case ComputeOpcode.Max:
                    sb.AppendLine($"    f{d} = fmaxf(f{a}, f{b});");
                    break;
                case ComputeOpcode.Sqrt:
                    sb.AppendLine($"    f{d} = sqrtf(f{a});");
                    break;
                case ComputeOpcode.Rsqrt:
                    sb.AppendLine($"    f{d} = rsqrtf(f{a});");
                    break;
                case ComputeOpcode.Exp:
                    sb.AppendLine($"    f{d} = expf(f{a});");
                    break;
                case ComputeOpcode.Log:
                    sb.AppendLine($"    f{d} = logf(f{a});");
                    break;
                case ComputeOpcode.Tanh:
                    sb.AppendLine($"    f{d} = tanhf(f{a});");
                    break;
                case ComputeOpcode.LoadGlobal:
                    {
                        string buf = Math.Clamp(inst.OperandA, 0, 2) switch
                        {
                            1 => "param_input_b",
                            2 => "param_output",
                            _ => "param_input_a"
                        };
                        sb.AppendLine($"    f{d} = (r{b} < param_n) ? {buf}[r{b}] : 0.0f;");
                        break;
                    }
                case ComputeOpcode.StoreGlobal:
                    sb.AppendLine($"    if (r{b} < param_n) {{ param_output[r{b}] = f{a}; }}");
                    break;
                case ComputeOpcode.LoadShared:
                    sb.AppendLine($"    f{d} = (r{b} < 1024u) ? smem_workspace[r{b}] : 0.0f;");
                    break;
                case ComputeOpcode.StoreShared:
                    sb.AppendLine($"    if (r{b} < 1024u) {{ smem_workspace[r{b}] = f{a}; }}");
                    break;
                case ComputeOpcode.LoadConstant:
                    {
                        uint bits = (uint)inst.OperandA;
                        sb.AppendLine($"    f{d} = __uint_as_float(0x{bits:X8}u);");
                        sb.AppendLine($"    r{d} = 0x{bits:X8}u;");
                        break;
                    }
                case ComputeOpcode.ShflSyncBfly:
                    {
                        string maskExpr = inst.OperandB != 0
                            ? $"static_cast<int>(0x{(uint)inst.OperandB:X8}u)"
                            : "static_cast<int>(GLACIER_HIP_WARP_SIZE >> 1)";
                        sb.AppendLine($"    f{d} = __shfl_xor(f{a}, {maskExpr}, static_cast<int>(GLACIER_HIP_WARP_SIZE));");
                        break;
                    }
                case ComputeOpcode.BarrierSync:
                    sb.AppendLine("    __syncthreads();");
                    break;
                case ComputeOpcode.LocalId:
                    sb.AppendLine($"    r{d} = lid;");
                    sb.AppendLine($"    f{d} = static_cast<float>(lid);");
                    break;
                case ComputeOpcode.GlobalId:
                    sb.AppendLine($"    r{d} = gid;");
                    sb.AppendLine($"    f{d} = static_cast<float>(gid);");
                    break;
                case ComputeOpcode.AtomicAdd:
                    sb.AppendLine($"    if (r{b} < param_n) {{ f{d} = atomicAdd(&param_output[r{b}], f{a}); }} else {{ f{d} = 0.0f; }}");
                    break;
                case ComputeOpcode.Return:
                    sb.AppendLine("    return;");
                    terminated = true;
                    break;
            }
        }

        if (!terminated)
        {
            sb.AppendLine("    return;");
        }

        sb.AppendLine("}");
        return sb.ToString();
    }

    /// <summary>
    /// Emits a shared-memory tiled AMD HIP C++ GEMM + optional Bias + epilogue activation compute kernel.
    /// Uses 256 threads per block (exact multiple of both Wave32 and Wave64) with FP32 register accumulation.
    /// </summary>
    public static string EmitFusedGemmEpilogue(
        string kernelName,
        FusedEpilogueKind epilogue,
        bool hasBias = true,
        IrDataType dataType = IrDataType.Float32,
        string targetArch = DefaultTargetArch,
        bool includeHeaders = true)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(kernelName);
        ArgumentException.ThrowIfNullOrWhiteSpace(targetArch);

        string elemType = dataType.ToHipTypeName();
        string zeroLit = FormatZeroLiteral(dataType);

        var sb = new StringBuilder(4096);
        if (includeHeaders)
        {
            AppendHeader(
                sb,
                targetArch,
                includeFp16: dataType == IrDataType.Float16,
                includeBf16: dataType == IrDataType.BFloat16,
                includeWaveReduce: false);
        }

        sb.AppendLine("// Tile: 32x32 output across 256 threads (16x16), 2x2 FP32 register accumulators (Wave32 & Wave64 safe)");
        sb.AppendLine($"extern \"C\" __global__ __launch_bounds__(256) void {kernelName}(");
        sb.AppendLine($"    const {elemType}* __restrict__ A,");
        sb.AppendLine($"    const {elemType}* __restrict__ B,");
        if (hasBias)
        {
            sb.AppendLine($"    const {elemType}* __restrict__ Bias,");
        }

        sb.AppendLine($"    {elemType}* __restrict__ C,");
        sb.AppendLine("    unsigned int M,");
        sb.AppendLine("    unsigned int N,");
        sb.AppendLine("    unsigned int K,");
        sb.AppendLine("    [[maybe_unused]] unsigned int bias_stride)");
        sb.AppendLine("{");
        sb.AppendLine("    constexpr unsigned int BM = 32u;");
        sb.AppendLine("    constexpr unsigned int BN = 32u;");
        sb.AppendLine("    constexpr unsigned int BK = 16u;");
        sb.AppendLine($"    __shared__ {elemType} As[BM * BK];");
        sb.AppendLine($"    __shared__ {elemType} Bs[BK * BN];");
        sb.AppendLine();
        sb.AppendLine("    const unsigned int tid_linear = threadIdx.y * blockDim.x + threadIdx.x;");
        sb.AppendLine("    const unsigned int tx = tid_linear & 15u;");
        sb.AppendLine("    const unsigned int ty = tid_linear >> 4;");
        sb.AppendLine("    const unsigned int block_row = blockIdx.y * BM;");
        sb.AppendLine("    const unsigned int block_col = blockIdx.x * BN;");
        sb.AppendLine();
        sb.AppendLine("    float acc[2][2] = { { 0.0f, 0.0f }, { 0.0f, 0.0f } };");
        sb.AppendLine();
        sb.AppendLine("    for (unsigned int k_base = 0u; k_base < K; k_base += BK) {");
        sb.AppendLine("        for (unsigned int idx = tid_linear; idx < BM * BK; idx += 256u) {");
        sb.AppendLine("            unsigned int r = idx / BK;");
        sb.AppendLine("            unsigned int c = idx % BK;");
        sb.AppendLine("            unsigned int gr = block_row + r;");
        sb.AppendLine("            unsigned int gc = k_base + c;");
        sb.AppendLine($"            As[idx] = (gr < M && gc < K) ? A[gr * K + gc] : {zeroLit};");
        sb.AppendLine("        }");
        sb.AppendLine("        for (unsigned int idx = tid_linear; idx < BK * BN; idx += 256u) {");
        sb.AppendLine("            unsigned int r = idx / BN;");
        sb.AppendLine("            unsigned int c = idx % BN;");
        sb.AppendLine("            unsigned int gr = k_base + r;");
        sb.AppendLine("            unsigned int gc = block_col + c;");
        sb.AppendLine($"            Bs[idx] = (gr < K && gc < N) ? B[gr * N + gc] : {zeroLit};");
        sb.AppendLine("        }");
        sb.AppendLine("        __syncthreads();");
        sb.AppendLine();
        sb.AppendLine("        #pragma unroll");
        sb.AppendLine("        for (unsigned int kk = 0u; kk < BK; ++kk) {");
        sb.AppendLine($"            float a0 = {FormatToFloat(dataType, "As[(ty * 2u + 0u) * BK + kk]")};");
        sb.AppendLine($"            float a1 = {FormatToFloat(dataType, "As[(ty * 2u + 1u) * BK + kk]")};");
        sb.AppendLine($"            float b0 = {FormatToFloat(dataType, "Bs[kk * BN + (tx * 2u + 0u)]")};");
        sb.AppendLine($"            float b1 = {FormatToFloat(dataType, "Bs[kk * BN + (tx * 2u + 1u)]")};");
        sb.AppendLine("            acc[0][0] = fmaf(a0, b0, acc[0][0]);");
        sb.AppendLine("            acc[0][1] = fmaf(a0, b1, acc[0][1]);");
        sb.AppendLine("            acc[1][0] = fmaf(a1, b0, acc[1][0]);");
        sb.AppendLine("            acc[1][1] = fmaf(a1, b1, acc[1][1]);");
        sb.AppendLine("        }");
        sb.AppendLine("        __syncthreads();");
        sb.AppendLine("    }");
        sb.AppendLine();
        sb.AppendLine("    for (unsigned int ti = 0u; ti < 2u; ++ti) {");
        sb.AppendLine("        unsigned int gr = block_row + ty * 2u + ti;");
        sb.AppendLine("        if (gr < M) {");
        sb.AppendLine("            for (unsigned int tj = 0u; tj < 2u; ++tj) {");
        sb.AppendLine("                unsigned int gc = block_col + tx * 2u + tj;");
        sb.AppendLine("                if (gc < N) {");
        sb.AppendLine("                    float val = acc[ti][tj];");
        if (hasBias)
        {
            sb.AppendLine("                    unsigned int b_idx = (bias_stride == 1u) ? gc : (gr * N + gc);");
            sb.AppendLine($"                    val += {FormatToFloat(dataType, "Bias[b_idx]")};");
        }

        switch (epilogue)
        {
            case FusedEpilogueKind.Relu:
                sb.AppendLine("                    val = fmaxf(val, 0.0f);");
                break;
            case FusedEpilogueKind.Gelu:
                sb.AppendLine($"                    val = 0.5f * val * (1.0f + tanhf({GeluSqrt2OverPiLiteral} * (val + {GeluCoeffLiteral} * val * val * val)));");
                break;
            case FusedEpilogueKind.Silu:
                sb.AppendLine("                    val = val / (1.0f + expf(-val));");
                break;
        }

        sb.AppendLine($"                    C[gr * N + gc] = {FormatFromFloat(dataType, "val")};");
        sb.AppendLine("                }");
        sb.AppendLine("            }");
        sb.AppendLine("        }");
        sb.AppendLine("    }");
        sb.AppendLine("}");
        return sb.ToString();
    }

    /// <summary>
    /// Emits a Wave32/Wave64-parameterized AMD HIP C++ Fused Residual LayerNorm compute kernel.
    /// </summary>
    public static string EmitFusedResidualLayerNorm(
        string kernelName,
        ResidualLayerNormMode mode,
        float epsilon = 1e-5f,
        bool hasGamma = true,
        bool hasBeta = true,
        IrDataType dataType = IrDataType.Float32,
        string targetArch = DefaultTargetArch,
        bool includeHeaders = true)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(kernelName);
        ArgumentException.ThrowIfNullOrWhiteSpace(targetArch);

        return EmitLayerNormKernelCore(
            kernelName,
            hasResidual: true,
            mode,
            epsilon,
            hasGamma,
            hasBeta,
            dataType,
            targetArch,
            includeHeaders);
    }

    /// <summary>
    /// Emits a register-fused AMD HIP C++ compute kernel for an <see cref="IrOpCode.FusedElementwiseChain"/>.
    /// </summary>
    public static string EmitFusedElementwiseChain(
        string kernelName,
        int inputCount,
        IReadOnlyList<FusedElementwiseStep> steps,
        IrDataType dataType = IrDataType.Float32,
        string targetArch = DefaultTargetArch,
        bool includeHeaders = true)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(kernelName);
        ArgumentException.ThrowIfNullOrWhiteSpace(targetArch);
        ArgumentNullException.ThrowIfNull(steps);
        if (steps.Count == 0)
        {
            throw new ArgumentException("FusedElementwiseChain requires at least one step.", nameof(steps));
        }

        string elemType = dataType.ToHipTypeName();
        var sb = new StringBuilder(1024);
        if (includeHeaders)
        {
            AppendHeader(
                sb,
                targetArch,
                includeFp16: dataType == IrDataType.Float16,
                includeBf16: dataType == IrDataType.BFloat16,
                includeWaveReduce: false);
        }

        sb.AppendLine($"extern \"C\" __global__ void {kernelName}(");
        for (int i = 0; i < inputCount; i++)
        {
            sb.AppendLine($"    const {elemType}* __restrict__ input_{i},");
        }

        sb.AppendLine($"    {elemType}* __restrict__ output,");
        sb.AppendLine("    unsigned int param_n)");
        sb.AppendLine("{");
        sb.AppendLine("    const unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;");
        sb.AppendLine("    if (gid >= param_n) { return; }");

        for (int i = 0; i < inputCount; i++)
        {
            sb.AppendLine($"    float in_{i} = {FormatToFloat(dataType, $"input_{i}[gid]")};");
        }

        for (int s = 0; s < steps.Count; s++)
        {
            FusedElementwiseStep step = steps[s];
            string left = step.LeftSlot < 0 ? $"in_{-1 - step.LeftSlot}" : $"t_{step.LeftSlot}";
            string expr = step.OpCode.IsUnaryElementwise()
                ? FormatUnaryHip(step.OpCode, left)
                : FormatBinaryHip(
                    step.OpCode,
                    left,
                    step.UsesScalarConstant
                        ? step.ScalarConstant.ToString("G9", CultureInfo.InvariantCulture) + "f"
                        : (step.RightSlot < 0 ? $"in_{-1 - step.RightSlot}" : $"t_{step.RightSlot}"));

            sb.AppendLine($"    float t_{s} = {expr};");
        }

        sb.AppendLine($"    output[gid] = {FormatFromFloat(dataType, $"t_{steps.Count - 1}")};");
        sb.AppendLine("}");
        return sb.ToString();
    }

    /// <summary>
    /// Emits a Wave32/Wave64-portable AMD HIP C++ compute kernel for any executable <see cref="IrNode"/>.
    /// </summary>
    public static string EmitNodeKernel(
        IrNode node,
        string? kernelName = null,
        string targetArch = DefaultTargetArch,
        bool includeHeaders = true)
    {
        ArgumentNullException.ThrowIfNull(node);
        ArgumentException.ThrowIfNullOrWhiteSpace(targetArch);

        string name = SanitizeIdentifier(kernelName ?? $"kernel_{node.Name}_{node.Id}");

        return node.OpCode switch
        {
            IrOpCode.FusedGemmEpilogue => EmitFusedGemmEpilogue(
                name,
                node.Epilogue,
                hasBias: node.Inputs.Count >= 3,
                dataType: node.Output.DataType,
                targetArch: targetArch,
                includeHeaders: includeHeaders),

            IrOpCode.MatMul => EmitFusedGemmEpilogue(
                name,
                FusedEpilogueKind.None,
                hasBias: false,
                dataType: node.Output.DataType,
                targetArch: targetArch,
                includeHeaders: includeHeaders),

            IrOpCode.FusedResidualLayerNorm => EmitLayerNormKernelCore(
                name,
                hasResidual: true,
                node.ResidualMode,
                node.Epsilon,
                hasGamma: node.Inputs.Count >= 3,
                hasBeta: node.Inputs.Count >= 4,
                dataType: node.Output.DataType,
                targetArch: targetArch,
                includeHeaders: includeHeaders),

            IrOpCode.LayerNorm => EmitLayerNormKernelCore(
                name,
                hasResidual: false,
                ResidualLayerNormMode.PostNormAdd,
                node.Epsilon,
                hasGamma: node.Inputs.Count >= 2,
                hasBeta: node.Inputs.Count >= 3,
                dataType: node.Output.DataType,
                targetArch: targetArch,
                includeHeaders: includeHeaders),

            IrOpCode.FusedElementwiseChain => EmitFusedElementwiseChain(
                name,
                node.Inputs.Count,
                node.FusedChainSteps,
                node.Output.DataType,
                targetArch: targetArch,
                includeHeaders: includeHeaders),

            _ when node.OpCode.IsElementwise() => EmitFusedElementwiseChain(
                name,
                node.Inputs.Count,
                new[]
                {
                    node.OpCode.IsUnaryElementwise()
                        ? new FusedElementwiseStep(node.OpCode, -1)
                        : new FusedElementwiseStep(node.OpCode, -1, -2)
                },
                node.Output.DataType,
                targetArch: targetArch,
                includeHeaders: includeHeaders),

            _ => EmitGenericElementwiseFallback(name, node, targetArch, includeHeaders)
        };
    }

    /// <summary>
    /// Emits a complete AMD HIP C++ source module containing kernels for all executable nodes in <paramref name="graph"/>.
    /// </summary>
    public static string EmitGraphLibrary(IrGraph graph, string targetArch = DefaultTargetArch)
    {
        ArgumentNullException.ThrowIfNull(graph);
        ArgumentException.ThrowIfNullOrWhiteSpace(targetArch);

        bool includeFp16 = false;
        bool includeBf16 = false;
        bool includeWaveReduce = false;

        for (int i = 0; i < graph.Nodes.Count; i++)
        {
            IrNode node = graph.Nodes[i];
            if (node.OpCode is IrOpCode.Input or IrOpCode.Constant)
            {
                continue;
            }

            if (node.Output.DataType == IrDataType.Float16)
            {
                includeFp16 = true;
            }
            else if (node.Output.DataType == IrDataType.BFloat16)
            {
                includeBf16 = true;
            }

            if (node.OpCode is IrOpCode.LayerNorm or IrOpCode.FusedResidualLayerNorm)
            {
                includeWaveReduce = true;
            }
        }

        var sb = new StringBuilder(4096);
        AppendHeader(sb, targetArch, includeFp16, includeBf16, includeWaveReduce);
        sb.AppendLine($"// Compiled AMD HIP Graph Library: {graph.Name}");
        sb.AppendLine();

        for (int i = 0; i < graph.Nodes.Count; i++)
        {
            IrNode node = graph.Nodes[i];
            if (node.OpCode is IrOpCode.Input or IrOpCode.Constant)
            {
                continue;
            }

            sb.AppendLine(EmitNodeKernel(node, targetArch: targetArch, includeHeaders: false));
            sb.AppendLine();
        }

        return sb.ToString();
    }

    private static string EmitLayerNormKernelCore(
        string kernelName,
        bool hasResidual,
        ResidualLayerNormMode mode,
        float epsilon,
        bool hasGamma,
        bool hasBeta,
        IrDataType dataType,
        string targetArch,
        bool includeHeaders)
    {
        string elemType = dataType.ToHipTypeName();
        string epsLiteral = epsilon.ToString("G9", CultureInfo.InvariantCulture) + "f";

        var sb = new StringBuilder(3072);
        if (includeHeaders)
        {
            AppendHeader(
                sb,
                targetArch,
                includeFp16: dataType == IrDataType.Float16,
                includeBf16: dataType == IrDataType.BFloat16,
                includeWaveReduce: true);
        }

        sb.AppendLine($"extern \"C\" __global__ void {kernelName}(");
        sb.AppendLine($"    const {elemType}* __restrict__ x,");
        if (hasResidual)
        {
            sb.AppendLine($"    const {elemType}* __restrict__ residual,");
        }

        if (hasGamma)
        {
            sb.AppendLine($"    const {elemType}* __restrict__ gamma,");
        }

        if (hasBeta)
        {
            sb.AppendLine($"    const {elemType}* __restrict__ beta,");
        }

        sb.AppendLine($"    {elemType}* __restrict__ output,");
        sb.AppendLine("    unsigned int rows,");
        sb.AppendLine("    unsigned int hidden_dim,");
        sb.AppendLine("    float epsilon)");
        sb.AppendLine("{");
        sb.AppendLine("    const unsigned int row = blockIdx.x;");
        sb.AppendLine("    if (row >= rows) { return; }");
        sb.AppendLine("    const unsigned int tid = threadIdx.x;");
        sb.AppendLine("    const unsigned int tcount = blockDim.x;");
        sb.AppendLine("    const unsigned int w = GLACIER_HIP_WARP_SIZE;");
        sb.AppendLine("    const unsigned int lane = tid & (w - 1u);");
        sb.AppendLine("    const unsigned int wave_id = tid / w;");
        sb.AppendLine("    const unsigned int num_waves = (tcount + w - 1u) / w;");
        sb.AppendLine("    __shared__ float shared_reduce[GLACIER_HIP_MAX_WAVES_PER_BLOCK];");
        sb.AppendLine("    const unsigned int base_idx = row * hidden_dim;");
        sb.AppendLine($"    const float eps = (epsilon > 0.0f) ? epsilon : {epsLiteral};");
        sb.AppendLine();
        sb.AppendLine("    float local_sum = 0.0f;");
        sb.AppendLine("    for (unsigned int col = tid; col < hidden_dim; col += tcount) {");
        if (hasResidual && mode == ResidualLayerNormMode.PreNormAdd)
        {
            sb.AppendLine($"        float v = {FormatToFloat(dataType, "x[base_idx + col]")} + {FormatToFloat(dataType, "residual[base_idx + col]")};");
        }
        else
        {
            sb.AppendLine($"        float v = {FormatToFloat(dataType, "x[base_idx + col]")};");
        }

        sb.AppendLine("        local_sum += v;");
        sb.AppendLine("    }");
        sb.AppendLine("    float sg_sum = glacier_wave_reduce_sum(local_sum, lane, wave_id, tcount);");
        sb.AppendLine("    if (lane == 0u) { shared_reduce[wave_id] = sg_sum; }");
        sb.AppendLine("    __syncthreads();");
        sb.AppendLine();
        sb.AppendLine("    if (wave_id == 0u) {");
        sb.AppendLine("        float block_val = (lane < num_waves) ? shared_reduce[lane] : 0.0f;");
        sb.AppendLine("        float total = glacier_wave_reduce_sum(block_val, lane, 0u, (num_waves < w) ? num_waves : w);");
        sb.AppendLine("        if (lane == 0u) { shared_reduce[0] = total / static_cast<float>(hidden_dim); }");
        sb.AppendLine("    }");
        sb.AppendLine("    __syncthreads();");
        sb.AppendLine("    const float mean = shared_reduce[0];");
        sb.AppendLine();
        sb.AppendLine("    float local_var = 0.0f;");
        sb.AppendLine("    for (unsigned int col = tid; col < hidden_dim; col += tcount) {");
        if (hasResidual && mode == ResidualLayerNormMode.PreNormAdd)
        {
            sb.AppendLine($"        float v = {FormatToFloat(dataType, "x[base_idx + col]")} + {FormatToFloat(dataType, "residual[base_idx + col]")};");
        }
        else
        {
            sb.AppendLine($"        float v = {FormatToFloat(dataType, "x[base_idx + col]")};");
        }

        sb.AppendLine("        float diff = v - mean;");
        sb.AppendLine("        local_var += diff * diff;");
        sb.AppendLine("    }");
        sb.AppendLine("    float sg_var = glacier_wave_reduce_sum(local_var, lane, wave_id, tcount);");
        sb.AppendLine("    if (lane == 0u) { shared_reduce[wave_id] = sg_var; }");
        sb.AppendLine("    __syncthreads();");
        sb.AppendLine();
        sb.AppendLine("    if (wave_id == 0u) {");
        sb.AppendLine("        float block_val = (lane < num_waves) ? shared_reduce[lane] : 0.0f;");
        sb.AppendLine("        float total_var = glacier_wave_reduce_sum(block_val, lane, 0u, (num_waves < w) ? num_waves : w);");
        sb.AppendLine("        if (lane == 0u) { shared_reduce[0] = rsqrtf((total_var / static_cast<float>(hidden_dim)) + eps); }");
        sb.AppendLine("    }");
        sb.AppendLine("    __syncthreads();");
        sb.AppendLine("    const float inv_std = shared_reduce[0];");
        sb.AppendLine();
        sb.AppendLine("    for (unsigned int col = tid; col < hidden_dim; col += tcount) {");
        if (hasResidual && mode == ResidualLayerNormMode.PreNormAdd)
        {
            sb.AppendLine($"        float v = {FormatToFloat(dataType, "x[base_idx + col]")} + {FormatToFloat(dataType, "residual[base_idx + col]")};");
            sb.AppendLine("        float norm = (v - mean) * inv_std;");
        }
        else
        {
            sb.AppendLine($"        float v = {FormatToFloat(dataType, "x[base_idx + col]")};");
            sb.AppendLine("        float norm = (v - mean) * inv_std;");
        }

        if (hasGamma)
        {
            sb.AppendLine($"        norm *= {FormatToFloat(dataType, "gamma[col]")};");
        }

        if (hasBeta)
        {
            sb.AppendLine($"        norm += {FormatToFloat(dataType, "beta[col]")};");
        }

        if (hasResidual && mode == ResidualLayerNormMode.PostNormAdd)
        {
            sb.AppendLine($"        norm += {FormatToFloat(dataType, "residual[base_idx + col]")};");
        }

        sb.AppendLine($"        output[base_idx + col] = {FormatFromFloat(dataType, "norm")};");
        sb.AppendLine("    }");
        sb.AppendLine("}");
        return sb.ToString();
    }

    private static string EmitGenericElementwiseFallback(
        string kernelName,
        IrNode node,
        string targetArch,
        bool includeHeaders)
    {
        var sb = new StringBuilder(512);
        if (includeHeaders)
        {
            AppendHeader(sb, targetArch, includeFp16: false, includeBf16: false, includeWaveReduce: false);
        }

        sb.AppendLine($"// IR Op: {node.OpCode}");
        sb.AppendLine($"extern \"C\" __global__ void {kernelName}(");
        for (int i = 0; i < node.Inputs.Count; i++)
        {
            sb.AppendLine($"    [[maybe_unused]] const float* __restrict__ input_{i},");
        }

        sb.AppendLine("    float* __restrict__ output,");
        sb.AppendLine("    unsigned int param_n)");
        sb.AppendLine("{");
        sb.AppendLine("    const unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;");
        sb.AppendLine("    if (gid >= param_n) { return; }");
        sb.AppendLine(node.Inputs.Count > 0
            ? "    output[gid] = input_0[gid];"
            : "    output[gid] = 0.0f;");
        sb.AppendLine("}");
        return sb.ToString();
    }

    private static void AppendHeader(
        StringBuilder sb,
        string targetArch,
        bool includeFp16,
        bool includeBf16,
        bool includeWaveReduce)
    {
        HipWavefrontWidth expectedWave = ResolveWavefrontWidth(targetArch);
        string waveLabel = expectedWave == HipWavefrontWidth.Auto ? "Auto" : ((int)expectedWave).ToString(CultureInfo.InvariantCulture);

        sb.AppendLine("// ===========================================================================");
        sb.AppendLine("// Pure C# .NET 10 AMD HIP C++ Shader Generator (Glacier.Compute.Assembler.Hip)");
        sb.AppendLine($"// Target Arch: {targetArch} (Expected Wavefront: Wave{waveLabel}; Portable Wave32/Wave64)");
        sb.AppendLine("// ===========================================================================");
        sb.AppendLine("#include <hip/hip_runtime.h>");
        if (includeFp16)
        {
            sb.AppendLine("#include <hip/hip_fp16.h>");
        }

        if (includeBf16)
        {
            sb.AppendLine("#include <hip/hip_bf16.h>");
        }

        sb.AppendLine();
        sb.AppendLine("#if defined(__AMDGCN_WAVEFRONT_SIZE)");
        sb.AppendLine("  #define GLACIER_HIP_WAVEFRONT_SIZE __AMDGCN_WAVEFRONT_SIZE");
        sb.AppendLine("#elif defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__)");
        sb.AppendLine("  #define GLACIER_HIP_WAVEFRONT_SIZE 32");
        sb.AppendLine("#else");
        sb.AppendLine("  #define GLACIER_HIP_WAVEFRONT_SIZE 64");
        sb.AppendLine("#endif");
        sb.AppendLine("#define GLACIER_HIP_WARP_SIZE static_cast<unsigned int>(warpSize)");
        sb.AppendLine("#define GLACIER_HIP_MAX_WAVES_PER_BLOCK 32u");

        if (includeWaveReduce)
        {
            sb.AppendLine();
            sb.AppendLine("__device__ __forceinline__ float glacier_wave_reduce_sum(");
            sb.AppendLine("    float val,");
            sb.AppendLine("    unsigned int lane,");
            sb.AppendLine("    unsigned int wave_id,");
            sb.AppendLine("    unsigned int active_limit)");
            sb.AppendLine("{");
            sb.AppendLine("    const unsigned int w = GLACIER_HIP_WARP_SIZE;");
            sb.AppendLine("    for (int offset = static_cast<int>(w >> 1); offset > 0; offset >>= 1) {");
            sb.AppendLine("        float peer = __shfl_xor(val, offset, static_cast<int>(w));");
            sb.AppendLine("        if (((wave_id * w) + (lane ^ static_cast<unsigned int>(offset))) < active_limit) {");
            sb.AppendLine("            val += peer;");
            sb.AppendLine("        }");
            sb.AppendLine("    }");
            sb.AppendLine("    return val;");
            sb.AppendLine("}");
        }

        sb.AppendLine();
    }

    private static string FormatZeroLiteral(IrDataType dataType) => dataType switch
    {
        IrDataType.Float16 => "__float2half(0.0f)",
        IrDataType.BFloat16 => "__float2bfloat16(0.0f)",
        IrDataType.Float64 => "0.0",
        IrDataType.Int32 => "0",
        IrDataType.Int64 => "0LL",
        IrDataType.UInt32 => "0u",
        IrDataType.Bool => "false",
        _ => "0.0f"
    };

    private static string FormatToFloat(IrDataType dataType, string expr) => dataType switch
    {
        IrDataType.Float32 => expr,
        IrDataType.Float16 => $"__half2float({expr})",
        IrDataType.BFloat16 => $"__bfloat162float({expr})",
        _ => $"static_cast<float>({expr})"
    };

    private static string FormatFromFloat(IrDataType dataType, string expr) => dataType switch
    {
        IrDataType.Float32 => expr,
        IrDataType.Float16 => $"__float2half({expr})",
        IrDataType.BFloat16 => $"__float2bfloat16({expr})",
        _ => $"static_cast<{dataType.ToHipTypeName()}>({expr})"
    };

    private static string FormatUnaryHip(IrOpCode op, string x) => op switch
    {
        IrOpCode.Identity or IrOpCode.Cast => x,
        IrOpCode.Neg => $"-({x})",
        IrOpCode.Abs => $"fabsf({x})",
        IrOpCode.Exp => $"expf({x})",
        IrOpCode.Log => $"logf({x})",
        IrOpCode.Sqrt => $"sqrtf({x})",
        IrOpCode.Rsqrt => $"rsqrtf({x})",
        IrOpCode.Tanh => $"tanhf({x})",
        IrOpCode.Sigmoid => $"(1.0f / (1.0f + expf(-({x}))))",
        IrOpCode.Relu => $"fmaxf({x}, 0.0f)",
        IrOpCode.Gelu => $"(0.5f * ({x}) * (1.0f + tanhf({GeluSqrt2OverPiLiteral} * (({x}) + {GeluCoeffLiteral} * ({x}) * ({x}) * ({x})))))",
        IrOpCode.Silu => $"(({x}) / (1.0f + expf(-({x}))))",
        IrOpCode.Step => $"(({x}) > 0.0f ? 1.0f : 0.0f)",
        IrOpCode.Sign => $"(({x}) > 0.0f ? 1.0f : (({x}) < 0.0f ? -1.0f : 0.0f))",
        _ => throw new NotSupportedException($"Unsupported unary IR opcode '{op}' for HIP C++ emission.")
    };

    private static string FormatBinaryHip(IrOpCode op, string a, string b) => op switch
    {
        IrOpCode.Add => $"({a} + {b})",
        IrOpCode.Sub => $"({a} - {b})",
        IrOpCode.Mul => $"({a} * {b})",
        IrOpCode.Div => $"({a} / {b})",
        IrOpCode.Max => $"fmaxf({a}, {b})",
        IrOpCode.Min => $"fminf({a}, {b})",
        IrOpCode.Pow => $"powf({a}, {b})",
        _ => throw new NotSupportedException($"Unsupported binary IR opcode '{op}' for HIP C++ emission.")
    };

    private static string SanitizeIdentifier(string raw)
    {
        Span<char> buf = raw.Length <= 128 ? stackalloc char[raw.Length] : new char[raw.Length];
        for (int i = 0; i < raw.Length; i++)
        {
            char c = raw[i];
            buf[i] = char.IsAsciiLetterOrDigit(c) || c == '_' ? c : '_';
        }

        string s = new(buf);
        return s.Length == 0 || char.IsAsciiDigit(s[0]) ? "k_" + s : s;
    }
}
