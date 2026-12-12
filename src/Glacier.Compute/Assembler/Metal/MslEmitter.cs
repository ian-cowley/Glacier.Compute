// <copyright file="MslEmitter.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Compute.Assembler.Metal;

using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;
using Glacier.Compute.Ir;

/// <summary>
/// Pure C# .NET 10 Apple Metal Shading Language (MSL 3.1) compute shader generator.
/// Emits valid Metal 3.1 compute kernels from low-level <see cref="Instruction"/> streams as well as
/// high-level fused SSA <see cref="IrNode"/> operations including <c>simdgroup_matrix</c> GEMM epilogues,
/// <c>simd_sum</c> residual LayerNorm kernels, and register-fused elementwise chains.
/// </summary>
public static class MslEmitter
{
    private const string GeluSqrt2OverPiLiteral = "0.7978845608f";
    private const string GeluCoeffLiteral = "0.044715f";

    /// <summary>
    /// Emits a valid Metal 3.1 compute shader from a sequence of low-level <see cref="Instruction"/> records.
    /// </summary>
    public static string Emit(
        ReadOnlySpan<Instruction> instructions,
        string kernelName = "glacier_compute_kernel",
        uint threadsPerThreadgroupX = 64)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(kernelName);
        if (threadsPerThreadgroupX == 0)
        {
            throw new ArgumentOutOfRangeException(nameof(threadsPerThreadgroupX), "Threadgroup size must be positive.");
        }

        ulong usedFloatRegs = 0;
        ulong usedUintRegs = 0;
        bool usesShared = false;
        bool usesShuffle = false;
        bool usesAtomic = false;
        bool scanTerminated = false;

        for (int i = 0; i < instructions.Length; i++)
        {
            var inst = instructions[i];
            if (inst.Opcode < (int)ComputeOpcode.Nop || inst.Opcode > (int)ComputeOpcode.Return)
            {
                throw new NotSupportedException($"Unsupported ComputeOpcode '{inst.Opcode}' at instruction index {i} for Metal 3.1 emission.");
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
                    usesShuffle = true;
                    usedFloatRegs |= (1UL << a) | (1UL << d);
                    break;
                case ComputeOpcode.LocalId:
                case ComputeOpcode.GlobalId:
                    usedUintRegs |= (1UL << d);
                    usedFloatRegs |= (1UL << d);
                    break;
                case ComputeOpcode.AtomicAdd:
                    usesAtomic = true;
                    usedFloatRegs |= (1UL << a) | (1UL << d);
                    usedUintRegs |= (1UL << b);
                    break;
                case ComputeOpcode.Return:
                    scanTerminated = true;
                    break;
            }
        }

        var sb = new StringBuilder(2048);
        AppendHeader(sb, includeSimdgroup: usesShuffle, includeSimdgroupMatrix: false, includeAtomic: usesAtomic);
        sb.AppendLine($"// Suggested threadgroup size: ({threadsPerThreadgroupX}, 1, 1)");
        sb.AppendLine($"kernel void {kernelName}(");
        sb.AppendLine("    device const float* param_input_a [[buffer(0)]],");
        sb.AppendLine("    device const float* param_input_b [[buffer(1)]],");
        sb.AppendLine("    device float* param_output [[buffer(2)]],");
        sb.AppendLine("    constant uint& param_n [[buffer(3)]],");
        sb.AppendLine("    uint gid [[thread_position_in_grid]],");
        sb.AppendLine("    uint lid [[thread_position_in_threadgroup]])");
        sb.AppendLine("{");
        sb.AppendLine("    if (gid >= param_n) { return; }");

        if (usesShared)
        {
            sb.AppendLine("    threadgroup float smem_workspace[1024];");
        }

        for (int r = 0; r < 64; r++)
        {
            if ((usedFloatRegs & (1UL << r)) != 0)
            {
                sb.AppendLine($"    float f{r} = 0.0f;");
            }

            if ((usedUintRegs & (1UL << r)) != 0)
            {
                sb.AppendLine($"    uint r{r} = 0u;");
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
                    sb.AppendLine($"    f{d} = fma(f{a}, f{b}, f{d});");
                    break;
                case ComputeOpcode.Neg:
                    sb.AppendLine($"    f{d} = -f{a};");
                    break;
                case ComputeOpcode.Abs:
                    sb.AppendLine($"    f{d} = fabs(f{a});");
                    break;
                case ComputeOpcode.Min:
                    sb.AppendLine($"    f{d} = fmin(f{a}, f{b});");
                    break;
                case ComputeOpcode.Max:
                    sb.AppendLine($"    f{d} = fmax(f{a}, f{b});");
                    break;
                case ComputeOpcode.Sqrt:
                    sb.AppendLine($"    f{d} = sqrt(f{a});");
                    break;
                case ComputeOpcode.Rsqrt:
                    sb.AppendLine($"    f{d} = rsqrt(f{a});");
                    break;
                case ComputeOpcode.Exp:
                    sb.AppendLine($"    f{d} = exp(f{a});");
                    break;
                case ComputeOpcode.Log:
                    sb.AppendLine($"    f{d} = log(f{a});");
                    break;
                case ComputeOpcode.Tanh:
                    sb.AppendLine($"    f{d} = tanh(f{a});");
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
                        sb.AppendLine($"    f{d} = as_type<float>(0x{bits:X8}u);");
                        sb.AppendLine($"    r{d} = 0x{bits:X8}u;");
                        break;
                    }
                case ComputeOpcode.ShflSyncBfly:
                    {
                        uint mask = inst.OperandB != 0 ? (uint)inst.OperandB : 16u;
                        sb.AppendLine($"    f{d} = simd_shuffle_xor(f{a}, {mask}u);");
                        break;
                    }
                case ComputeOpcode.BarrierSync:
                    sb.AppendLine("    threadgroup_barrier(mem_flags::mem_threadgroup);");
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
                    sb.AppendLine($"    if (r{b} < param_n) {{ f{d} = atomic_fetch_add_explicit((device atomic_float*)&param_output[r{b}], f{a}, memory_order_relaxed); }} else {{ f{d} = 0.0f; }}");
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
    /// Emits a Metal 3.1 <c>simdgroup_matrix</c> tiled GEMM + optional Bias + epilogue activation compute kernel.
    /// </summary>
    public static string EmitFusedGemmEpilogue(
        string kernelName,
        FusedEpilogueKind epilogue,
        bool hasBias = true,
        IrDataType dataType = IrDataType.Float32,
        bool includeHeaders = true)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(kernelName);

        string elemType = dataType == IrDataType.Float16 ? "half" : "float";
        string zeroLit = dataType == IrDataType.Float16 ? "0.0h" : "0.0f";

        var sb = new StringBuilder(4096);
        if (includeHeaders)
        {
            AppendHeader(sb, includeSimdgroup: true, includeSimdgroupMatrix: true, includeAtomic: false);
        }

        sb.AppendLine($"struct {kernelName}_Params {{");
        sb.AppendLine("    uint M;");
        sb.AppendLine("    uint N;");
        sb.AppendLine("    uint K;");
        sb.AppendLine("    uint bias_stride;");
        sb.AppendLine("};");
        sb.AppendLine();
        sb.AppendLine("// Tile: 32x32 output across 4 simdgroups (128 threads), 8x8 simdgroup_matrix accumulators");
        sb.AppendLine($"kernel void {kernelName}(");
        sb.AppendLine($"    device const {elemType}* A [[buffer(0)]],");
        sb.AppendLine($"    device const {elemType}* B [[buffer(1)]],");
        if (hasBias)
        {
            sb.AppendLine($"    device const {elemType}* Bias [[buffer(2)]],");
            sb.AppendLine($"    device {elemType}* C [[buffer(3)]],");
            sb.AppendLine($"    constant {kernelName}_Params& params [[buffer(4)]],");
        }
        else
        {
            sb.AppendLine($"    device {elemType}* C [[buffer(2)]],");
            sb.AppendLine($"    constant {kernelName}_Params& params [[buffer(3)]],");
        }
        sb.AppendLine("    uint2 tgid [[threadgroup_position_in_grid]],");
        sb.AppendLine("    uint tid_linear [[thread_index_in_threadgroup]],");
        sb.AppendLine("    uint simd_group_id [[simdgroup_index_in_threadgroup]])");
        sb.AppendLine("{");
        sb.AppendLine("    constexpr uint BM = 32;");
        sb.AppendLine("    constexpr uint BN = 32;");
        sb.AppendLine("    constexpr uint BK = 16;");
        sb.AppendLine($"    threadgroup {elemType} As[BM * BK];");
        sb.AppendLine($"    threadgroup {elemType} Bs[BK * BN];");
        sb.AppendLine($"    threadgroup {elemType} Cs[BM * BN];");
        sb.AppendLine();
        sb.AppendLine($"    simdgroup_matrix<{elemType}, 8, 8> acc[2][2];");
        sb.AppendLine("    for (uint ti = 0; ti < 2; ++ti) {");
        sb.AppendLine("        for (uint tj = 0; tj < 2; ++tj) {");
        sb.AppendLine($"            acc[ti][tj] = make_filled_simdgroup_matrix<{elemType}, 8, 8>({zeroLit});");
        sb.AppendLine("        }");
        sb.AppendLine("    }");
        sb.AppendLine();
        sb.AppendLine("    const uint block_row = tgid.y * BM;");
        sb.AppendLine("    const uint block_col = tgid.x * BN;");
        sb.AppendLine("    const uint sg_row = (simd_group_id >> 1) * 16u;");
        sb.AppendLine("    const uint sg_col = (simd_group_id & 1u) * 16u;");
        sb.AppendLine();
        sb.AppendLine("    for (uint k_base = 0; k_base < params.K; k_base += BK) {");
        sb.AppendLine("        for (uint idx = tid_linear; idx < BM * BK; idx += 128u) {");
        sb.AppendLine("            uint r = idx / BK;");
        sb.AppendLine("            uint c = idx % BK;");
        sb.AppendLine("            uint gr = block_row + r;");
        sb.AppendLine("            uint gc = k_base + c;");
        sb.AppendLine($"            As[idx] = (gr < params.M && gc < params.K) ? A[gr * params.K + gc] : {zeroLit};");
        sb.AppendLine("        }");
        sb.AppendLine("        for (uint idx = tid_linear; idx < BK * BN; idx += 128u) {");
        sb.AppendLine("            uint r = idx / BN;");
        sb.AppendLine("            uint c = idx % BN;");
        sb.AppendLine("            uint gr = k_base + r;");
        sb.AppendLine("            uint gc = block_col + c;");
        sb.AppendLine($"            Bs[idx] = (gr < params.K && gc < params.N) ? B[gr * params.N + gc] : {zeroLit};");
        sb.AppendLine("        }");
        sb.AppendLine("        threadgroup_barrier(mem_flags::mem_threadgroup);");
        sb.AppendLine();
        sb.AppendLine("        for (uint kk = 0; kk < BK; kk += 8u) {");
        sb.AppendLine($"            simdgroup_matrix<{elemType}, 8, 8> fragA[2];");
        sb.AppendLine($"            simdgroup_matrix<{elemType}, 8, 8> fragB[2];");
        sb.AppendLine("            for (uint ti = 0; ti < 2; ++ti) {");
        sb.AppendLine("                simdgroup_load(fragA[ti], &As[(sg_row + ti * 8u) * BK + kk], BK);");
        sb.AppendLine("            }");
        sb.AppendLine("            for (uint tj = 0; tj < 2; ++tj) {");
        sb.AppendLine("                simdgroup_load(fragB[tj], &Bs[kk * BN + sg_col + tj * 8u], BN);");
        sb.AppendLine("            }");
        sb.AppendLine("            for (uint ti = 0; ti < 2; ++ti) {");
        sb.AppendLine("                for (uint tj = 0; tj < 2; ++tj) {");
        sb.AppendLine("                    simdgroup_multiply_accumulate(acc[ti][tj], fragA[ti], fragB[tj], acc[ti][tj]);");
        sb.AppendLine("                }");
        sb.AppendLine("            }");
        sb.AppendLine("        }");
        sb.AppendLine("        threadgroup_barrier(mem_flags::mem_threadgroup);");
        sb.AppendLine("    }");
        sb.AppendLine();
        sb.AppendLine("    for (uint ti = 0; ti < 2; ++ti) {");
        sb.AppendLine("        for (uint tj = 0; tj < 2; ++tj) {");
        sb.AppendLine("            simdgroup_store(acc[ti][tj], &Cs[(sg_row + ti * 8u) * BN + sg_col + tj * 8u], BN);");
        sb.AppendLine("        }");
        sb.AppendLine("    }");
        sb.AppendLine("    threadgroup_barrier(mem_flags::mem_threadgroup);");
        sb.AppendLine();
        sb.AppendLine("    for (uint idx = tid_linear; idx < BM * BN; idx += 128u) {");
        sb.AppendLine("        uint r = idx / BN;");
        sb.AppendLine("        uint c = idx % BN;");
        sb.AppendLine("        uint gr = block_row + r;");
        sb.AppendLine("        uint gc = block_col + c;");
        sb.AppendLine("        if (gr < params.M && gc < params.N) {");
        sb.AppendLine("            float val = static_cast<float>(Cs[idx]);");
        if (hasBias)
        {
            sb.AppendLine("            uint b_idx = (params.bias_stride == 1u) ? gc : (gr * params.N + gc);");
            sb.AppendLine("            val += static_cast<float>(Bias[b_idx]);");
        }

        switch (epilogue)
        {
            case FusedEpilogueKind.Relu:
                sb.AppendLine("            val = fmax(val, 0.0f);");
                break;
            case FusedEpilogueKind.Gelu:
                sb.AppendLine($"            val = 0.5f * val * (1.0f + tanh({GeluSqrt2OverPiLiteral} * (val + {GeluCoeffLiteral} * val * val * val)));");
                break;
            case FusedEpilogueKind.Silu:
                sb.AppendLine("            val = val / (1.0f + exp(-val));");
                break;
        }

        sb.AppendLine($"            C[gr * params.N + gc] = static_cast<{elemType}>(val);");
        sb.AppendLine("        }");
        sb.AppendLine("    }");
        sb.AppendLine("}");
        return sb.ToString();
    }

    /// <summary>
    /// Emits a Metal 3.1 <c>simd_sum</c> warp/threadgroup-reduced Fused Residual LayerNorm compute kernel.
    /// </summary>
    public static string EmitFusedResidualLayerNorm(
        string kernelName,
        ResidualLayerNormMode mode,
        float epsilon = 1e-5f,
        bool hasGamma = true,
        bool hasBeta = true,
        IrDataType dataType = IrDataType.Float32,
        bool includeHeaders = true)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(kernelName);
        string elemType = dataType == IrDataType.Float16 ? "half" : "float";
        string epsLiteral = epsilon.ToString("G9", CultureInfo.InvariantCulture) + "f";

        var sb = new StringBuilder(3072);
        if (includeHeaders)
        {
            AppendHeader(sb, includeSimdgroup: true, includeSimdgroupMatrix: false, includeAtomic: false);
        }

        sb.AppendLine($"struct {kernelName}_Params {{");
        sb.AppendLine("    uint rows;");
        sb.AppendLine("    uint hidden_dim;");
        sb.AppendLine("    float epsilon;");
        sb.AppendLine("};");
        sb.AppendLine();
        sb.AppendLine($"kernel void {kernelName}(");
        sb.AppendLine($"    device const {elemType}* x [[buffer(0)]],");
        sb.AppendLine($"    device const {elemType}* residual [[buffer(1)]],");
        int nextBuf = 2;
        if (hasGamma)
        {
            sb.AppendLine($"    device const {elemType}* gamma [[buffer({nextBuf++})]],");
        }

        if (hasBeta)
        {
            sb.AppendLine($"    device const {elemType}* beta [[buffer({nextBuf++})]],");
        }

        sb.AppendLine($"    device {elemType}* output [[buffer({nextBuf++})]],");
        sb.AppendLine($"    constant {kernelName}_Params& params [[buffer({nextBuf})]],");
        sb.AppendLine("    uint row [[threadgroup_position_in_grid]],");
        sb.AppendLine("    uint tid [[thread_position_in_threadgroup]],");
        sb.AppendLine("    uint tcount [[threads_per_threadgroup]],");
        sb.AppendLine("    uint simd_lane [[thread_index_in_simdgroup]],");
        sb.AppendLine("    uint simd_id [[simdgroup_index_in_threadgroup]],");
        sb.AppendLine("    uint num_simds [[simdgroups_per_threadgroup]])");
        sb.AppendLine("{");
        sb.AppendLine("    if (row >= params.rows) { return; }");
        sb.AppendLine("    threadgroup float shared_reduce[32];");
        sb.AppendLine("    const uint base_idx = row * params.hidden_dim;");
        sb.AppendLine("    const float eps = (params.epsilon > 0.0f) ? params.epsilon : " + epsLiteral + ";");
        sb.AppendLine();
        sb.AppendLine("    float local_sum = 0.0f;");
        sb.AppendLine("    for (uint col = tid; col < params.hidden_dim; col += tcount) {");
        if (mode == ResidualLayerNormMode.PreNormAdd)
        {
            sb.AppendLine("        float v = static_cast<float>(x[base_idx + col]) + static_cast<float>(residual[base_idx + col]);");
        }
        else
        {
            sb.AppendLine("        float v = static_cast<float>(x[base_idx + col]);");
        }

        sb.AppendLine("        local_sum += v;");
        sb.AppendLine("    }");
        sb.AppendLine("    float sg_sum = simd_sum(local_sum);");
        sb.AppendLine("    if (simd_lane == 0u) { shared_reduce[simd_id] = sg_sum; }");
        sb.AppendLine("    threadgroup_barrier(mem_flags::mem_threadgroup);");
        sb.AppendLine();
        sb.AppendLine("    if (simd_id == 0u) {");
        sb.AppendLine("        float block_val = (simd_lane < num_simds) ? shared_reduce[simd_lane] : 0.0f;");
        sb.AppendLine("        float total = simd_sum(block_val);");
        sb.AppendLine("        if (simd_lane == 0u) { shared_reduce[0] = total / static_cast<float>(params.hidden_dim); }");
        sb.AppendLine("    }");
        sb.AppendLine("    threadgroup_barrier(mem_flags::mem_threadgroup);");
        sb.AppendLine("    const float mean = shared_reduce[0];");
        sb.AppendLine();
        sb.AppendLine("    float local_var = 0.0f;");
        sb.AppendLine("    for (uint col = tid; col < params.hidden_dim; col += tcount) {");
        if (mode == ResidualLayerNormMode.PreNormAdd)
        {
            sb.AppendLine("        float v = static_cast<float>(x[base_idx + col]) + static_cast<float>(residual[base_idx + col]);");
        }
        else
        {
            sb.AppendLine("        float v = static_cast<float>(x[base_idx + col]);");
        }

        sb.AppendLine("        float diff = v - mean;");
        sb.AppendLine("        local_var += diff * diff;");
        sb.AppendLine("    }");
        sb.AppendLine("    float sg_var = simd_sum(local_var);");
        sb.AppendLine("    if (simd_lane == 0u) { shared_reduce[simd_id] = sg_var; }");
        sb.AppendLine("    threadgroup_barrier(mem_flags::mem_threadgroup);");
        sb.AppendLine();
        sb.AppendLine("    if (simd_id == 0u) {");
        sb.AppendLine("        float block_val = (simd_lane < num_simds) ? shared_reduce[simd_lane] : 0.0f;");
        sb.AppendLine("        float total_var = simd_sum(block_val);");
        sb.AppendLine("        if (simd_lane == 0u) { shared_reduce[0] = rsqrt((total_var / static_cast<float>(params.hidden_dim)) + eps); }");
        sb.AppendLine("    }");
        sb.AppendLine("    threadgroup_barrier(mem_flags::mem_threadgroup);");
        sb.AppendLine("    const float inv_std = shared_reduce[0];");
        sb.AppendLine();
        sb.AppendLine("    for (uint col = tid; col < params.hidden_dim; col += tcount) {");
        if (mode == ResidualLayerNormMode.PreNormAdd)
        {
            sb.AppendLine("        float v = static_cast<float>(x[base_idx + col]) + static_cast<float>(residual[base_idx + col]);");
            sb.AppendLine("        float norm = (v - mean) * inv_std;");
        }
        else
        {
            sb.AppendLine("        float v = static_cast<float>(x[base_idx + col]);");
            sb.AppendLine("        float norm = (v - mean) * inv_std;");
        }

        if (hasGamma)
        {
            sb.AppendLine("        norm *= static_cast<float>(gamma[col]);");
        }

        if (hasBeta)
        {
            sb.AppendLine("        norm += static_cast<float>(beta[col]);");
        }

        if (mode == ResidualLayerNormMode.PostNormAdd)
        {
            sb.AppendLine("        norm += static_cast<float>(residual[base_idx + col]);");
        }

        sb.AppendLine($"        output[base_idx + col] = static_cast<{elemType}>(norm);");
        sb.AppendLine("    }");
        sb.AppendLine("}");
        return sb.ToString();
    }

    /// <summary>
    /// Emits a register-fused Metal 3.1 compute kernel for a <see cref="IrOpCode.FusedElementwiseChain"/>.
    /// </summary>
    public static string EmitFusedElementwiseChain(
        string kernelName,
        int inputCount,
        IReadOnlyList<FusedElementwiseStep> steps,
        IrDataType dataType = IrDataType.Float32,
        bool includeHeaders = true)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(kernelName);
        ArgumentNullException.ThrowIfNull(steps);
        if (steps.Count == 0)
        {
            throw new ArgumentException("FusedElementwiseChain requires at least one step.", nameof(steps));
        }

        string elemType = dataType.ToMslTypeName();
        var sb = new StringBuilder(1024);
        if (includeHeaders)
        {
            AppendHeader(sb, includeSimdgroup: false, includeSimdgroupMatrix: false, includeAtomic: false);
        }

        sb.AppendLine($"kernel void {kernelName}(");
        for (int i = 0; i < inputCount; i++)
        {
            sb.AppendLine($"    device const {elemType}* input_{i} [[buffer({i})]],");
        }

        sb.AppendLine($"    device {elemType}* output [[buffer({inputCount})]],");
        sb.AppendLine($"    constant uint& param_n [[buffer({inputCount + 1})]],");
        sb.AppendLine("    uint gid [[thread_position_in_grid]])");
        sb.AppendLine("{");
        sb.AppendLine("    if (gid >= param_n) { return; }");

        for (int i = 0; i < inputCount; i++)
        {
            sb.AppendLine($"    float in_{i} = static_cast<float>(input_{i}[gid]);");
        }

        for (int s = 0; s < steps.Count; s++)
        {
            FusedElementwiseStep step = steps[s];
            string left = step.LeftSlot < 0 ? $"in_{-1 - step.LeftSlot}" : $"t_{step.LeftSlot}";
            string expr = step.OpCode.IsUnaryElementwise()
                ? FormatUnaryMsl(step.OpCode, left)
                : FormatBinaryMsl(
                    step.OpCode,
                    left,
                    step.UsesScalarConstant
                        ? step.ScalarConstant.ToString("G9", CultureInfo.InvariantCulture) + "f"
                        : (step.RightSlot < 0 ? $"in_{-1 - step.RightSlot}" : $"t_{step.RightSlot}"));

            sb.AppendLine($"    float t_{s} = {expr};");
        }

        sb.AppendLine($"    output[gid] = static_cast<{elemType}>(t_{steps.Count - 1});");
        sb.AppendLine("}");
        return sb.ToString();
    }

    /// <summary>
    /// Emits a Metal 3.1 compute shader for any executable <see cref="IrNode"/>.
    /// </summary>
    public static string EmitNodeKernel(IrNode node, string? kernelName = null, bool includeHeaders = true)
    {
        ArgumentNullException.ThrowIfNull(node);
        string name = SanitizeIdentifier(kernelName ?? $"kernel_{node.Name}_{node.Id}");

        return node.OpCode switch
        {
            IrOpCode.FusedGemmEpilogue => EmitFusedGemmEpilogue(
                name,
                node.Epilogue,
                hasBias: node.Inputs.Count >= 3,
                dataType: node.Output.DataType,
                includeHeaders: includeHeaders),

            IrOpCode.MatMul => EmitFusedGemmEpilogue(
                name,
                FusedEpilogueKind.None,
                hasBias: false,
                dataType: node.Output.DataType,
                includeHeaders: includeHeaders),

            IrOpCode.FusedResidualLayerNorm => EmitFusedResidualLayerNorm(
                name,
                node.ResidualMode,
                node.Epsilon,
                hasGamma: node.Inputs.Count >= 3,
                hasBeta: node.Inputs.Count >= 4,
                dataType: node.Output.DataType,
                includeHeaders: includeHeaders),

            IrOpCode.LayerNorm => EmitSingleLayerNorm(
                name,
                node.Epsilon,
                hasGamma: node.Inputs.Count >= 2,
                hasBeta: node.Inputs.Count >= 3,
                dataType: node.Output.DataType,
                includeHeaders: includeHeaders),

            IrOpCode.FusedElementwiseChain => EmitFusedElementwiseChain(
                name,
                node.Inputs.Count,
                node.FusedChainSteps,
                node.Output.DataType,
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
                includeHeaders: includeHeaders),

            _ => EmitGenericElementwiseFallback(name, node, includeHeaders)
        };
    }

    /// <summary>
    /// Emits a complete Metal 3.1 <c>.metal</c> shader library containing kernels for all executable nodes in <paramref name="graph"/>.
    /// </summary>
    public static string EmitGraphLibrary(IrGraph graph)
    {
        ArgumentNullException.ThrowIfNull(graph);

        var sb = new StringBuilder(4096);
        AppendHeader(sb, includeSimdgroup: true, includeSimdgroupMatrix: true, includeAtomic: true);
        sb.AppendLine($"// Compiled Metal 3.1 Graph Library: {graph.Name}");
        sb.AppendLine();

        for (int i = 0; i < graph.Nodes.Count; i++)
        {
            IrNode node = graph.Nodes[i];
            if (node.OpCode is IrOpCode.Input or IrOpCode.Constant)
            {
                continue;
            }

            sb.AppendLine(EmitNodeKernel(node, includeHeaders: false));
            sb.AppendLine();
        }

        return sb.ToString();
    }

    private static string EmitSingleLayerNorm(
        string kernelName,
        float epsilon,
        bool hasGamma,
        bool hasBeta,
        IrDataType dataType,
        bool includeHeaders)
    {
        string elemType = dataType == IrDataType.Float16 ? "half" : "float";
        string epsLiteral = epsilon.ToString("G9", CultureInfo.InvariantCulture) + "f";
        var sb = new StringBuilder(2048);
        if (includeHeaders)
        {
            AppendHeader(sb, includeSimdgroup: true, includeSimdgroupMatrix: false, includeAtomic: false);
        }

        sb.AppendLine($"struct {kernelName}_Params {{ uint rows; uint hidden_dim; float epsilon; }};");
        sb.AppendLine($"kernel void {kernelName}(");
        sb.AppendLine($"    device const {elemType}* x [[buffer(0)]],");
        int nextBuf = 1;
        if (hasGamma) sb.AppendLine($"    device const {elemType}* gamma [[buffer({nextBuf++})]],");
        if (hasBeta) sb.AppendLine($"    device const {elemType}* beta [[buffer({nextBuf++})]],");
        sb.AppendLine($"    device {elemType}* output [[buffer({nextBuf++})]],");
        sb.AppendLine($"    constant {kernelName}_Params& params [[buffer({nextBuf})]],");
        sb.AppendLine("    uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],");
        sb.AppendLine("    uint tcount [[threads_per_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],");
        sb.AppendLine("    uint simd_id [[simdgroup_index_in_threadgroup]], uint num_simds [[simdgroups_per_threadgroup]])");
        sb.AppendLine("{");
        sb.AppendLine("    if (row >= params.rows) { return; }");
        sb.AppendLine("    threadgroup float shared_reduce[32];");
        sb.AppendLine("    const uint base_idx = row * params.hidden_dim;");
        sb.AppendLine($"    const float eps = (params.epsilon > 0.0f) ? params.epsilon : {epsLiteral};");
        sb.AppendLine("    float local_sum = 0.0f;");
        sb.AppendLine("    for (uint col = tid; col < params.hidden_dim; col += tcount) { local_sum += static_cast<float>(x[base_idx + col]); }");
        sb.AppendLine("    float sg_sum = simd_sum(local_sum);");
        sb.AppendLine("    if (simd_lane == 0u) { shared_reduce[simd_id] = sg_sum; }");
        sb.AppendLine("    threadgroup_barrier(mem_flags::mem_threadgroup);");
        sb.AppendLine("    if (simd_id == 0u) { float b = (simd_lane < num_simds) ? shared_reduce[simd_lane] : 0.0f; float t = simd_sum(b); if (simd_lane == 0u) { shared_reduce[0] = t / static_cast<float>(params.hidden_dim); } }");
        sb.AppendLine("    threadgroup_barrier(mem_flags::mem_threadgroup);");
        sb.AppendLine("    const float mean = shared_reduce[0];");
        sb.AppendLine("    float local_var = 0.0f;");
        sb.AppendLine("    for (uint col = tid; col < params.hidden_dim; col += tcount) { float d = static_cast<float>(x[base_idx + col]) - mean; local_var += d * d; }");
        sb.AppendLine("    float sg_var = simd_sum(local_var);");
        sb.AppendLine("    if (simd_lane == 0u) { shared_reduce[simd_id] = sg_var; }");
        sb.AppendLine("    threadgroup_barrier(mem_flags::mem_threadgroup);");
        sb.AppendLine("    if (simd_id == 0u) { float b = (simd_lane < num_simds) ? shared_reduce[simd_lane] : 0.0f; float t = simd_sum(b); if (simd_lane == 0u) { shared_reduce[0] = rsqrt((t / static_cast<float>(params.hidden_dim)) + eps); } }");
        sb.AppendLine("    threadgroup_barrier(mem_flags::mem_threadgroup);");
        sb.AppendLine("    const float inv_std = shared_reduce[0];");
        sb.AppendLine("    for (uint col = tid; col < params.hidden_dim; col += tcount) {");
        sb.AppendLine("        float norm = (static_cast<float>(x[base_idx + col]) - mean) * inv_std;");
        if (hasGamma) sb.AppendLine("        norm *= static_cast<float>(gamma[col]);");
        if (hasBeta) sb.AppendLine("        norm += static_cast<float>(beta[col]);");
        sb.AppendLine($"        output[base_idx + col] = static_cast<{elemType}>(norm);");
        sb.AppendLine("    }");
        sb.AppendLine("}");
        return sb.ToString();
    }

    private static string EmitGenericElementwiseFallback(string kernelName, IrNode node, bool includeHeaders)
    {
        var sb = new StringBuilder(512);
        if (includeHeaders)
        {
            AppendHeader(sb, includeSimdgroup: false, includeSimdgroupMatrix: false, includeAtomic: false);
        }

        sb.AppendLine($"// IR Op: {node.OpCode}");
        sb.AppendLine($"kernel void {kernelName}(");
        for (int i = 0; i < node.Inputs.Count; i++)
        {
            sb.AppendLine($"    device const float* input_{i} [[buffer({i})]],");
        }

        sb.AppendLine($"    device float* output [[buffer({node.Inputs.Count})]],");
        sb.AppendLine($"    constant uint& param_n [[buffer({node.Inputs.Count + 1})]],");
        sb.AppendLine("    uint gid [[thread_position_in_grid]])");
        sb.AppendLine("{");
        sb.AppendLine("    if (gid >= param_n) { return; }");
        sb.AppendLine(node.Inputs.Count > 0
            ? "    output[gid] = input_0[gid];"
            : "    output[gid] = 0.0f;");
        sb.AppendLine("}");
        return sb.ToString();
    }

    private static void AppendHeader(StringBuilder sb, bool includeSimdgroup, bool includeSimdgroupMatrix, bool includeAtomic)
    {
        sb.AppendLine("// ===========================================================================");
        sb.AppendLine("// Pure C# .NET 10 Metal 3.1 Shader Generator (Glacier.Compute.Assembler.Metal)");
        sb.AppendLine("// Target: Metal 3.1 (-std=metal3.1)");
        sb.AppendLine("// ===========================================================================");
        sb.AppendLine("#include <metal_stdlib>");
        if (includeSimdgroup)
        {
            sb.AppendLine("#include <metal_simdgroup>");
        }

        if (includeSimdgroupMatrix)
        {
            sb.AppendLine("#include <metal_simdgroup_matrix>");
        }

        if (includeAtomic)
        {
            sb.AppendLine("#include <metal_atomic>");
        }

        sb.AppendLine("using namespace metal;");
        sb.AppendLine();
    }

    private static string FormatUnaryMsl(IrOpCode op, string x) => op switch
    {
        IrOpCode.Identity or IrOpCode.Cast => x,
        IrOpCode.Neg => $"-({x})",
        IrOpCode.Abs => $"fabs({x})",
        IrOpCode.Exp => $"exp({x})",
        IrOpCode.Log => $"log({x})",
        IrOpCode.Sqrt => $"sqrt({x})",
        IrOpCode.Rsqrt => $"rsqrt({x})",
        IrOpCode.Tanh => $"tanh({x})",
        IrOpCode.Sigmoid => $"(1.0f / (1.0f + exp(-({x}))))",
        IrOpCode.Relu => $"fmax({x}, 0.0f)",
        IrOpCode.Gelu => $"(0.5f * ({x}) * (1.0f + tanh({GeluSqrt2OverPiLiteral} * (({x}) + {GeluCoeffLiteral} * ({x}) * ({x}) * ({x})))))",
        IrOpCode.Silu => $"(({x}) / (1.0f + exp(-({x}))))",
        IrOpCode.Step => $"(({x}) > 0.0f ? 1.0f : 0.0f)",
        IrOpCode.Sign => $"(({x}) > 0.0f ? 1.0f : (({x}) < 0.0f ? -1.0f : 0.0f))",
        _ => throw new NotSupportedException($"Unsupported unary IR opcode '{op}' for MSL emission.")
    };

    private static string FormatBinaryMsl(IrOpCode op, string a, string b) => op switch
    {
        IrOpCode.Add => $"({a} + {b})",
        IrOpCode.Sub => $"({a} - {b})",
        IrOpCode.Mul => $"({a} * {b})",
        IrOpCode.Div => $"({a} / {b})",
        IrOpCode.Max => $"fmax({a}, {b})",
        IrOpCode.Min => $"fmin({a}, {b})",
        IrOpCode.Pow => $"pow({a}, {b})",
        _ => throw new NotSupportedException($"Unsupported binary IR opcode '{op}' for MSL emission.")
    };

    private static string SanitizeIdentifier(string raw)
    {
        var sb = new StringBuilder(raw.Length);
        for (int i = 0; i < raw.Length; i++)
        {
            char c = raw[i];
            sb.Append(char.IsAsciiLetterOrDigit(c) || c == '_' ? c : '_');
        }

        if (sb.Length == 0 || char.IsAsciiDigit(sb[0]))
        {
            sb.Insert(0, 'k');
        }

        return sb.ToString();
    }
}
