// <copyright file="PtxEmitter.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Compute.Assembler.Ptx;

using System;
using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

/// <summary>
/// High-performance NVIDIA PTX 8.0 JIT assembly generator.
/// Generates compliant PTX 8.0 text for sm_80, sm_89, and sm_90 architectures with typed virtual register allocation.
/// </summary>
public static class PtxEmitter
{
    private static readonly string Nl = Environment.NewLine;
    private static readonly string PtxHeaderPrefix =
        "// ===========================================================================" + Nl +
        "// Pure C# .NET 10 PTX 8.0 JIT Generator (Glacier.Compute.Assembler)" + Nl +
        "// ===========================================================================" + Nl +
        ".version 8.0" + Nl +
        ".target ";
    private static readonly string PtxAddressAndEntryPrefix =
        Nl + ".address_size 64" + Nl + Nl + ".visible .entry ";
    private static readonly string PtxParamsDecl =
        "(" + Nl +
        "    .param .u64 param_input_a," + Nl +
        "    .param .u64 param_input_b," + Nl +
        "    .param .u64 param_output," + Nl +
        "    .param .u32 param_n" + Nl +
        ")" + Nl + "{" + Nl;
    private static readonly string PtxFixedPreludeNoExit =
        "    // Load kernel parameters" + Nl +
        "    ld.param.u64 %rd0, [param_input_a];" + Nl +
        "    ld.param.u64 %rd1, [param_input_b];" + Nl +
        "    ld.param.u64 %rd2, [param_output];" + Nl +
        "    ld.param.u32 %r0, [param_n];" + Nl + Nl +
        "    // Global thread index: gid = ctaid.x * ntid.x + tid.x" + Nl +
        "    mov.u32 %r1, %ctaid.x;" + Nl +
        "    mov.u32 %r2, %ntid.x;" + Nl +
        "    mov.u32 %r3, %tid.x;" + Nl +
        "    mad.lo.u32 %r4, %r1, %r2, %r3;" + Nl + Nl;
    private static readonly string PtxFixedPrelude =
        PtxFixedPreludeNoExit +
        "    // Boundary guard" + Nl +
        "    setp.ge.u32 %p0, %r4, %r0;" + Nl +
        "    @%p0 bra KERNEL_EXIT;" + Nl + Nl;
    private static readonly string PtxFooter =
        Nl + "KERNEL_EXIT:" + Nl + "    ret;" + Nl + "}" + Nl;

    private static readonly string[] SmallIntStrings = CreateSmallIntStrings();
    private static readonly string[] RegF = CreatePrefixTable("%f", 64);
    private static readonly string[] RegR = CreatePrefixTable("%r", 72);
    private static readonly string[] RegRd = CreatePrefixTable("%rd", 8);
    private static readonly string[] RegP = CreatePrefixTable("%p", 4);
    private const string HexDigits = "0123456789ABCDEF";

    private static string[] CreateSmallIntStrings()
    {
        var arr = new string[128];
        for (int i = 0; i < arr.Length; i++)
        {
            arr[i] = i.ToString();
        }

        return arr;
    }

    private static string[] CreatePrefixTable(string prefix, int count)
    {
        var arr = new string[count];
        for (int i = 0; i < count; i++)
        {
            arr[i] = prefix + i.ToString();
        }

        return arr;
    }

    /// <summary>
    /// Default target architecture for generated PTX.
    /// </summary>
    public const string DefaultTargetArch = "sm_90";

    /// <summary>
    /// Emits PTX 8.0 source text for a standard compute kernel from intermediate instructions.
    /// </summary>
    /// <param name="instructions">The sequence of intermediate instructions.</param>
    /// <param name="kernelName">The name of the entry kernel.</param>
    /// <param name="targetArch">The target compute architecture (e.g. sm_90, sm_89, sm_80).</param>
    /// <returns>A valid PTX 8.0 assembly string.</returns>
    [SkipLocalsInit]
    public static string Emit(ReadOnlySpan<Instruction> instructions, string kernelName = "glacier_compute_kernel", string targetArch = DefaultTargetArch)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(kernelName);
        ArgumentException.ThrowIfNullOrWhiteSpace(targetArch);

        // Pre-scan all instructions (including after Return) to reject unknown opcodes and collect live virtual registers.
        ulong usedFloatRegs = 0;
        ulong usedUintRegs = 0;
        bool usesShared = false;
        bool usesShuffle = false;
        bool usesGlobalMem = false;
        bool usesBarrier = false;
        bool scanTerminated = false;

        for (int i = 0; i < instructions.Length; i++)
        {
            var inst = instructions[i];
            if (inst.Opcode < (int)ComputeOpcode.Nop || inst.Opcode > (int)ComputeOpcode.Return)
            {
                throw new NotSupportedException($"Unsupported ComputeOpcode '{inst.Opcode}' at instruction index {i} for PTX 8.0 emission.");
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
                    break;
                case ComputeOpcode.BarrierSync:
                    usesBarrier = true;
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
                    usesGlobalMem = true;
                    usedUintRegs |= (1UL << b);
                    usedFloatRegs |= (1UL << d);
                    break;

                case ComputeOpcode.StoreGlobal:
                    usesGlobalMem = true;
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
                    usesGlobalMem = true;
                    usedFloatRegs |= (1UL << a) | (1UL << d);
                    usedUintRegs |= (1UL << b);
                    break;

                case ComputeOpcode.Return:
                    scanTerminated = true;
                    break;
            }
        }

        const int rdParamA = 0;
        const int rdParamB = 1;
        const int rdParamOut = 2;

        bool usesMem = usesGlobalMem || usesShared;
        int pMemGuard = usesMem ? 1 : -1;
        int rShflIn = usesShuffle ? 5 : -1;
        int rShflOut = usesShuffle ? 6 : -1;
        int rdByteOffset = usesMem ? 3 : -1;
        int rdAddr = usesMem ? 4 : -1;
        int rdSmemBase = usesShared ? 5 : -1;

        int predCount = usesMem ? 2 : 1;
        int nextR = usesShuffle ? 7 : 5;
        int rCount = nextR + BitOperations.PopCount(usedUintRegs);
        int rdCount = usesShared ? 6 : (usesMem ? 5 : 3);
        int fCount = BitOperations.PopCount(usedFloatRegs);
        int nextF = 0;

        Span<int> uintMap = stackalloc int[64];
        Span<int> floatMap = stackalloc int[64];
        uintMap.Fill(-1);
        floatMap.Fill(-1);

        var writer = new SpanCharWriter(stackalloc char[4096]);
        try
        {
            writer.Append(PtxHeaderPrefix);
            writer.Append(targetArch);
            writer.Append(PtxAddressAndEntryPrefix);
            writer.Append(kernelName);
            writer.Append(PtxParamsDecl);

            writer.Append("    .reg .pred %p<"); writer.AppendInt(predCount); writer.AppendLine(">;");
            writer.Append("    .reg .b32  %r<"); writer.AppendInt(rCount); writer.AppendLine(">;");
            writer.Append("    .reg .b64  %rd<"); writer.AppendInt(rdCount); writer.AppendLine(">;");
            if (fCount > 0)
            {
                writer.Append("    .reg .f32  %f<"); writer.AppendInt(fCount); writer.AppendLine(">;");
            }

            if (usesShared)
            {
                writer.AppendLine("    .shared .align 4 .b8 smem_workspace[4096];");
            }

            writer.AppendLine();
            writer.Append((usesBarrier || usesShuffle) ? PtxFixedPreludeNoExit : PtxFixedPrelude);

            // Allocate and zero-initialize live typed virtual registers in canonical index order
            if (usedUintRegs != 0 || usedFloatRegs != 0)
            {
                writer.AppendLine("    // Initialize live typed virtual registers");
                for (int r = 0; r < 64; r++)
                {
                    if ((usedUintRegs & (1UL << r)) != 0)
                    {
                        int physR = nextR++;
                        uintMap[r] = physR;
                        writer.Append("    mov.u32 "); writer.Append(RegR[physR]); writer.AppendLine(", 0;");
                    }

                    if ((usedFloatRegs & (1UL << r)) != 0)
                    {
                        int physF = nextF++;
                        floatMap[r] = physF;
                        writer.Append("    mov.f32 "); writer.Append(RegF[physF]); writer.AppendLine(", 0f00000000;");
                    }
                }

                writer.AppendLine();
            }

            writer.AppendLine("    // Kernel Instruction Stream");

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
                        writer.AppendLine("    nop;");
                        break;

                    case ComputeOpcode.Add:
                        writer.Append("    add.f32 "); writer.Append(RegF[GetFloat(floatMap, d)]); writer.AppendCommaSpace(); writer.Append(RegF[GetFloat(floatMap, a)]); writer.AppendCommaSpace(); writer.Append(RegF[GetFloat(floatMap, b)]); writer.AppendLineChar(';');
                        break;

                    case ComputeOpcode.Sub:
                        writer.Append("    sub.f32 "); writer.Append(RegF[GetFloat(floatMap, d)]); writer.AppendCommaSpace(); writer.Append(RegF[GetFloat(floatMap, a)]); writer.AppendCommaSpace(); writer.Append(RegF[GetFloat(floatMap, b)]); writer.AppendLineChar(';');
                        break;

                    case ComputeOpcode.Mul:
                        writer.Append("    mul.f32 "); writer.Append(RegF[GetFloat(floatMap, d)]); writer.AppendCommaSpace(); writer.Append(RegF[GetFloat(floatMap, a)]); writer.AppendCommaSpace(); writer.Append(RegF[GetFloat(floatMap, b)]); writer.AppendLineChar(';');
                        break;

                    case ComputeOpcode.Div:
                        writer.Append("    div.rn.f32 "); writer.Append(RegF[GetFloat(floatMap, d)]); writer.AppendCommaSpace(); writer.Append(RegF[GetFloat(floatMap, a)]); writer.AppendCommaSpace(); writer.Append(RegF[GetFloat(floatMap, b)]); writer.AppendLineChar(';');
                        break;

                    case ComputeOpcode.Fma:
                        {
                            string rD = RegF[GetFloat(floatMap, d)];
                            writer.Append("    fma.rn.f32 "); writer.Append(rD); writer.AppendCommaSpace(); writer.Append(RegF[GetFloat(floatMap, a)]); writer.AppendCommaSpace(); writer.Append(RegF[GetFloat(floatMap, b)]); writer.AppendCommaSpace(); writer.Append(rD); writer.AppendLineChar(';');
                            break;
                        }

                    case ComputeOpcode.Neg:
                        writer.Append("    neg.f32 "); writer.Append(RegF[GetFloat(floatMap, d)]); writer.AppendCommaSpace(); writer.Append(RegF[GetFloat(floatMap, a)]); writer.AppendLineChar(';');
                        break;

                    case ComputeOpcode.Abs:
                        writer.Append("    abs.f32 "); writer.Append(RegF[GetFloat(floatMap, d)]); writer.AppendCommaSpace(); writer.Append(RegF[GetFloat(floatMap, a)]); writer.AppendLineChar(';');
                        break;

                    case ComputeOpcode.Min:
                        writer.Append("    min.f32 "); writer.Append(RegF[GetFloat(floatMap, d)]); writer.AppendCommaSpace(); writer.Append(RegF[GetFloat(floatMap, a)]); writer.AppendCommaSpace(); writer.Append(RegF[GetFloat(floatMap, b)]); writer.AppendLineChar(';');
                        break;

                    case ComputeOpcode.Max:
                        writer.Append("    max.f32 "); writer.Append(RegF[GetFloat(floatMap, d)]); writer.AppendCommaSpace(); writer.Append(RegF[GetFloat(floatMap, a)]); writer.AppendCommaSpace(); writer.Append(RegF[GetFloat(floatMap, b)]); writer.AppendLineChar(';');
                        break;

                    case ComputeOpcode.Sqrt:
                        writer.Append("    sqrt.rn.f32 "); writer.Append(RegF[GetFloat(floatMap, d)]); writer.AppendCommaSpace(); writer.Append(RegF[GetFloat(floatMap, a)]); writer.AppendLineChar(';');
                        break;

                    case ComputeOpcode.Rsqrt:
                        writer.Append("    rsqrt.approx.f32 "); writer.Append(RegF[GetFloat(floatMap, d)]); writer.AppendCommaSpace(); writer.Append(RegF[GetFloat(floatMap, a)]); writer.AppendLineChar(';');
                        break;

                    case ComputeOpcode.Exp:
                        {
                            string rA = RegF[GetFloat(floatMap, a)];
                            string rD = RegF[GetFloat(floatMap, d)];
                            writer.Append("    mul.f32 "); writer.Append(rD); writer.AppendCommaSpace(); writer.Append(rA); writer.AppendLine(", 0f3FB8AA3B;");
                            writer.Append("    ex2.approx.f32 "); writer.Append(rD); writer.AppendCommaSpace(); writer.Append(rD); writer.AppendLineChar(';');
                            break;
                        }

                    case ComputeOpcode.Log:
                        {
                            string rA = RegF[GetFloat(floatMap, a)];
                            string rD = RegF[GetFloat(floatMap, d)];
                            writer.Append("    lg2.approx.f32 "); writer.Append(rD); writer.AppendCommaSpace(); writer.Append(rA); writer.AppendLineChar(';');
                            writer.Append("    mul.f32 "); writer.Append(rD); writer.AppendCommaSpace(); writer.Append(rD); writer.AppendLine(", 0f3F317218;");
                            break;
                        }

                    case ComputeOpcode.Tanh:
                        writer.Append("    tanh.approx.f32 "); writer.Append(RegF[GetFloat(floatMap, d)]); writer.AppendCommaSpace(); writer.Append(RegF[GetFloat(floatMap, a)]); writer.AppendLineChar(';');
                        break;

                    case ComputeOpcode.LoadGlobal:
                        {
                            int bufIdx = Math.Clamp(inst.OperandA, 0, 2);
                            int basePtrReg = bufIdx switch
                            {
                                1 => rdParamB,
                                2 => rdParamOut,
                                _ => rdParamA
                            };
                            string rIdx = RegR[GetUint(uintMap, b)];
                            string fDest = RegF[GetFloat(floatMap, d)];
                            string pGuard = RegP[pMemGuard];
                            string rdOff = RegRd[rdByteOffset];
                            string rdAd = RegRd[rdAddr];

                            writer.Append("    setp.ge.u32 "); writer.Append(pGuard); writer.AppendCommaSpace(); writer.Append(rIdx); writer.AppendLine(", %r0;");
                            writer.Append("    mul.wide.u32 "); writer.Append(rdOff); writer.AppendCommaSpace(); writer.Append(rIdx); writer.AppendLine(", 4;");
                            writer.Append("    add.u64 "); writer.Append(rdAd); writer.AppendCommaSpace(); writer.Append(RegRd[basePtrReg]); writer.AppendCommaSpace(); writer.Append(rdOff); writer.AppendLineChar(';');
                            writer.Append("    @!"); writer.Append(pGuard); writer.Append(" ld.global.f32 "); writer.Append(fDest); writer.Append(", ["); writer.Append(rdAd); writer.AppendLine("];");
                            writer.Append("    @"); writer.Append(pGuard); writer.Append(" mov.f32 "); writer.Append(fDest); writer.AppendLine(", 0f00000000;");
                            break;
                        }

                    case ComputeOpcode.StoreGlobal:
                        {
                            string rIdx = RegR[GetUint(uintMap, b)];
                            string fSrc = RegF[GetFloat(floatMap, a)];
                            string pGuard = RegP[pMemGuard];
                            string rdOff = RegRd[rdByteOffset];
                            string rdAd = RegRd[rdAddr];

                            writer.Append("    setp.ge.u32 "); writer.Append(pGuard); writer.AppendCommaSpace(); writer.Append(rIdx); writer.AppendLine(", %r0;");
                            writer.Append("    mul.wide.u32 "); writer.Append(rdOff); writer.AppendCommaSpace(); writer.Append(rIdx); writer.AppendLine(", 4;");
                            writer.Append("    add.u64 "); writer.Append(rdAd); writer.Append(", %rd2, "); writer.Append(rdOff); writer.AppendLineChar(';');
                            writer.Append("    @!"); writer.Append(pGuard); writer.Append(" st.global.f32 ["); writer.Append(rdAd); writer.Append("], "); writer.Append(fSrc); writer.AppendLineChar(';');
                            break;
                        }

                    case ComputeOpcode.LoadShared:
                        {
                            string rIdx = RegR[GetUint(uintMap, b)];
                            string fDest = RegF[GetFloat(floatMap, d)];
                            string pGuard = RegP[pMemGuard];
                            string rdOff = RegRd[rdByteOffset];
                            string rdAd = RegRd[rdAddr];
                            string rdSm = RegRd[rdSmemBase];

                            writer.Append("    setp.ge.u32 "); writer.Append(pGuard); writer.AppendCommaSpace(); writer.Append(rIdx); writer.AppendLine(", 1024;");
                            writer.Append("    mul.wide.u32 "); writer.Append(rdOff); writer.AppendCommaSpace(); writer.Append(rIdx); writer.AppendLine(", 4;");
                            writer.Append("    mov.u64 "); writer.Append(rdSm); writer.AppendLine(", smem_workspace;");
                            writer.Append("    add.u64 "); writer.Append(rdAd); writer.AppendCommaSpace(); writer.Append(rdSm); writer.AppendCommaSpace(); writer.Append(rdOff); writer.AppendLineChar(';');
                            writer.Append("    @!"); writer.Append(pGuard); writer.Append(" ld.shared.f32 "); writer.Append(fDest); writer.Append(", ["); writer.Append(rdAd); writer.AppendLine("];");
                            writer.Append("    @"); writer.Append(pGuard); writer.Append(" mov.f32 "); writer.Append(fDest); writer.AppendLine(", 0f00000000;");
                            break;
                        }

                    case ComputeOpcode.StoreShared:
                        {
                            string rIdx = RegR[GetUint(uintMap, b)];
                            string fSrc = RegF[GetFloat(floatMap, a)];
                            string pGuard = RegP[pMemGuard];
                            string rdOff = RegRd[rdByteOffset];
                            string rdAd = RegRd[rdAddr];
                            string rdSm = RegRd[rdSmemBase];

                            writer.Append("    setp.ge.u32 "); writer.Append(pGuard); writer.AppendCommaSpace(); writer.Append(rIdx); writer.AppendLine(", 1024;");
                            writer.Append("    mul.wide.u32 "); writer.Append(rdOff); writer.AppendCommaSpace(); writer.Append(rIdx); writer.AppendLine(", 4;");
                            writer.Append("    mov.u64 "); writer.Append(rdSm); writer.AppendLine(", smem_workspace;");
                            writer.Append("    add.u64 "); writer.Append(rdAd); writer.AppendCommaSpace(); writer.Append(rdSm); writer.AppendCommaSpace(); writer.Append(rdOff); writer.AppendLineChar(';');
                            writer.Append("    @!"); writer.Append(pGuard); writer.Append(" st.shared.f32 ["); writer.Append(rdAd); writer.Append("], "); writer.Append(fSrc); writer.AppendLineChar(';');
                            break;
                        }

                    case ComputeOpcode.LoadConstant:
                        {
                            uint bits = (uint)inst.OperandA;
                            if ((usedFloatRegs & (1UL << d)) != 0)
                            {
                                writer.Append("    mov.f32 "); writer.Append(RegF[GetFloat(floatMap, d)]); writer.Append(", 0f"); writer.AppendHex8(bits); writer.AppendLineChar(';');
                            }

                            if ((usedUintRegs & (1UL << d)) != 0)
                            {
                                writer.Append("    mov.u32 "); writer.Append(RegR[GetUint(uintMap, d)]); writer.Append(", 0x"); writer.AppendHex8(bits); writer.AppendLineChar(';');
                            }

                            break;
                        }

                    case ComputeOpcode.ShflSyncBfly:
                        {
                            int laneMask = inst.OperandB != 0 ? inst.OperandB : 16;
                            string shIn = RegR[rShflIn];
                            string shOut = RegR[rShflOut];
                            writer.Append("    mov.b32 "); writer.Append(shIn); writer.AppendCommaSpace(); writer.Append(RegF[GetFloat(floatMap, a)]); writer.AppendLineChar(';');
                            writer.Append("    shfl.sync.bfly.b32 "); writer.Append(shOut); writer.AppendCommaSpace(); writer.Append(shIn); writer.AppendCommaSpace(); writer.AppendInt(laneMask); writer.AppendLine(", 0x1f, 0xffffffff;");
                            writer.Append("    mov.b32 "); writer.Append(RegF[GetFloat(floatMap, d)]); writer.AppendCommaSpace(); writer.Append(shOut); writer.AppendLineChar(';');
                            break;
                        }

                    case ComputeOpcode.BarrierSync:
                        writer.AppendLine("    bar.sync 0;");
                        break;

                    case ComputeOpcode.LocalId:
                        {
                            string rDest = RegR[GetUint(uintMap, d)];
                            writer.Append("    mov.u32 "); writer.Append(rDest); writer.AppendLine(", %tid.x;");
                            if ((usedFloatRegs & (1UL << d)) != 0)
                            {
                                writer.Append("    cvt.rn.f32.u32 "); writer.Append(RegF[GetFloat(floatMap, d)]); writer.AppendCommaSpace(); writer.Append(rDest); writer.AppendLineChar(';');
                            }

                            break;
                        }

                    case ComputeOpcode.GlobalId:
                        {
                            string rDest = RegR[GetUint(uintMap, d)];
                            writer.Append("    mov.u32 "); writer.Append(rDest); writer.AppendLine(", %r4;");
                            if ((usedFloatRegs & (1UL << d)) != 0)
                            {
                                writer.Append("    cvt.rn.f32.u32 "); writer.Append(RegF[GetFloat(floatMap, d)]); writer.AppendCommaSpace(); writer.Append(rDest); writer.AppendLineChar(';');
                            }

                            break;
                        }

                    case ComputeOpcode.AtomicAdd:
                        {
                            string rIdx = RegR[GetUint(uintMap, b)];
                            string fSrc = RegF[GetFloat(floatMap, a)];
                            string fDest = RegF[GetFloat(floatMap, d)];
                            string pGuard = RegP[pMemGuard];
                            string rdOff = RegRd[rdByteOffset];
                            string rdAd = RegRd[rdAddr];

                            writer.Append("    setp.ge.u32 "); writer.Append(pGuard); writer.AppendCommaSpace(); writer.Append(rIdx); writer.AppendLine(", %r0;");
                            writer.Append("    mul.wide.u32 "); writer.Append(rdOff); writer.AppendCommaSpace(); writer.Append(rIdx); writer.AppendLine(", 4;");
                            writer.Append("    add.u64 "); writer.Append(rdAd); writer.Append(", %rd2, "); writer.Append(rdOff); writer.AppendLineChar(';');
                            writer.Append("    @!"); writer.Append(pGuard); writer.Append(" atom.global.add.f32 "); writer.Append(fDest); writer.Append(", ["); writer.Append(rdAd); writer.Append("], "); writer.Append(fSrc); writer.AppendLineChar(';');
                            writer.Append("    @"); writer.Append(pGuard); writer.Append(" mov.f32 "); writer.Append(fDest); writer.AppendLine(", 0f00000000;");
                            break;
                        }

                    case ComputeOpcode.Return:
                        writer.AppendLine("    bra KERNEL_EXIT;");
                        terminated = true;
                        break;

                    default:
                        throw new NotSupportedException($"Unsupported ComputeOpcode '{inst.Opcode}' for PTX 8.0 emission.");
                }
            }

            writer.Append(PtxFooter);
            return writer.ToString();
        }
        finally
        {
            writer.Dispose();
        }
    }

    private static int GetUint(ReadOnlySpan<int> uintMap, int vreg)
    {
        int idx = uintMap[vreg];
        return idx >= 0 ? idx : ThrowMissingUint(vreg);
    }

    private static int GetFloat(ReadOnlySpan<int> floatMap, int vreg)
    {
        int idx = floatMap[vreg];
        return idx >= 0 ? idx : ThrowMissingFloat(vreg);
    }

    private static int ThrowMissingUint(int vreg) =>
        throw new InvalidOperationException($"Virtual uint register r{vreg} was referenced without being allocated.");

    private static int ThrowMissingFloat(int vreg) =>
        throw new InvalidOperationException($"Virtual float register f{vreg} was referenced without being allocated.");

    private ref struct SpanCharWriter
    {
        private Span<char> _buffer;
        private char[]? _rented;
        private int _pos;

        public SpanCharWriter(Span<char> initialBuffer)
        {
            _buffer = initialBuffer;
            _rented = null;
            _pos = 0;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void Append(string value)
        {
            int len = value.Length;
            if ((uint)(_pos + len) > (uint)_buffer.Length)
            {
                Grow(len);
            }

            Unsafe.CopyBlockUnaligned(
                ref Unsafe.As<char, byte>(ref Unsafe.Add(ref MemoryMarshal.GetReference(_buffer), _pos)),
                ref Unsafe.As<char, byte>(ref MemoryMarshal.GetReference(value.AsSpan())),
                (uint)len * 2u);
            _pos += len;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void AppendCommaSpace()
        {
            if ((uint)(_pos + 2) > (uint)_buffer.Length)
            {
                Grow(2);
            }

            ref char dst = ref Unsafe.Add(ref MemoryMarshal.GetReference(_buffer), _pos);
            dst = ',';
            Unsafe.Add(ref dst, 1) = ' ';
            _pos += 2;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void AppendLineChar(char ch)
        {
            int nlLen = Nl.Length;
            int total = 1 + nlLen;
            if ((uint)(_pos + total) > (uint)_buffer.Length)
            {
                Grow(total);
            }

            ref char dst = ref Unsafe.Add(ref MemoryMarshal.GetReference(_buffer), _pos);
            dst = ch;
            if (nlLen == 2)
            {
                Unsafe.Add(ref dst, 1) = '\r';
                Unsafe.Add(ref dst, 2) = '\n';
            }
            else
            {
                Unsafe.Add(ref dst, 1) = '\n';
            }

            _pos += total;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void AppendInt(int value)
        {
            if ((uint)value < (uint)SmallIntStrings.Length)
            {
                Append(SmallIntStrings[value]);
                return;
            }

            if ((uint)(_pos + 16) > (uint)_buffer.Length)
            {
                Grow(16);
            }

            if (!value.TryFormat(_buffer.Slice(_pos), out int written))
            {
                Grow(32);
                value.TryFormat(_buffer.Slice(_pos), out written);
            }

            _pos += written;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void AppendHex8(uint value)
        {
            if ((uint)(_pos + 8) > (uint)_buffer.Length)
            {
                Grow(8);
            }

            Span<char> dst = _buffer.Slice(_pos, 8);
            for (int shift = 28, i = 0; i < 8; shift -= 4, i++)
            {
                dst[i] = HexDigits[(int)((value >> shift) & 0xFu)];
            }

            _pos += 8;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void AppendLine()
        {
            int nlLen = Nl.Length;
            if ((uint)(_pos + nlLen) > (uint)_buffer.Length)
            {
                Grow(nlLen);
            }

            ref char dst = ref Unsafe.Add(ref MemoryMarshal.GetReference(_buffer), _pos);
            if (nlLen == 2)
            {
                dst = '\r';
                Unsafe.Add(ref dst, 1) = '\n';
            }
            else
            {
                dst = '\n';
            }

            _pos += nlLen;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void AppendLine(string value)
        {
            int len = value.Length;
            int nlLen = Nl.Length;
            int total = len + nlLen;
            if ((uint)(_pos + total) > (uint)_buffer.Length)
            {
                Grow(total);
            }

            ref char dst = ref Unsafe.Add(ref MemoryMarshal.GetReference(_buffer), _pos);
            Unsafe.CopyBlockUnaligned(
                ref Unsafe.As<char, byte>(ref dst),
                ref Unsafe.As<char, byte>(ref MemoryMarshal.GetReference(value.AsSpan())),
                (uint)len * 2u);
            if (nlLen == 2)
            {
                Unsafe.Add(ref dst, len) = '\r';
                Unsafe.Add(ref dst, len + 1) = '\n';
            }
            else
            {
                Unsafe.Add(ref dst, len) = '\n';
            }

            _pos += total;
        }

        public readonly override string ToString() => new(_buffer.Slice(0, _pos));

        public void Dispose()
        {
            if (_rented is not null)
            {
                ArrayPool<char>.Shared.Return(_rented);
                _rented = null;
            }
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private void Grow(int additional)
        {
            int newSize = Math.Max(_buffer.Length * 2, _pos + additional);
            char[] next = ArrayPool<char>.Shared.Rent(newSize);
            _buffer.Slice(0, _pos).CopyTo(next);
            if (_rented is not null)
            {
                ArrayPool<char>.Shared.Return(_rented);
            }

            _rented = next;
            _buffer = next;
        }
    }
}
