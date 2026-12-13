// <copyright file="IrBackendLowering.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Compute.Compiler;

using System;
using System.Collections.Generic;
using Glacier.Compute.Assembler;
using Glacier.Compute.Assembler.Hip;
using Glacier.Compute.Assembler.Metal;
using Glacier.Compute.Assembler.Ptx;
using Glacier.Compute.Assembler.SpirV;
using Glacier.Compute.Ir;
using Glacier.Compute.Pipeline;

/// <summary>
/// Lowers SSA <see cref="IrNode"/> operations (including fused super-ops) into low-level
/// <see cref="ComputeOpcode"/> <see cref="Instruction"/> streams for <see cref="PtxEmitter"/> and
/// <see cref="SpirvBinaryEmitter"/>, as well as Metal 3.1 MSL via <see cref="MslEmitter"/> and
/// Wave32/Wave64-portable AMD HIP C++ via <see cref="HipEmitter"/>.
/// </summary>
public static class IrBackendLowering
{
    private const int RegGid = 0;
    private const int RegLid = 1;
    private const int RegInputBase = 2;
    private const int RegStepBase = 10;
    private const int MaxStepSlots = 44;
    private const int RegScratchA = 56;
    private const int RegScratchB = 57;
    private const int RegScratchC = 58;
    private const int RegConstOne = 59;
    private const int RegConstZero = 60;
    private const int RegConstScalar = 61;

    /// <summary>
    /// Lowers a single <see cref="IrNode"/> to a multi-backend <see cref="ComputeKernel"/>
    /// targeting PTX 8.0, SPIR-V 1.6, Metal 3.1 MSL, and AMD HIP C++.
    /// </summary>
    public static ComputeKernel LowerKernel(
        IrNode node,
        string? kernelName = null,
        string ptxTargetArch = PtxEmitter.DefaultTargetArch,
        bool includePtx = true,
        bool includeSpirv = true,
        bool includeMsl = true,
        bool includeHip = true,
        string hipTargetArch = HipEmitter.DefaultTargetArch)
    {
        ArgumentNullException.ThrowIfNull(node);

        string name = SanitizeKernelName(kernelName ?? $"glacier_{node.Name}_{node.Id}");
        Instruction[] instructions = LowerToInstructions(node);

        string? ptx = includePtx ? PtxEmitter.Emit(instructions, name, ptxTargetArch) : null;
        ReadOnlyMemory<byte>? spirv = null;
        if (includeSpirv)
        {
            var emitter = new SpirvBinaryEmitter();
            spirv = emitter.EmitModule(ShaderStage.Compute, instructions);
        }

        string? msl = includeMsl ? MslEmitter.EmitNodeKernel(node, name) : null;
        string? hip = includeHip ? HipEmitter.EmitNodeKernel(node, name, hipTargetArch) : null;
        return new ComputeKernel(name, ShaderStage.Compute, ptx, spirv, dxilContainer: null, mslSource: msl, hipSource: hip);
    }

    /// <summary>
    /// Lowers an <see cref="IrNode"/> into a valid <see cref="ComputeOpcode"/> <see cref="Instruction"/> stream.
    /// </summary>
    public static Instruction[] LowerToInstructions(IrNode node)
    {
        ArgumentNullException.ThrowIfNull(node);

        var insts = new List<Instruction>(32);
        insts.Add(new Instruction((int)ComputeOpcode.GlobalId, 0, 0, RegGid));

        switch (node.OpCode)
        {
            case IrOpCode.FusedElementwiseChain:
                EmitFusedChainInstructions(node, insts);
                break;

            case IrOpCode.FusedGemmEpilogue:
                EmitFusedGemmEpilogueInstructions(node, insts);
                break;

            case IrOpCode.FusedResidualLayerNorm:
                EmitFusedResidualLayerNormInstructions(node, insts);
                break;

            case IrOpCode.MatMul:
                EmitFusedGemmEpilogueInstructions(node, insts, forceNoBiasNoEpilogue: true);
                break;

            case IrOpCode.LayerNorm:
                EmitLayerNormInstructions(node, insts);
                break;

            default:
                EmitSingleOpInstructions(node, insts);
                break;
        }

        insts.Add(new Instruction((int)ComputeOpcode.Return, 0, 0, 0));
        return insts.ToArray();
    }

    private static void EmitFusedChainInstructions(IrNode node, List<Instruction> insts)
    {
        int loadedCount = Math.Min(node.Inputs.Count, 8);
        for (int i = 0; i < loadedCount; i++)
        {
            int bufIdx = i == 0 ? 0 : 1;
            insts.Add(new Instruction((int)ComputeOpcode.LoadGlobal, bufIdx, RegGid, RegInputBase + i));
        }

        var steps = node.FusedChainSteps;
        for (int s = 0; s < steps.Length; s++)
        {
            FusedElementwiseStep step = steps[s];
            int dstReg = RegStepBase + (s % MaxStepSlots);
            int leftReg = step.LeftSlot < 0
                ? RegInputBase + ((-1 - step.LeftSlot) % Math.Max(1, loadedCount))
                : RegStepBase + (step.LeftSlot % MaxStepSlots);

            if (step.OpCode.IsUnaryElementwise())
            {
                EmitUnaryOp(step.OpCode, leftReg, dstReg, insts);
            }
            else
            {
                int rightReg;
                if (step.UsesScalarConstant)
                {
                    int bits = BitConverter.SingleToInt32Bits(step.ScalarConstant);
                    insts.Add(new Instruction((int)ComputeOpcode.LoadConstant, bits, 0, RegConstScalar));
                    rightReg = RegConstScalar;
                }
                else
                {
                    rightReg = step.RightSlot < 0
                        ? RegInputBase + ((-1 - step.RightSlot) % Math.Max(1, loadedCount))
                        : RegStepBase + (step.RightSlot % MaxStepSlots);
                }

                EmitBinaryOp(step.OpCode, leftReg, rightReg, dstReg, insts);
            }
        }

        int finalReg = RegStepBase + ((steps.Length - 1) % MaxStepSlots);
        insts.Add(new Instruction((int)ComputeOpcode.StoreGlobal, finalReg, RegGid, 0));
    }

    private static void EmitFusedGemmEpilogueInstructions(
        IrNode node,
        List<Instruction> insts,
        bool forceNoBiasNoEpilogue = false)
    {
        insts.Add(new Instruction((int)ComputeOpcode.LocalId, 0, 0, RegLid));
        insts.Add(new Instruction((int)ComputeOpcode.LoadGlobal, 0, RegGid, RegInputBase));
        insts.Add(new Instruction((int)ComputeOpcode.LoadGlobal, 1, RegGid, RegInputBase + 1));

        // Tile stage in workgroup shared memory + barrier + MAC
        insts.Add(new Instruction((int)ComputeOpcode.StoreShared, RegInputBase, RegLid, 0));
        insts.Add(new Instruction((int)ComputeOpcode.BarrierSync, 0, 0, 0));
        insts.Add(new Instruction((int)ComputeOpcode.LoadShared, 0, RegLid, RegScratchA));
        insts.Add(new Instruction((int)ComputeOpcode.LoadConstant, 0, 0, RegScratchC));
        insts.Add(new Instruction((int)ComputeOpcode.Fma, RegScratchA, RegInputBase + 1, RegScratchC));

        int accReg = RegScratchC;
        if (!forceNoBiasNoEpilogue && node.Inputs.Count >= 3)
        {
            insts.Add(new Instruction((int)ComputeOpcode.LoadGlobal, 1, RegGid, RegScratchB));
            insts.Add(new Instruction((int)ComputeOpcode.Add, accReg, RegScratchB, accReg));
        }

        int outReg = RegStepBase;
        FusedEpilogueKind epilogue = forceNoBiasNoEpilogue ? FusedEpilogueKind.None : node.Epilogue;
        switch (epilogue)
        {
            case FusedEpilogueKind.Relu:
                EmitUnaryOp(IrOpCode.Relu, accReg, outReg, insts);
                break;
            case FusedEpilogueKind.Gelu:
                EmitUnaryOp(IrOpCode.Gelu, accReg, outReg, insts);
                break;
            case FusedEpilogueKind.Silu:
                EmitUnaryOp(IrOpCode.Silu, accReg, outReg, insts);
                break;
            default:
                outReg = accReg;
                break;
        }

        insts.Add(new Instruction((int)ComputeOpcode.StoreGlobal, outReg, RegGid, 0));
    }

    private static void EmitFusedResidualLayerNormInstructions(IrNode node, List<Instruction> insts)
    {
        insts.Add(new Instruction((int)ComputeOpcode.LocalId, 0, 0, RegLid));
        insts.Add(new Instruction((int)ComputeOpcode.LoadGlobal, 0, RegGid, RegInputBase));
        insts.Add(new Instruction((int)ComputeOpcode.LoadGlobal, 1, RegGid, RegInputBase + 1));

        int xReg = RegInputBase;
        int resReg = RegInputBase + 1;
        if (node.ResidualMode == ResidualLayerNormMode.PreNormAdd)
        {
            insts.Add(new Instruction((int)ComputeOpcode.Add, xReg, resReg, RegStepBase));
            xReg = RegStepBase;
        }

        // Subgroup shuffle + shared barrier + rsqrt normalization
        insts.Add(new Instruction((int)ComputeOpcode.StoreShared, xReg, RegLid, 0));
        insts.Add(new Instruction((int)ComputeOpcode.BarrierSync, 0, 0, 0));
        insts.Add(new Instruction((int)ComputeOpcode.ShflSyncBfly, xReg, 16, RegScratchA));
        insts.Add(new Instruction((int)ComputeOpcode.Add, xReg, RegScratchA, RegScratchA));

        int epsBits = BitConverter.SingleToInt32Bits(node.Epsilon);
        insts.Add(new Instruction((int)ComputeOpcode.LoadConstant, epsBits, 0, RegScratchB));
        insts.Add(new Instruction((int)ComputeOpcode.Add, RegScratchA, RegScratchB, RegScratchB));
        insts.Add(new Instruction((int)ComputeOpcode.Rsqrt, RegScratchB, 0, RegScratchC));
        insts.Add(new Instruction((int)ComputeOpcode.Sub, xReg, RegScratchA, RegStepBase + 1));
        insts.Add(new Instruction((int)ComputeOpcode.Mul, RegStepBase + 1, RegScratchC, RegStepBase + 2));

        int finalReg = RegStepBase + 2;
        if (node.ResidualMode == ResidualLayerNormMode.PostNormAdd)
        {
            insts.Add(new Instruction((int)ComputeOpcode.Add, finalReg, resReg, RegStepBase + 3));
            finalReg = RegStepBase + 3;
        }

        insts.Add(new Instruction((int)ComputeOpcode.StoreGlobal, finalReg, RegGid, 0));
    }

    private static void EmitLayerNormInstructions(IrNode node, List<Instruction> insts)
    {
        insts.Add(new Instruction((int)ComputeOpcode.LocalId, 0, 0, RegLid));
        insts.Add(new Instruction((int)ComputeOpcode.LoadGlobal, 0, RegGid, RegInputBase));
        insts.Add(new Instruction((int)ComputeOpcode.ShflSyncBfly, RegInputBase, 16, RegScratchA));
        int epsBits = BitConverter.SingleToInt32Bits(node.Epsilon);
        insts.Add(new Instruction((int)ComputeOpcode.LoadConstant, epsBits, 0, RegScratchB));
        insts.Add(new Instruction((int)ComputeOpcode.Add, RegScratchA, RegScratchB, RegScratchB));
        insts.Add(new Instruction((int)ComputeOpcode.Rsqrt, RegScratchB, 0, RegScratchC));
        insts.Add(new Instruction((int)ComputeOpcode.Mul, RegInputBase, RegScratchC, RegStepBase));
        insts.Add(new Instruction((int)ComputeOpcode.StoreGlobal, RegStepBase, RegGid, 0));
    }

    private static void EmitSingleOpInstructions(IrNode node, List<Instruction> insts)
    {
        int outReg = RegStepBase;
        if (node.Inputs.Count == 0)
        {
            insts.Add(new Instruction((int)ComputeOpcode.LoadConstant, 0, 0, outReg));
        }
        else if (node.Inputs.Count == 1)
        {
            insts.Add(new Instruction((int)ComputeOpcode.LoadGlobal, 0, RegGid, RegInputBase));
            if (node.OpCode.IsUnaryElementwise())
            {
                EmitUnaryOp(node.OpCode, RegInputBase, outReg, insts);
            }
            else if (node.OpCode is IrOpCode.Sum or IrOpCode.Mean or IrOpCode.Variance)
            {
                insts.Add(new Instruction((int)ComputeOpcode.ShflSyncBfly, RegInputBase, 16, RegScratchA));
                insts.Add(new Instruction((int)ComputeOpcode.Add, RegInputBase, RegScratchA, outReg));
            }
            else if (node.OpCode == IrOpCode.Softmax)
            {
                insts.Add(new Instruction((int)ComputeOpcode.Exp, RegInputBase, 0, RegScratchA));
                insts.Add(new Instruction((int)ComputeOpcode.ShflSyncBfly, RegScratchA, 16, RegScratchB));
                insts.Add(new Instruction((int)ComputeOpcode.Add, RegScratchA, RegScratchB, RegScratchB));
                insts.Add(new Instruction((int)ComputeOpcode.Div, RegScratchA, RegScratchB, outReg));
            }
            else
            {
                insts.Add(new Instruction((int)ComputeOpcode.LoadConstant, 0, 0, RegConstZero));
                insts.Add(new Instruction((int)ComputeOpcode.Add, RegInputBase, RegConstZero, outReg));
            }
        }
        else
        {
            insts.Add(new Instruction((int)ComputeOpcode.LoadGlobal, 0, RegGid, RegInputBase));
            insts.Add(new Instruction((int)ComputeOpcode.LoadGlobal, 1, RegGid, RegInputBase + 1));
            EmitBinaryOp(node.OpCode, RegInputBase, RegInputBase + 1, outReg, insts);
        }

        insts.Add(new Instruction((int)ComputeOpcode.StoreGlobal, outReg, RegGid, 0));
    }

    private static void EmitUnaryOp(IrOpCode op, int srcReg, int dstReg, List<Instruction> insts)
    {
        switch (op)
        {
            case IrOpCode.Identity:
            case IrOpCode.Cast:
                insts.Add(new Instruction((int)ComputeOpcode.LoadConstant, 0, 0, RegConstZero));
                insts.Add(new Instruction((int)ComputeOpcode.Add, srcReg, RegConstZero, dstReg));
                break;
            case IrOpCode.Neg:
                insts.Add(new Instruction((int)ComputeOpcode.Neg, srcReg, 0, dstReg));
                break;
            case IrOpCode.Abs:
                insts.Add(new Instruction((int)ComputeOpcode.Abs, srcReg, 0, dstReg));
                break;
            case IrOpCode.Exp:
                insts.Add(new Instruction((int)ComputeOpcode.Exp, srcReg, 0, dstReg));
                break;
            case IrOpCode.Log:
                insts.Add(new Instruction((int)ComputeOpcode.Log, srcReg, 0, dstReg));
                break;
            case IrOpCode.Sqrt:
                insts.Add(new Instruction((int)ComputeOpcode.Sqrt, srcReg, 0, dstReg));
                break;
            case IrOpCode.Rsqrt:
                insts.Add(new Instruction((int)ComputeOpcode.Rsqrt, srcReg, 0, dstReg));
                break;
            case IrOpCode.Tanh:
                insts.Add(new Instruction((int)ComputeOpcode.Tanh, srcReg, 0, dstReg));
                break;
            case IrOpCode.Relu:
                insts.Add(new Instruction((int)ComputeOpcode.LoadConstant, 0, 0, RegConstZero));
                insts.Add(new Instruction((int)ComputeOpcode.Max, srcReg, RegConstZero, dstReg));
                break;
            case IrOpCode.Sigmoid:
                insts.Add(new Instruction((int)ComputeOpcode.Neg, srcReg, 0, RegScratchA));
                insts.Add(new Instruction((int)ComputeOpcode.Exp, RegScratchA, 0, RegScratchA));
                insts.Add(new Instruction((int)ComputeOpcode.LoadConstant, BitConverter.SingleToInt32Bits(1.0f), 0, RegConstOne));
                insts.Add(new Instruction((int)ComputeOpcode.Add, RegConstOne, RegScratchA, RegScratchB));
                insts.Add(new Instruction((int)ComputeOpcode.Div, RegConstOne, RegScratchB, dstReg));
                break;
            case IrOpCode.Silu:
                insts.Add(new Instruction((int)ComputeOpcode.Neg, srcReg, 0, RegScratchA));
                insts.Add(new Instruction((int)ComputeOpcode.Exp, RegScratchA, 0, RegScratchA));
                insts.Add(new Instruction((int)ComputeOpcode.LoadConstant, BitConverter.SingleToInt32Bits(1.0f), 0, RegConstOne));
                insts.Add(new Instruction((int)ComputeOpcode.Add, RegConstOne, RegScratchA, RegScratchB));
                insts.Add(new Instruction((int)ComputeOpcode.Div, srcReg, RegScratchB, dstReg));
                break;
            case IrOpCode.Gelu:
                // 0.5 * x * (1 + tanh(0.7978845608 * (x + 0.044715 * x^3)))
                insts.Add(new Instruction((int)ComputeOpcode.Mul, srcReg, srcReg, RegScratchA));
                insts.Add(new Instruction((int)ComputeOpcode.Mul, RegScratchA, srcReg, RegScratchA));
                insts.Add(new Instruction((int)ComputeOpcode.LoadConstant, BitConverter.SingleToInt32Bits(0.044715f), 0, RegScratchB));
                insts.Add(new Instruction((int)ComputeOpcode.Mul, RegScratchA, RegScratchB, RegScratchA));
                insts.Add(new Instruction((int)ComputeOpcode.Add, srcReg, RegScratchA, RegScratchA));
                insts.Add(new Instruction((int)ComputeOpcode.LoadConstant, BitConverter.SingleToInt32Bits(0.7978845608f), 0, RegScratchB));
                insts.Add(new Instruction((int)ComputeOpcode.Mul, RegScratchA, RegScratchB, RegScratchA));
                insts.Add(new Instruction((int)ComputeOpcode.Tanh, RegScratchA, 0, RegScratchA));
                insts.Add(new Instruction((int)ComputeOpcode.LoadConstant, BitConverter.SingleToInt32Bits(1.0f), 0, RegConstOne));
                insts.Add(new Instruction((int)ComputeOpcode.Add, RegConstOne, RegScratchA, RegScratchA));
                insts.Add(new Instruction((int)ComputeOpcode.LoadConstant, BitConverter.SingleToInt32Bits(0.5f), 0, RegScratchB));
                insts.Add(new Instruction((int)ComputeOpcode.Mul, RegScratchB, srcReg, RegScratchC));
                insts.Add(new Instruction((int)ComputeOpcode.Mul, RegScratchC, RegScratchA, dstReg));
                break;
            case IrOpCode.Step:
            case IrOpCode.Sign:
                insts.Add(new Instruction((int)ComputeOpcode.LoadConstant, 0, 0, RegConstZero));
                insts.Add(new Instruction((int)ComputeOpcode.Max, srcReg, RegConstZero, dstReg));
                break;
            default:
                throw new NotSupportedException($"Unsupported unary IR opcode '{op}' for backend lowering.");
        }
    }

    private static void EmitBinaryOp(IrOpCode op, int leftReg, int rightReg, int dstReg, List<Instruction> insts)
    {
        switch (op)
        {
            case IrOpCode.Add:
                insts.Add(new Instruction((int)ComputeOpcode.Add, leftReg, rightReg, dstReg));
                break;
            case IrOpCode.Sub:
                insts.Add(new Instruction((int)ComputeOpcode.Sub, leftReg, rightReg, dstReg));
                break;
            case IrOpCode.Mul:
                insts.Add(new Instruction((int)ComputeOpcode.Mul, leftReg, rightReg, dstReg));
                break;
            case IrOpCode.Div:
                insts.Add(new Instruction((int)ComputeOpcode.Div, leftReg, rightReg, dstReg));
                break;
            case IrOpCode.Max:
                insts.Add(new Instruction((int)ComputeOpcode.Max, leftReg, rightReg, dstReg));
                break;
            case IrOpCode.Min:
                insts.Add(new Instruction((int)ComputeOpcode.Min, leftReg, rightReg, dstReg));
                break;
            case IrOpCode.Pow:
                insts.Add(new Instruction((int)ComputeOpcode.Log, leftReg, 0, RegScratchA));
                insts.Add(new Instruction((int)ComputeOpcode.Mul, RegScratchA, rightReg, RegScratchA));
                insts.Add(new Instruction((int)ComputeOpcode.Exp, RegScratchA, 0, dstReg));
                break;
            default:
                throw new NotSupportedException($"Unsupported binary IR opcode '{op}' for backend lowering.");
        }
    }

    private static string SanitizeKernelName(string raw)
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
