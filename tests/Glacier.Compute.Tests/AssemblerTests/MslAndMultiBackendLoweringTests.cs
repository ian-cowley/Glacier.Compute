// <copyright file="MslAndMultiBackendLoweringTests.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Compute.Tests.AssemblerTests;

using System;
using System.Collections.Generic;
using Glacier.Compute.Assembler;
using Glacier.Compute.Assembler.Metal;
using Glacier.Compute.Assembler.SpirV;
using Glacier.Compute.Compiler;
using Glacier.Compute.Ir;
using Glacier.Compute.Pipeline;
using Xunit;

public class MslAndMultiBackendLoweringTests
{
    [Fact]
    public void MslEmitter_EmitsValidMetal31ComputeShader_FromInstructionStream()
    {
        var instructions = new Instruction[]
        {
            new((int)ComputeOpcode.GlobalId, 0, 0, 0),
            new((int)ComputeOpcode.LocalId, 0, 0, 1),
            new((int)ComputeOpcode.LoadGlobal, 0, 0, 2),
            new((int)ComputeOpcode.LoadGlobal, 1, 0, 3),
            new((int)ComputeOpcode.LoadConstant, BitConverter.SingleToInt32Bits(1.5f), 0, 4),
            new((int)ComputeOpcode.Fma, 2, 3, 4),
            new((int)ComputeOpcode.Tanh, 4, 0, 5),
            new((int)ComputeOpcode.StoreShared, 5, 1, 0),
            new((int)ComputeOpcode.BarrierSync, 0, 0, 0),
            new((int)ComputeOpcode.LoadShared, 0, 1, 6),
            new((int)ComputeOpcode.ShflSyncBfly, 6, 16, 7),
            new((int)ComputeOpcode.AtomicAdd, 7, 0, 8),
            new((int)ComputeOpcode.StoreGlobal, 8, 0, 0),
            new((int)ComputeOpcode.Return, 0, 0, 0)
        };

        string msl = MslEmitter.Emit(instructions, "glacier_fused_test");

        Assert.Contains("#include <metal_stdlib>", msl);
        Assert.Contains("#include <metal_simdgroup>", msl);
        Assert.Contains("#include <metal_atomic>", msl);
        Assert.Contains("using namespace metal;", msl);
        Assert.Contains("kernel void glacier_fused_test(", msl);
        Assert.Contains("[[buffer(0)]]", msl);
        Assert.Contains("[[buffer(2)]]", msl);
        Assert.Contains("[[thread_position_in_grid]]", msl);
        Assert.Contains("threadgroup float smem_workspace[1024];", msl);
        Assert.Contains("threadgroup_barrier(mem_flags::mem_threadgroup);", msl);
        Assert.Contains("simd_shuffle_xor(", msl);
        Assert.Contains("atomic_fetch_add_explicit(", msl);
        Assert.Contains("fma(", msl);
        Assert.Contains("tanh(", msl);

        // Also test additive ShaderBytecodeBuilder.BuildMsl helper
        var builder = new ShaderBytecodeBuilder();
        string viaBuilder = builder.BuildMsl(instructions, "via_builder");
        Assert.Contains("kernel void via_builder(", viaBuilder);
    }

    [Theory]
    [InlineData(FusedEpilogueKind.None, IrDataType.Float32)]
    [InlineData(FusedEpilogueKind.Relu, IrDataType.Float32)]
    [InlineData(FusedEpilogueKind.Gelu, IrDataType.Float32)]
    [InlineData(FusedEpilogueKind.Silu, IrDataType.Float16)]
    public void MslEmitter_EmitsSimdgroupMatrixFusedGemmEpilogue(FusedEpilogueKind epilogue, IrDataType dtype)
    {
        string msl = MslEmitter.EmitFusedGemmEpilogue("gemm_kernel", epilogue, hasBias: true, dataType: dtype);

        Assert.Contains("#include <metal_simdgroup_matrix>", msl);
        Assert.Contains("kernel void gemm_kernel(", msl);
        string expectedType = dtype == IrDataType.Float16 ? "half" : "float";
        Assert.Contains($"simdgroup_matrix<{expectedType}, 8, 8>", msl);
        Assert.Contains($"make_filled_simdgroup_matrix<{expectedType}, 8, 8>", msl);
        Assert.Contains("simdgroup_load(", msl);
        Assert.Contains("simdgroup_multiply_accumulate(", msl);
        Assert.Contains("simdgroup_store(", msl);
        Assert.Contains("threadgroup_barrier(mem_flags::mem_threadgroup);", msl);

        if (epilogue == FusedEpilogueKind.Relu) Assert.Contains("fmax(val, 0.0f)", msl);
        if (epilogue == FusedEpilogueKind.Gelu) Assert.Contains("tanh(0.7978845608f", msl);
        if (epilogue == FusedEpilogueKind.Silu) Assert.Contains("exp(-val)", msl);
    }

    [Theory]
    [InlineData(ResidualLayerNormMode.PostNormAdd)]
    [InlineData(ResidualLayerNormMode.PreNormAdd)]
    public void MslEmitter_EmitsSimdSumFusedResidualLayerNorm(ResidualLayerNormMode mode)
    {
        string msl = MslEmitter.EmitFusedResidualLayerNorm("res_ln_kernel", mode, epsilon: 1e-5f);

        Assert.Contains("#include <metal_simdgroup>", msl);
        Assert.Contains("kernel void res_ln_kernel(", msl);
        Assert.Contains("simd_sum(", msl);
        Assert.Contains("rsqrt(", msl);
        Assert.Contains("threadgroup_barrier(mem_flags::mem_threadgroup);", msl);
        Assert.Contains("gamma", msl);
        Assert.Contains("beta", msl);
    }

    [Fact]
    public void GraphCompiler_TransformerBlock_LowersToPtxSpirvAndMsl_WithNumericalEquivalence()
    {
        // Full Transformer MLP + Residual LayerNorm + Elementwise post-chain
        var b = new IrGraphBuilder("transformer_ffn_block");
        IrValue x = b.Input("x", IrShape.Matrix(4, 8));
        IrValue w1 = b.Input("w1", IrShape.Matrix(8, 16));
        IrValue b1 = b.Input("b1", IrShape.Vector(16));
        IrValue w2 = b.Input("w2", IrShape.Matrix(16, 8));
        IrValue b2 = b.Input("b2", IrShape.Vector(8));
        IrValue gamma = b.Input("gamma", IrShape.Vector(8));
        IrValue beta = b.Input("beta", IrShape.Vector(8));
        IrValue dead = b.Mul(x, b.Constant(42.0f, "dead_const")); // dead branch for DCE
        _ = b.Tanh(dead);

        // MatMul + Bias + GELU -> FusedGemmEpilogue(Gelu)
        IrValue hidden = b.Gelu(b.Add(b.MatMul(x, w1), b1));
        // MatMul + Bias -> FusedGemmEpilogue(None)
        IrValue proj = b.Add(b.MatMul(hidden, w2), b2);
        // LayerNorm + ResidualAdd -> FusedResidualLayerNorm
        IrValue resLn = b.Add(b.LayerNorm(proj, gamma, beta, axis: -1, epsilon: 1e-5f), x);
        // Elementwise tail -> FusedElementwiseChain
        IrValue scaled = b.Mul(resLn, b.Constant(0.5f, "half"));
        IrValue shifted = b.Add(scaled, b.Constant(0.1f, "shift"));
        IrValue finalOut = b.Silu(shifted);

        IrGraph graph = b.Build(finalOut);
        CompiledGraphPlan plan = GraphCompiler.Compile(graph);

        Assert.Equal(2, plan.Telemetry.GemmEpilogueFusions);
        Assert.Equal(1, plan.Telemetry.ResidualLayerNormFusions);
        Assert.Equal(1, plan.Telemetry.ElementwiseChainFusions);
        Assert.True(plan.Telemetry.DeadNodesRemoved >= 2);
        Assert.True(plan.MemoryPlan.VerifyNoAliasing());
        Assert.Equal(4, plan.Steps.Count); // FusedGemm(Gelu), FusedGemm(None), FusedResLN, FusedElemChain

        // Verify all 3 backends across every compiled step
        for (int i = 0; i < plan.Steps.Count; i++)
        {
            ComputeKernel kernel = plan.Steps[i].Kernel;
            Assert.NotNull(kernel.PtxAssembly);
            Assert.Contains(".version 8.0", kernel.PtxAssembly);
            Assert.Contains(".visible .entry", kernel.PtxAssembly);
            Assert.Contains("ret;", kernel.PtxAssembly);

            Assert.NotNull(kernel.SpirvBytecode);
            Assert.True(
                SpirvValidator.Validate(kernel.SpirvBytecode.Value.Span, out string? spirvErr),
                $"Step {i} ({kernel.Name}) failed SPIR-V validation: {spirvErr}");

            Assert.NotNull(kernel.MslSource);
            Assert.Contains("#include <metal_stdlib>", kernel.MslSource);
            Assert.Contains("kernel void ", kernel.MslSource);
        }

        Assert.Contains("simdgroup_matrix<float, 8, 8>", plan.CombinedMslLibrary);
        Assert.Contains("simd_sum(", plan.CombinedMslLibrary);

        // Verify fused vs unfused numerical equivalence
        var rng = new Random(2026);
        var inputs = new Dictionary<string, float[]>
        {
            ["x"] = RandomArray(rng, 4 * 8),
            ["w1"] = RandomArray(rng, 8 * 16),
            ["b1"] = RandomArray(rng, 16),
            ["w2"] = RandomArray(rng, 16 * 8),
            ["b2"] = RandomArray(rng, 8),
            ["gamma"] = RandomArray(rng, 8),
            ["beta"] = RandomArray(rng, 8)
        };

        bool equivalent = plan.VerifyEquivalence(inputs, tolerance: 1e-4f, out float maxAbsErr);
        Assert.True(equivalent, $"Fused vs unfused error {maxAbsErr} exceeded tolerance.");
    }

    [Fact]
    public void MslEmitter_ThrowsOnInvalidOpcodeOrEmptyName()
    {
        Assert.Throws<ArgumentException>(() =>
            MslEmitter.Emit(ReadOnlySpan<Instruction>.Empty, " "));

        Assert.Throws<NotSupportedException>(() =>
            MslEmitter.Emit(new Instruction[] { new(999, 0, 0, 0) }));
    }

    private static float[] RandomArray(Random rng, int len)
    {
        var arr = new float[len];
        for (int i = 0; i < len; i++)
        {
            arr[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        }

        return arr;
    }
}
