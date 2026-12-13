// <copyright file="HipAndMultiBackendLoweringTests.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Compute.Tests.AssemblerTests;

using System;
using System.Collections.Generic;
using Glacier.Compute.Assembler;
using Glacier.Compute.Assembler.Hip;
using Glacier.Compute.Assembler.SpirV;
using Glacier.Compute.Compiler;
using Glacier.Compute.Ir;
using Glacier.Compute.Pipeline;
using Xunit;

public class HipAndMultiBackendLoweringTests
{
    [Theory]
    [InlineData("gfx1150", HipWavefrontWidth.Wave32)]
    [InlineData("gfx1100", HipWavefrontWidth.Wave32)]
    [InlineData("gfx1200", HipWavefrontWidth.Wave32)]
    [InlineData("gfx1030", HipWavefrontWidth.Wave32)]
    [InlineData("gfx90a", HipWavefrontWidth.Wave64)]
    [InlineData("gfx942", HipWavefrontWidth.Wave64)]
    [InlineData("gfx908", HipWavefrontWidth.Wave64)]
    [InlineData("gfx950", HipWavefrontWidth.Wave64)]
    [InlineData("generic", HipWavefrontWidth.Auto)]
    public void HipEmitter_ResolveWavefrontWidth_ClassifiesRdnaAndCdnaTargets(
        string targetArch,
        HipWavefrontWidth expected)
    {
        Assert.Equal(expected, HipEmitter.ResolveWavefrontWidth(targetArch));
    }

    [Theory]
    [InlineData("gfx1150")]
    [InlineData("gfx942")]
    public void HipEmitter_EmitsWavePortableComputeShader_FromInstructionStream(string targetArch)
    {
        var instructions = new Instruction[]
        {
            new((int)ComputeOpcode.Nop, 0, 0, 0),
            new((int)ComputeOpcode.GlobalId, 0, 0, 0),
            new((int)ComputeOpcode.LocalId, 0, 0, 1),
            new((int)ComputeOpcode.LoadGlobal, 0, 0, 2),
            new((int)ComputeOpcode.LoadGlobal, 1, 0, 3),
            new((int)ComputeOpcode.LoadConstant, BitConverter.SingleToInt32Bits(1.5f), 0, 4),
            new((int)ComputeOpcode.Fma, 2, 3, 4),
            new((int)ComputeOpcode.Add, 4, 2, 5),
            new((int)ComputeOpcode.Sub, 5, 3, 5),
            new((int)ComputeOpcode.Mul, 5, 4, 5),
            new((int)ComputeOpcode.Div, 5, 4, 5),
            new((int)ComputeOpcode.Neg, 5, 0, 5),
            new((int)ComputeOpcode.Abs, 5, 0, 5),
            new((int)ComputeOpcode.Min, 5, 4, 5),
            new((int)ComputeOpcode.Max, 5, 2, 5),
            new((int)ComputeOpcode.Sqrt, 5, 0, 5),
            new((int)ComputeOpcode.Rsqrt, 5, 0, 5),
            new((int)ComputeOpcode.Exp, 5, 0, 5),
            new((int)ComputeOpcode.Log, 5, 0, 5),
            new((int)ComputeOpcode.Tanh, 5, 0, 5),
            new((int)ComputeOpcode.StoreShared, 5, 1, 0),
            new((int)ComputeOpcode.BarrierSync, 0, 0, 0),
            new((int)ComputeOpcode.LoadShared, 0, 1, 6),
            new((int)ComputeOpcode.ShflSyncBfly, 6, 0, 7),
            new((int)ComputeOpcode.AtomicAdd, 7, 0, 8),
            new((int)ComputeOpcode.StoreGlobal, 8, 0, 0),
            new((int)ComputeOpcode.Return, 0, 0, 0)
        };

        string hip = HipEmitter.Emit(instructions, "glacier_hip_fused_test", targetArch);

        Assert.Contains("#include <hip/hip_runtime.h>", hip);
        Assert.Contains("__AMDGCN_WAVEFRONT_SIZE", hip);
        Assert.Contains("warpSize", hip);
        Assert.Contains($"Target Arch: {targetArch}", hip);
        Assert.Contains("extern \"C\" __global__ void glacier_hip_fused_test(", hip);
        Assert.Contains("__shared__ float smem_workspace[1024];", hip);
        Assert.Contains("__syncthreads();", hip);
        Assert.Contains("__shfl_xor(", hip);
        Assert.Contains("atomicAdd(&param_output[", hip);
        Assert.Contains("fmaf(", hip);
        Assert.Contains("tanhf(", hip);
        Assert.Contains("rsqrtf(", hip);

        var builder = new ShaderBytecodeBuilder();
        string viaBuilder = builder.BuildHip(instructions, "via_builder_hip", targetArch);
        Assert.Contains("extern \"C\" __global__ void via_builder_hip(", viaBuilder);
    }

    [Theory]
    [InlineData(FusedEpilogueKind.None, IrDataType.Float32, "gfx1150")]
    [InlineData(FusedEpilogueKind.Relu, IrDataType.Float32, "gfx942")]
    [InlineData(FusedEpilogueKind.Gelu, IrDataType.Float16, "gfx1150")]
    [InlineData(FusedEpilogueKind.Silu, IrDataType.BFloat16, "gfx942")]
    public void HipEmitter_EmitsFusedGemmEpilogue_AcrossDataTypesAndArchs(
        FusedEpilogueKind epilogue,
        IrDataType dtype,
        string targetArch)
    {
        string hip = HipEmitter.EmitFusedGemmEpilogue(
            "hip_gemm_kernel",
            epilogue,
            hasBias: true,
            dataType: dtype,
            targetArch: targetArch);

        Assert.Contains("extern \"C\" __global__ __launch_bounds__(256) void hip_gemm_kernel(", hip);
        Assert.Contains($"__shared__ {dtype.ToHipTypeName()} As[", hip);
        Assert.Contains($"__shared__ {dtype.ToHipTypeName()} Bs[", hip);
        Assert.Contains("fmaf(", hip);
        Assert.Contains("__syncthreads();", hip);

        if (dtype == IrDataType.Float16) Assert.Contains("#include <hip/hip_fp16.h>", hip);
        if (dtype == IrDataType.BFloat16) Assert.Contains("#include <hip/hip_bf16.h>", hip);
        if (epilogue == FusedEpilogueKind.Relu) Assert.Contains("fmaxf(val, 0.0f)", hip);
        if (epilogue == FusedEpilogueKind.Gelu) Assert.Contains("tanhf(0.7978845608f", hip);
        if (epilogue == FusedEpilogueKind.Silu) Assert.Contains("expf(-val)", hip);
    }

    [Theory]
    [InlineData(ResidualLayerNormMode.PostNormAdd, "gfx1150")]
    [InlineData(ResidualLayerNormMode.PreNormAdd, "gfx1100")]
    [InlineData(ResidualLayerNormMode.PostNormAdd, "gfx1200")]
    [InlineData(ResidualLayerNormMode.PreNormAdd, "gfx90a")]
    [InlineData(ResidualLayerNormMode.PostNormAdd, "gfx942")]
    public void HipEmitter_EmitsWaveParameterizedResidualLayerNorm(
        ResidualLayerNormMode mode,
        string targetArch)
    {
        string hip = HipEmitter.EmitFusedResidualLayerNorm(
            "hip_res_ln_kernel",
            mode,
            epsilon: 1e-5f,
            hasGamma: true,
            hasBeta: true,
            dataType: IrDataType.Float32,
            targetArch: targetArch);

        Assert.Contains("__AMDGCN_WAVEFRONT_SIZE", hip);
        Assert.Contains("warpSize", hip);
        Assert.Contains("glacier_wave_reduce_sum(", hip);
        Assert.Contains("__shfl_xor(val, offset, static_cast<int>(w))", hip);
        Assert.DoesNotContain("__shfl_xor(val, offset, 32)", hip);
        Assert.Contains("extern \"C\" __global__ void hip_res_ln_kernel(", hip);
        Assert.Contains("rsqrtf(", hip);
        Assert.Contains("gamma", hip);
        Assert.Contains("beta", hip);
    }

    [Theory]
    [InlineData("gfx1150")]
    [InlineData("gfx942")]
    public void GraphCompiler_TransformerBlock_LowersToPtxSpirvMslAndHip_WithEquivalence(string hipArch)
    {
        var b = new IrGraphBuilder("transformer_ffn_hip_block");
        IrValue x = b.Input("x", IrShape.Matrix(4, 8));
        IrValue w1 = b.Input("w1", IrShape.Matrix(8, 16));
        IrValue b1 = b.Input("b1", IrShape.Vector(16));
        IrValue w2 = b.Input("w2", IrShape.Matrix(16, 8));
        IrValue b2 = b.Input("b2", IrShape.Vector(8));
        IrValue gamma = b.Input("gamma", IrShape.Vector(8));
        IrValue beta = b.Input("beta", IrShape.Vector(8));

        IrValue hidden = b.Gelu(b.Add(b.MatMul(x, w1), b1));
        IrValue proj = b.Add(b.MatMul(hidden, w2), b2);
        IrValue resLn = b.Add(b.LayerNorm(proj, gamma, beta, axis: -1, epsilon: 1e-5f), x);
        IrValue scaled = b.Mul(resLn, b.Constant(0.5f, "half"));
        IrValue shifted = b.Add(scaled, b.Constant(0.1f, "shift"));
        IrValue finalOut = b.Silu(shifted);

        IrGraph graph = b.Build(finalOut);
        var options = new GraphCompileOptions { HipTargetArch = hipArch };
        CompiledGraphPlan plan = GraphCompiler.Compile(graph, options);

        Assert.Equal(4, plan.Steps.Count);
        for (int i = 0; i < plan.Steps.Count; i++)
        {
            ComputeKernel kernel = plan.Steps[i].Kernel;
            Assert.NotNull(kernel.PtxAssembly);
            Assert.NotNull(kernel.SpirvBytecode);
            Assert.True(SpirvValidator.Validate(kernel.SpirvBytecode.Value.Span, out string? err), err);
            Assert.NotNull(kernel.MslSource);
            Assert.NotNull(kernel.HipSource);
            Assert.Contains("#include <hip/hip_runtime.h>", kernel.HipSource);
            Assert.Contains("extern \"C\" __global__", kernel.HipSource);
            Assert.Contains(kernel.Name, kernel.HipSource);
        }

        Assert.Contains("glacier_wave_reduce_sum(", plan.CombinedHipLibrary);
        Assert.Contains($"Target Arch: {hipArch}", plan.CombinedHipLibrary);

        // Opt-out flag check
        CompiledGraphPlan noHipPlan = GraphCompiler.Compile(graph, new GraphCompileOptions { EmitHip = false });
        Assert.Equal(string.Empty, noHipPlan.CombinedHipLibrary);
        Assert.All(noHipPlan.Steps, step => Assert.Null(step.Kernel.HipSource));

        // Numerical equivalence between unfused and fused reference evaluation
        var rng = new Random(1150);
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

        bool eq = plan.VerifyEquivalence(inputs, tolerance: 1e-4f, out float maxAbsErr);
        Assert.True(eq, $"Fused vs unfused error {maxAbsErr} exceeded tolerance.");
    }

    [Fact]
    public void HipEmitter_ThrowsOnInvalidArgumentsOrOpcodes()
    {
        Assert.Throws<ArgumentException>(() =>
            HipEmitter.Emit(ReadOnlySpan<Instruction>.Empty, " "));

        Assert.Throws<ArgumentException>(() =>
            HipEmitter.Emit(ReadOnlySpan<Instruction>.Empty, "valid_k", " "));

        Assert.Throws<ArgumentOutOfRangeException>(() =>
            HipEmitter.Emit(ReadOnlySpan<Instruction>.Empty, "valid_k", "gfx1150", threadsPerBlockX: 0));

        Assert.Throws<NotSupportedException>(() =>
            HipEmitter.Emit(new Instruction[] { new(999, 0, 0, 0) }));

        Assert.Throws<ArgumentException>(() =>
            HipEmitter.EmitFusedElementwiseChain("empty_chain", 1, Array.Empty<FusedElementwiseStep>()));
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
