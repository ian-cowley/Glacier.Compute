// <copyright file="OptimizationPassesTests.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Compute.Tests.CompilerTests;

using System;
using System.Collections.Generic;
using System.Linq;
using Glacier.Compute.Compiler;
using Glacier.Compute.Ir;
using Xunit;

public class OptimizationPassesTests
{
    [Fact]
    public void ConstantFoldingPass_FoldsConstantSubgraphsAndAlgebraicIdentities()
    {
        var b = new IrGraphBuilder("cf_test");
        IrValue x = b.Input("x", IrShape.Vector(4));
        IrValue c1 = b.Constant(new float[] { 2f, 3f, 4f, 5f }, IrShape.Vector(4), "c1");
        IrValue c2 = b.Constant(new float[] { 10f, 10f, 10f, 10f }, IrShape.Vector(4), "c2");
        IrValue zero = b.ConstantFilled(0f, IrShape.Vector(4), "zero");
        IrValue one = b.ConstantFilled(1f, IrShape.Vector(4), "one");

        // Pure constant expression: (c1 + c2) * 2
        IrValue constSum = b.Add(c1, c2);
        IrValue constScaled = b.Mul(constSum, b.Constant(2f, "two"));

        // Algebraic identities around x: Neg(Neg(x)) + 0 -> x, * 1 -> x
        IrValue idX = b.Div(b.Mul(b.Add(b.Neg(b.Neg(x)), zero), one), one);
        IrValue result = b.Add(idX, constScaled);
        IrGraph orig = b.Build(result);

        var cf = new ConstantFoldingPass();
        IrGraph folded = cf.Run(orig);

        Assert.True(cf.LastFoldedCount >= 4);
        Assert.True(folded.Nodes.Count < orig.Nodes.Count);
        Assert.DoesNotContain(folded.Nodes, n => n.OpCode == IrOpCode.Neg || n.OpCode == IrOpCode.Div);

        var inputs = new Dictionary<string, float[]>
        {
            ["x"] = new float[] { 1f, -2f, 3f, 4f }
        };

        float[] expected = IrReferenceEvaluator.Evaluate(orig, inputs).PrimaryOutput;
        float[] actual = IrReferenceEvaluator.Evaluate(folded, inputs).PrimaryOutput;
        Assert.Equal(expected, actual);
    }

    [Fact]
    public void DeadCodeEliminationPass_RemovesUnreachableBranchesAndUnusedConstants()
    {
        var b = new IrGraphBuilder("dce_test");
        IrValue x = b.Input("x", IrShape.Vector(4));
        IrValue unusedConst = b.Constant(99.0f, "unused_c");
        IrValue dead1 = b.Mul(x, unusedConst);
        IrValue dead2 = b.Tanh(dead1);
        _ = b.Add(dead2, dead1);

        IrValue live = b.Relu(x);
        IrGraph orig = b.Build(live);

        var dce = new DeadCodeEliminationPass();
        IrGraph pruned = dce.Run(orig);

        Assert.Equal(4, dce.LastRemovedCount); // unusedConst + 3 dead compute nodes
        Assert.Equal(2, pruned.Nodes.Count);   // Input + Relu
        Assert.Equal(IrOpCode.Relu, pruned.Nodes[1].OpCode);
    }

    [Theory]
    [InlineData(FusedEpilogueKind.Relu)]
    [InlineData(FusedEpilogueKind.Gelu)]
    [InlineData(FusedEpilogueKind.Silu)]
    public void OperatorFusionPass_FusesMatMulBiasActivation_IntoFusedGemmEpilogue(FusedEpilogueKind epilogue)
    {
        var b = new IrGraphBuilder($"gemm_{epilogue}");
        IrValue a = b.Input("A", IrShape.Matrix(4, 6));
        IrValue w = b.Input("W", IrShape.Matrix(6, 5));
        IrValue bias = b.Input("Bias", IrShape.Vector(5));

        IrValue mm = b.MatMul(a, w);
        IrValue biased = b.Add(mm, bias);
        IrValue activated = epilogue switch
        {
            FusedEpilogueKind.Relu => b.Relu(biased),
            FusedEpilogueKind.Gelu => b.Gelu(biased),
            FusedEpilogueKind.Silu => b.Silu(biased),
            _ => throw new ArgumentOutOfRangeException(nameof(epilogue))
        };

        IrGraph orig = b.Build(activated);
        var fusion = new OperatorFusionPass();
        IrGraph fused = fusion.Run(orig);

        Assert.Equal(1, fusion.LastGemmFusions);
        IrNode fusedNode = Assert.Single(fused.Nodes, n => n.OpCode == IrOpCode.FusedGemmEpilogue);
        Assert.Equal(epilogue, fusedNode.Epilogue);
        Assert.Equal(3, fusedNode.Inputs.Count);
        Assert.Equal(4, fused.Nodes.Count); // 3 inputs + 1 FusedGemmEpilogue

        var inputs = CreateSampleGemmInputs(4, 6, 5);
        float[] expected = IrReferenceEvaluator.Evaluate(orig, inputs).PrimaryOutput;
        float[] actual = IrReferenceEvaluator.Evaluate(fused, inputs).PrimaryOutput;
        AssertClose(expected, actual, 1e-5f);
    }

    [Theory]
    [InlineData(ResidualLayerNormMode.PostNormAdd)]
    [InlineData(ResidualLayerNormMode.PreNormAdd)]
    public void OperatorFusionPass_FusesLayerNormAndResidualAdd_InBothOrders(ResidualLayerNormMode mode)
    {
        var b = new IrGraphBuilder($"res_ln_{mode}");
        IrValue x = b.Input("x", IrShape.Matrix(3, 8));
        IrValue res = b.Input("residual", IrShape.Matrix(3, 8));
        IrValue gamma = b.Input("gamma", IrShape.Vector(8));
        IrValue beta = b.Input("beta", IrShape.Vector(8));

        IrValue output = mode == ResidualLayerNormMode.PostNormAdd
            ? b.Add(b.LayerNorm(x, gamma, beta, axis: -1), res)
            : b.LayerNorm(b.Add(x, res), gamma, beta, axis: -1);

        IrGraph orig = b.Build(output);
        var fusion = new OperatorFusionPass();
        IrGraph fused = fusion.Run(orig);

        Assert.Equal(1, fusion.LastResidualLayerNormFusions);
        IrNode fusedNode = Assert.Single(fused.Nodes, n => n.OpCode == IrOpCode.FusedResidualLayerNorm);
        Assert.Equal(mode, fusedNode.ResidualMode);
        Assert.Equal(4, fusedNode.Inputs.Count);
        Assert.Equal(5, fused.Nodes.Count); // 4 inputs + 1 FusedResidualLayerNorm

        var rng = new Random(42);
        var inputs = new Dictionary<string, float[]>
        {
            ["x"] = RandomArray(rng, 24),
            ["residual"] = RandomArray(rng, 24),
            ["gamma"] = RandomArray(rng, 8),
            ["beta"] = RandomArray(rng, 8)
        };

        float[] expected = IrReferenceEvaluator.Evaluate(orig, inputs).PrimaryOutput;
        float[] actual = IrReferenceEvaluator.Evaluate(fused, inputs).PrimaryOutput;
        AssertClose(expected, actual, 1e-5f);
    }

    [Fact]
    public void OperatorFusionPass_FusesElementwiseDiamondChains_WithoutCycles()
    {
        var b = new IrGraphBuilder("elem_diamond");
        IrValue x = b.Input("x", IrShape.Vector(16));
        IrValue y = b.Input("y", IrShape.Vector(16));
        IrValue two = b.Constant(2.0f, "two");

        IrValue sum = b.Add(x, y);
        IrValue sq = b.Mul(sum, sum);
        IrValue scaled = b.Mul(sq, two);
        IrValue act = b.Tanh(scaled);
        IrValue combined = b.Add(act, sum); // diamond reuse of 'sum' inside the same chain!
        IrValue finalOut = b.Silu(combined);

        IrGraph orig = b.Build(finalOut);
        var fusion = new OperatorFusionPass();
        IrGraph fused = fusion.Run(orig);

        Assert.Equal(1, fusion.LastElementwiseChainFusions);
        IrNode chainNode = Assert.Single(fused.Nodes, n => n.OpCode == IrOpCode.FusedElementwiseChain);
        Assert.Equal(6, chainNode.FusedChainSteps.Length);
        Assert.Equal(3, fused.Nodes.Count); // 2 inputs + 1 FusedElementwiseChain (inline scalar 'two' pruned by DCE!)

        var rng = new Random(123);
        var inputs = new Dictionary<string, float[]>
        {
            ["x"] = RandomArray(rng, 16),
            ["y"] = RandomArray(rng, 16)
        };

        float[] expected = IrReferenceEvaluator.Evaluate(orig, inputs).PrimaryOutput;
        float[] actual = IrReferenceEvaluator.Evaluate(fused, inputs).PrimaryOutput;
        AssertClose(expected, actual, 1e-5f);
    }

    private static Dictionary<string, float[]> CreateSampleGemmInputs(int m, int k, int n)
    {
        var rng = new Random(7);
        return new Dictionary<string, float[]>
        {
            ["A"] = RandomArray(rng, m * k),
            ["W"] = RandomArray(rng, k * n),
            ["Bias"] = RandomArray(rng, n)
        };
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

    private static void AssertClose(float[] expected, float[] actual, float tol)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(
                MathF.Abs(expected[i] - actual[i]) <= tol,
                $"Mismatch at index {i}: expected={expected[i]}, actual={actual[i]}");
        }
    }
}
