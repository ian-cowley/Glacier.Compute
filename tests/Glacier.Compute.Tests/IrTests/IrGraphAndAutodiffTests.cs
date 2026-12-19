// <copyright file="IrGraphAndAutodiffTests.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Compute.Tests.IrTests;

using System;
using System.Collections.Generic;
using Glacier.Compute.Compiler;
using Glacier.Compute.Ir;
using Xunit;

public class IrGraphAndAutodiffTests
{
    [Fact]
    public void IrShape_BroadcastingAndMetadata_WorkCorrectly()
    {
        var a = IrShape.Of(2, 1, 4);
        var b = IrShape.Of(3, 4);
        IrShape bc = IrShape.Broadcast(a, b);

        Assert.Equal(IrShape.Of(2, 3, 4), bc);
        Assert.Equal(24, bc.ElementCount);
        Assert.Equal(96UL, bc.ByteSize(IrDataType.Float32));
        Assert.Equal(48UL, bc.ByteSize(IrDataType.Float16));
        Assert.Equal(2, bc.NormalizeAxis(-1));
        Assert.Throws<InvalidOperationException>(() => IrShape.Broadcast(IrShape.Of(2, 3), IrShape.Of(2, 4)));
    }

    [Fact]
    public void IrGraphBuilder_AndClone_PreserveTopologicalSsaInvariants()
    {
        var b = new IrGraphBuilder("mlp_block");
        IrValue x = b.Input("x", IrShape.Matrix(2, 4));
        IrValue w = b.Input("w", IrShape.Matrix(4, 3));
        IrValue bias = b.Input("bias", IrShape.Vector(3));
        IrValue mm = b.MatMul(x, w);
        IrValue biased = b.Add(mm, bias);
        IrValue act = b.Gelu(biased);
        IrGraph graph = b.Build(act);

        graph.Validate();
        Assert.Equal(3, graph.Inputs.Count);
        Assert.Single(graph.Outputs);
        Assert.Equal(IrShape.Matrix(2, 3), graph.Outputs[0].Shape);
        Assert.Contains("MatMul", graph.ToDebugString());

        IrGraph cloned = graph.Clone("mlp_clone");
        cloned.Validate();
        Assert.Equal(graph.Nodes.Count, cloned.Nodes.Count);

        var inputs = new Dictionary<string, float[]>
        {
            ["x"] = new float[] { 0.5f, -0.3f, 1.2f, 0.7f, -1.0f, 0.4f, 0.2f, 0.9f },
            ["w"] = new float[] { 0.1f, -0.2f, 0.3f, 0.4f, 0.5f, -0.1f, -0.3f, 0.2f, 0.6f, 0.1f, -0.4f, 0.5f },
            ["bias"] = new float[] { 0.1f, -0.2f, 0.05f }
        };

        float[] origOut = IrReferenceEvaluator.Evaluate(graph, inputs).PrimaryOutput;
        float[] cloneOut = IrReferenceEvaluator.Evaluate(cloned, inputs).PrimaryOutput;
        for (int i = 0; i < origOut.Length; i++)
        {
            Assert.Equal(origOut[i], cloneOut[i], 6);
        }
    }

    [Fact]
    public void IrAutodiff_MlpWithBiasAndGelu_MatchesFiniteDifferences()
    {
        var b = new IrGraphBuilder("mlp_loss");
        IrValue x = b.Input("x", IrShape.Matrix(2, 3));
        IrValue w = b.Input("w", IrShape.Matrix(3, 2));
        IrValue bias = b.Input("bias", IrShape.Vector(2));
        IrValue scale = b.Constant(0.5f, "scale");

        IrValue h = b.Gelu(b.Add(b.MatMul(x, w), bias));
        IrValue sq = b.Mul(h, h);
        IrValue loss = b.Mul(scale, b.Sum(b.Sum(sq, axis: 1), axis: 0));
        IrGraph fwd = b.Build(loss);

        IrAutodiffResult ad = IrAutodiff.Differentiate(fwd, loss, new[] { x, w, bias });
        ad.BackwardGraph.Validate();

        var inputs = new Dictionary<string, float[]>
        {
            ["x"] = new float[] { 0.4f, -0.7f, 1.1f, -0.2f, 0.8f, 0.5f },
            ["w"] = new float[] { 0.3f, -0.5f, 0.2f, 0.7f, -0.4f, 0.6f },
            ["bias"] = new float[] { 0.15f, -0.25f }
        };

        IrEvaluationResult bwRes = IrReferenceEvaluator.Evaluate(ad.BackwardGraph, inputs);
        VerifyFiniteDiff(fwd, inputs, "x", bwRes.GetOutput("grad_x"), eps: 1e-3f, tol: 2e-3f);
        VerifyFiniteDiff(fwd, inputs, "w", bwRes.GetOutput("grad_w"), eps: 1e-3f, tol: 2e-3f);
        VerifyFiniteDiff(fwd, inputs, "bias", bwRes.GetOutput("grad_bias"), eps: 1e-3f, tol: 2e-3f);

        // Also ensure the generated backward SSA graph compiles cleanly through GraphCompiler.
        // Disable MSL/HIP emission here because Sum reduction is not implemented in those emitters (they throw NotSupportedException rather than emitting a bogus copy kernel).
        CompiledGraphPlan compiledBw = GraphCompiler.Compile(ad.BackwardGraph, new GraphCompileOptions { EmitMsl = false, EmitHip = false });
        Assert.True(compiledBw.MemoryPlan.VerifyNoAliasing());
        Assert.NotEmpty(compiledBw.Steps);
    }

    [Fact]
    public void IrAutodiff_LayerNormSoftmaxAndActivations_MatchFiniteDifferences()
    {
        var b = new IrGraphBuilder("norm_softmax");
        IrValue x = b.Input("x", IrShape.Matrix(2, 4));
        IrValue gamma = b.Input("gamma", IrShape.Vector(4));
        IrValue beta = b.Input("beta", IrShape.Vector(4));
        IrValue weights = b.Input("weights", IrShape.Matrix(2, 4));

        IrValue ln = b.LayerNorm(x, gamma, beta, axis: -1, epsilon: 1e-5f);
        IrValue act = b.Silu(ln);
        IrValue probs = b.Softmax(act, axis: -1);
        IrValue weighted = b.Mul(probs, weights);
        IrValue loss = b.Sum(b.Sum(weighted, axis: 1), axis: 0);
        IrGraph fwd = b.Build(loss);

        IrAutodiffResult ad = IrAutodiff.Differentiate(fwd, loss, new[] { x, gamma, beta });
        var inputs = new Dictionary<string, float[]>
        {
            ["x"] = new float[] { 1.2f, -0.4f, 0.8f, 0.1f, -0.9f, 0.6f, 1.5f, -0.2f },
            ["gamma"] = new float[] { 1.1f, 0.9f, 1.2f, 0.8f },
            ["beta"] = new float[] { 0.05f, -0.1f, 0.2f, 0.0f },
            ["weights"] = new float[] { 0.4f, -0.3f, 0.7f, 0.1f, -0.5f, 0.8f, 0.2f, -0.6f }
        };

        IrEvaluationResult bwRes = IrReferenceEvaluator.Evaluate(ad.BackwardGraph, inputs);
        VerifyFiniteDiff(fwd, inputs, "x", bwRes.GetOutput("grad_x"), eps: 1e-3f, tol: 3e-3f);
        VerifyFiniteDiff(fwd, inputs, "gamma", bwRes.GetOutput("grad_gamma"), eps: 1e-3f, tol: 3e-3f);
        VerifyFiniteDiff(fwd, inputs, "beta", bwRes.GetOutput("grad_beta"), eps: 1e-3f, tol: 3e-3f);
    }

    [Fact]
    public void IrAutodiff_ElementaryOps_ReluSigmoidTanhDivPow_MatchFiniteDifferences()
    {
        var b = new IrGraphBuilder("elementary");
        IrValue x = b.Input("x", IrShape.Vector(4));
        IrValue y = b.Input("y", IrShape.Vector(4));

        IrValue r = b.Relu(x);
        IrValue s = b.Sigmoid(y);
        IrValue t = b.Tanh(b.Div(r, b.Add(s, b.Constant(1.0f))));
        IrValue p = b.Pow(b.Add(b.Abs(x), b.Constant(1.5f)), b.Constant(2.0f));
        IrValue loss = b.Sum(b.Add(t, p), axis: 0);
        IrGraph fwd = b.Build(loss);

        IrAutodiffResult ad = IrAutodiff.Differentiate(fwd, loss, new[] { x, y });
        var inputs = new Dictionary<string, float[]>
        {
            ["x"] = new float[] { 0.8f, -0.6f, 1.4f, 0.3f },
            ["y"] = new float[] { -0.5f, 0.7f, 1.1f, -1.2f }
        };

        IrEvaluationResult bwRes = IrReferenceEvaluator.Evaluate(ad.BackwardGraph, inputs);
        VerifyFiniteDiff(fwd, inputs, "x", bwRes.GetOutput("grad_x"), eps: 1e-3f, tol: 4e-3f);
        VerifyFiniteDiff(fwd, inputs, "y", bwRes.GetOutput("grad_y"), eps: 1e-3f, tol: 4e-3f);
    }

    private static void VerifyFiniteDiff(
        IrGraph fwd,
        Dictionary<string, float[]> baseInputs,
        string paramName,
        float[] analyticGrad,
        float eps,
        float tol)
    {
        float[] orig = baseInputs[paramName];
        Assert.Equal(orig.Length, analyticGrad.Length);

        var perturbed = new float[orig.Length];
        Array.Copy(orig, perturbed, orig.Length);
        var evalInputs = new Dictionary<string, float[]>(baseInputs)
        {
            [paramName] = perturbed
        };

        for (int i = 0; i < orig.Length; i++)
        {
            float saved = orig[i];
            perturbed[i] = saved + eps;
            float fPlus = IrReferenceEvaluator.Evaluate(fwd, evalInputs).PrimaryOutput[0];

            perturbed[i] = saved - eps;
            float fMinus = IrReferenceEvaluator.Evaluate(fwd, evalInputs).PrimaryOutput[0];

            perturbed[i] = saved;
            float numericGrad = (fPlus - fMinus) / (2.0f * eps);
            Assert.True(
                MathF.Abs(analyticGrad[i] - numericGrad) <= tol,
                $"Grad mismatch for {paramName}[{i}]: analytic={analyticGrad[i]}, numeric={numericGrad}");
        }
    }
}
