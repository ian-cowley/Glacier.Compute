// <copyright file="IrAutodiff.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Compute.Ir;

using System;
using System.Collections.Generic;

/// <summary>
/// Result of reverse-mode SSA IR differentiation via <see cref="IrAutodiff"/>.
/// </summary>
public sealed class IrAutodiffResult
{
    /// <summary>Gets the generated self-contained backward SSA <see cref="IrGraph"/>.</summary>
    public IrGraph BackwardGraph { get; }

    /// <summary>Gets the mapping from forward input <see cref="IrValue.Id"/> to its gradient <see cref="IrValue"/> in <see cref="BackwardGraph"/>.</summary>
    public IReadOnlyDictionary<int, IrValue> InputGradients { get; }

    /// <summary>Gets the forward target output cloned into <see cref="BackwardGraph"/>, if included.</summary>
    public IrValue? ForwardTargetValue { get; }

    internal IrAutodiffResult(
        IrGraph backwardGraph,
        IReadOnlyDictionary<int, IrValue> inputGradients,
        IrValue? forwardTargetValue)
    {
        BackwardGraph = backwardGraph;
        InputGradients = inputGradients;
        ForwardTargetValue = forwardTargetValue;
    }

    /// <summary>Looks up the gradient <see cref="IrValue"/> corresponding to a forward input value.</summary>
    public IrValue GetGradient(IrValue forwardInput) => InputGradients[forwardInput.Id];
}

/// <summary>
/// Forward-to-backward reverse-mode automatic differentiation over SSA <see cref="IrGraph"/> instances.
/// Emits pure SSA IR operations for the backward pass so gradient graphs can be optimized, fused, planned,
/// and compiled across PTX, SPIR-V, and Metal 3.1 backends.
/// </summary>
public static class IrAutodiff
{
    private const float GeluSqrt2OverPi = 0.7978845608028654f;
    private const float GeluCoeff = 0.044715f;

    /// <summary>
    /// Generates a self-contained reverse-mode differentiation <see cref="IrGraph"/> computing
    /// <c>d(targetOutput) / d(wrtInputs)</c>.
    /// </summary>
    /// <param name="forwardGraph">The forward SSA IR graph.</param>
    /// <param name="targetOutput">The scalar (or tensor) forward value to differentiate (defaults to <c>forwardGraph.Outputs[0]</c>).</param>
    /// <param name="wrtInputs">Optional subset of forward inputs to differentiate with respect to (defaults to all graph inputs).</param>
    /// <param name="includeForwardOutput">If true, includes the replayed forward target output as the first graph output before gradients.</param>
    /// <returns>An <see cref="IrAutodiffResult"/> containing the backward graph and input gradient mapping.</returns>
    public static IrAutodiffResult Differentiate(
        IrGraph forwardGraph,
        IrValue? targetOutput = null,
        IReadOnlyList<IrValue>? wrtInputs = null,
        bool includeForwardOutput = false)
    {
        ArgumentNullException.ThrowIfNull(forwardGraph);

        IrValue target = targetOutput ?? forwardGraph.Outputs[0];
        if (!forwardGraph.TryGetValue(target.Id, out var registeredTarget) || !ReferenceEquals(registeredTarget, target))
        {
            throw new ArgumentException($"Target value %{target.Id} does not belong to graph '{forwardGraph.Name}'.", nameof(targetOutput));
        }

        IReadOnlyList<IrValue> targetsWrt = wrtInputs ?? forwardGraph.Inputs;
        if (targetsWrt.Count == 0)
        {
            throw new ArgumentException("At least one input tensor must be specified for differentiation.", nameof(wrtInputs));
        }

        var builder = new IrGraphBuilder($"{forwardGraph.Name}_backward");

        // 1. Replay forward graph into backward builder so forward intermediates are available
        var fwdMap = new Dictionary<int, IrValue>(forwardGraph.Values.Count);
        var forwardNodes = forwardGraph.Nodes;
        for (int i = 0; i < forwardNodes.Count; i++)
        {
            var node = forwardNodes[i];
            var mappedInputs = new IrValue[node.Inputs.Count];
            for (int j = 0; j < node.Inputs.Count; j++)
            {
                mappedInputs[j] = fwdMap[node.Inputs[j].Id];
            }

            fwdMap[node.Output.Id] = builder.EmitFromNodeTemplate(node, mappedInputs);
        }

        // 2. Seed adjoint of target output with ones
        var adjoints = new Dictionary<int, IrValue>();
        IrValue seedGrad = target.Shape.IsScalar
            ? builder.Constant(1.0f, "seed_grad", target.DataType)
            : builder.ConstantFilled(1.0f, target.Shape, "seed_grad", target.DataType);
        adjoints[target.Id] = seedGrad;

        // 3. Reverse topological sweep
        for (int i = forwardNodes.Count - 1; i >= 0; i--)
        {
            var fwdNode = forwardNodes[i];
            if (!adjoints.TryGetValue(fwdNode.Output.Id, out IrValue? dy))
            {
                continue;
            }

            EmitVjpForNode(builder, forwardGraph, fwdNode, fwdMap, dy, adjoints);
        }

        // 4. Collect gradient outputs for requested wrt inputs (zeros if unused)
        var gradMap = new Dictionary<int, IrValue>(targetsWrt.Count);
        var graphOutputs = new List<IrValue>(targetsWrt.Count + (includeForwardOutput ? 1 : 0));
        if (includeForwardOutput)
        {
            graphOutputs.Add(fwdMap[target.Id]);
        }

        for (int i = 0; i < targetsWrt.Count; i++)
        {
            var inp = targetsWrt[i];
            IrValue grad = adjoints.TryGetValue(inp.Id, out var accGrad)
                ? accGrad
                : (inp.Shape.IsScalar
                    ? builder.Constant(0.0f, $"grad_{inp.Name}", inp.DataType)
                    : builder.ConstantFilled(0.0f, inp.Shape, $"grad_{inp.Name}", inp.DataType));

            // Ensure symbolic gradient name matches input
            if (grad.Name != $"grad_{inp.Name}")
            {
                grad = builder.Identity(grad, $"grad_{inp.Name}");
            }

            gradMap[inp.Id] = grad;
            graphOutputs.Add(grad);
        }

        IrGraph backwardGraph = builder.Build(graphOutputs.ToArray());
        return new IrAutodiffResult(backwardGraph, gradMap, includeForwardOutput ? fwdMap[target.Id] : null);
    }

    private static void EmitVjpForNode(
        IrGraphBuilder b,
        IrGraph forwardGraph,
        IrNode node,
        Dictionary<int, IrValue> fwdMap,
        IrValue dy,
        Dictionary<int, IrValue> adjoints)
    {
        switch (node.OpCode)
        {
            case IrOpCode.Input:
            case IrOpCode.Constant:
                break;

            case IrOpCode.Identity:
            case IrOpCode.Cast:
                Accumulate(b, adjoints, node.Inputs[0].Id, dy);
                break;

            case IrOpCode.Neg:
                Accumulate(b, adjoints, node.Inputs[0].Id, b.Neg(dy));
                break;

            case IrOpCode.Abs:
                {
                    IrValue x = fwdMap[node.Inputs[0].Id];
                    Accumulate(b, adjoints, node.Inputs[0].Id, b.Mul(dy, b.Sign(x)));
                    break;
                }

            case IrOpCode.Exp:
                {
                    IrValue y = fwdMap[node.Output.Id];
                    Accumulate(b, adjoints, node.Inputs[0].Id, b.Mul(dy, y));
                    break;
                }

            case IrOpCode.Log:
                {
                    IrValue x = fwdMap[node.Inputs[0].Id];
                    Accumulate(b, adjoints, node.Inputs[0].Id, b.Div(dy, x));
                    break;
                }

            case IrOpCode.Sqrt:
                {
                    IrValue y = fwdMap[node.Output.Id];
                    IrValue half = b.Constant(0.5f);
                    Accumulate(b, adjoints, node.Inputs[0].Id, b.Div(b.Mul(dy, half), y));
                    break;
                }

            case IrOpCode.Rsqrt:
                {
                    IrValue y = fwdMap[node.Output.Id];
                    IrValue negHalf = b.Constant(-0.5f);
                    IrValue y3 = b.Mul(y, b.Mul(y, y));
                    Accumulate(b, adjoints, node.Inputs[0].Id, b.Mul(negHalf, b.Mul(dy, y3)));
                    break;
                }

            case IrOpCode.Tanh:
                {
                    IrValue y = fwdMap[node.Output.Id];
                    IrValue one = b.Constant(1.0f);
                    Accumulate(b, adjoints, node.Inputs[0].Id, b.Mul(dy, b.Sub(one, b.Mul(y, y))));
                    break;
                }

            case IrOpCode.Sigmoid:
                {
                    IrValue y = fwdMap[node.Output.Id];
                    IrValue one = b.Constant(1.0f);
                    Accumulate(b, adjoints, node.Inputs[0].Id, b.Mul(dy, b.Mul(y, b.Sub(one, y))));
                    break;
                }

            case IrOpCode.Relu:
                {
                    IrValue x = fwdMap[node.Inputs[0].Id];
                    Accumulate(b, adjoints, node.Inputs[0].Id, b.Mul(dy, b.Step(x)));
                    break;
                }

            case IrOpCode.Silu:
                {
                    IrValue x = fwdMap[node.Inputs[0].Id];
                    IrValue sig = b.Sigmoid(x);
                    IrValue one = b.Constant(1.0f);
                    // d(x * sig(x))/dx = sig * (1 + x * (1 - sig))
                    IrValue deriv = b.Mul(sig, b.Add(one, b.Mul(x, b.Sub(one, sig))));
                    Accumulate(b, adjoints, node.Inputs[0].Id, b.Mul(dy, deriv));
                    break;
                }

            case IrOpCode.Gelu:
                {
                    IrValue x = fwdMap[node.Inputs[0].Id];
                    IrValue half = b.Constant(0.5f);
                    IrValue one = b.Constant(1.0f);
                    IrValue k = b.Constant(GeluSqrt2OverPi);
                    IrValue c = b.Constant(GeluCoeff);
                    IrValue threeC = b.Constant(3.0f * GeluCoeff);

                    IrValue x2 = b.Mul(x, x);
                    IrValue x3 = b.Mul(x2, x);
                    IrValue u = b.Mul(k, b.Add(x, b.Mul(c, x3)));
                    IrValue t = b.Tanh(u);
                    IrValue sech2 = b.Sub(one, b.Mul(t, t));
                    IrValue duDx = b.Mul(k, b.Add(one, b.Mul(threeC, x2)));

                    IrValue term1 = b.Mul(half, b.Add(one, t));
                    IrValue term2 = b.Mul(b.Mul(half, x), b.Mul(sech2, duDx));
                    Accumulate(b, adjoints, node.Inputs[0].Id, b.Mul(dy, b.Add(term1, term2)));
                    break;
                }

            case IrOpCode.Add:
                {
                    IrValue da = ReduceToShape(b, dy, node.Inputs[0].Shape);
                    IrValue db = ReduceToShape(b, dy, node.Inputs[1].Shape);
                    Accumulate(b, adjoints, node.Inputs[0].Id, da);
                    Accumulate(b, adjoints, node.Inputs[1].Id, db);
                    break;
                }

            case IrOpCode.Sub:
                {
                    IrValue da = ReduceToShape(b, dy, node.Inputs[0].Shape);
                    IrValue db = ReduceToShape(b, b.Neg(dy), node.Inputs[1].Shape);
                    Accumulate(b, adjoints, node.Inputs[0].Id, da);
                    Accumulate(b, adjoints, node.Inputs[1].Id, db);
                    break;
                }

            case IrOpCode.Mul:
                {
                    IrValue a = fwdMap[node.Inputs[0].Id];
                    IrValue bVal = fwdMap[node.Inputs[1].Id];
                    IrValue da = ReduceToShape(b, b.Mul(dy, bVal), node.Inputs[0].Shape);
                    IrValue db = ReduceToShape(b, b.Mul(dy, a), node.Inputs[1].Shape);
                    Accumulate(b, adjoints, node.Inputs[0].Id, da);
                    Accumulate(b, adjoints, node.Inputs[1].Id, db);
                    break;
                }

            case IrOpCode.Div:
                {
                    IrValue a = fwdMap[node.Inputs[0].Id];
                    IrValue bVal = fwdMap[node.Inputs[1].Id];
                    IrValue da = ReduceToShape(b, b.Div(dy, bVal), node.Inputs[0].Shape);
                    IrValue db = ReduceToShape(b, b.Neg(b.Div(b.Mul(dy, a), b.Mul(bVal, bVal))), node.Inputs[1].Shape);
                    Accumulate(b, adjoints, node.Inputs[0].Id, da);
                    Accumulate(b, adjoints, node.Inputs[1].Id, db);
                    break;
                }

            case IrOpCode.Pow:
                {
                    IrValue a = fwdMap[node.Inputs[0].Id];
                    IrValue bVal = fwdMap[node.Inputs[1].Id];
                    IrValue y = fwdMap[node.Output.Id];
                    IrValue one = b.Constant(1.0f);
                    IrValue da = ReduceToShape(b, b.Mul(dy, b.Mul(bVal, b.Pow(a, b.Sub(bVal, one)))), node.Inputs[0].Shape);
                    Accumulate(b, adjoints, node.Inputs[0].Id, da);

                    if (forwardGraph.GetNode(node.Inputs[1].ProducerNodeId).OpCode != IrOpCode.Constant)
                    {
                        IrValue eps = b.Constant(1e-12f);
                        IrValue db = ReduceToShape(b, b.Mul(dy, b.Mul(y, b.Log(b.Max(a, eps)))), node.Inputs[1].Shape);
                        Accumulate(b, adjoints, node.Inputs[1].Id, db);
                    }

                    break;
                }

            case IrOpCode.Max:
            case IrOpCode.Min:
                {
                    IrValue a = fwdMap[node.Inputs[0].Id];
                    IrValue bVal = fwdMap[node.Inputs[1].Id];
                    IrValue diff = node.OpCode == IrOpCode.Max ? b.Sub(a, bVal) : b.Sub(bVal, a);
                    IrValue maskA = b.Step(diff);
                    IrValue maskB = b.Sub(b.Constant(1.0f), maskA);
                    Accumulate(b, adjoints, node.Inputs[0].Id, ReduceToShape(b, b.Mul(dy, maskA), node.Inputs[0].Shape));
                    Accumulate(b, adjoints, node.Inputs[1].Id, ReduceToShape(b, b.Mul(dy, maskB), node.Inputs[1].Shape));
                    break;
                }

            case IrOpCode.Sum:
                {
                    IrValue targetShapeGrad = EnsureKeepDims(b, dy, node.Inputs[0].Shape, node.Axis, node.KeepDims);
                    Accumulate(b, adjoints, node.Inputs[0].Id, b.Broadcast(targetShapeGrad, node.Inputs[0].Shape));
                    break;
                }

            case IrOpCode.Mean:
                {
                    int axisDim = node.Inputs[0].Shape[node.Axis];
                    IrValue scaled = b.Div(dy, b.Constant((float)axisDim));
                    IrValue targetShapeGrad = EnsureKeepDims(b, scaled, node.Inputs[0].Shape, node.Axis, node.KeepDims);
                    Accumulate(b, adjoints, node.Inputs[0].Id, b.Broadcast(targetShapeGrad, node.Inputs[0].Shape));
                    break;
                }

            case IrOpCode.Reshape:
            case IrOpCode.Broadcast:
                Accumulate(b, adjoints, node.Inputs[0].Id, ReduceToShape(b, dy, node.Inputs[0].Shape));
                break;

            case IrOpCode.Transpose:
                {
                    int rank = node.Permutation.Length;
                    var invPerm = new int[rank];
                    for (int idx = 0; idx < rank; idx++)
                    {
                        invPerm[node.Permutation[idx]] = idx;
                    }

                    Accumulate(b, adjoints, node.Inputs[0].Id, b.Transpose(dy, invPerm));
                    break;
                }

            case IrOpCode.Softmax:
                {
                    IrValue y = fwdMap[node.Output.Id];
                    IrValue dot = b.Sum(b.Mul(dy, y), node.Axis, keepDims: true);
                    Accumulate(b, adjoints, node.Inputs[0].Id, b.Mul(y, b.Sub(dy, dot)));
                    break;
                }

            case IrOpCode.LayerNorm:
                {
                    IrValue x = fwdMap[node.Inputs[0].Id];
                    IrValue? gamma = node.Inputs.Count > 1 ? fwdMap[node.Inputs[1].Id] : null;
                    int axis = node.Axis;

                    IrValue mean = b.Mean(x, axis, keepDims: true);
                    IrValue centered = b.Sub(x, mean);
                    IrValue variance = b.Variance(x, axis, keepDims: true);
                    IrValue invStd = b.Rsqrt(b.Add(variance, b.Constant(node.Epsilon)));
                    IrValue xHat = b.Mul(centered, invStd);

                    if (gamma is not null)
                    {
                        IrValue dGamma = ReduceToShape(b, b.Mul(dy, xHat), gamma.Shape);
                        Accumulate(b, adjoints, node.Inputs[1].Id, dGamma);
                    }

                    if (node.Inputs.Count > 2)
                    {
                        IrValue dBeta = ReduceToShape(b, dy, node.Inputs[2].Shape);
                        Accumulate(b, adjoints, node.Inputs[2].Id, dBeta);
                    }

                    IrValue dyHat = gamma is not null ? b.Mul(dy, gamma) : dy;
                    IrValue meanDyHat = b.Mean(dyHat, axis, keepDims: true);
                    IrValue meanDyHatXHat = b.Mean(b.Mul(dyHat, xHat), axis, keepDims: true);
                    IrValue dx = b.Mul(invStd, b.Sub(b.Sub(dyHat, meanDyHat), b.Mul(xHat, meanDyHatXHat)));
                    Accumulate(b, adjoints, node.Inputs[0].Id, dx);
                    break;
                }

            case IrOpCode.MatMul:
                {
                    IrValue a = fwdMap[node.Inputs[0].Id];
                    IrValue bVal = fwdMap[node.Inputs[1].Id];
                    IrValue da = b.MatMul(dy, b.Transpose(bVal));
                    IrValue db = b.MatMul(b.Transpose(a), dy);
                    Accumulate(b, adjoints, node.Inputs[0].Id, ReduceToShape(b, da, node.Inputs[0].Shape));
                    Accumulate(b, adjoints, node.Inputs[1].Id, ReduceToShape(b, db, node.Inputs[1].Shape));
                    break;
                }

            default:
                throw new NotSupportedException($"IrAutodiff does not yet support opcode '{node.OpCode}'.");
        }
    }

    private static IrValue EnsureKeepDims(IrGraphBuilder b, IrValue grad, IrShape origShape, int axis, bool keepDims)
    {
        if (keepDims)
        {
            return grad;
        }

        int[] dims = origShape.ToArray();
        dims[axis] = 1;
        return b.Reshape(grad, new IrShape(dims));
    }

    private static IrValue ReduceToShape(IrGraphBuilder b, IrValue grad, IrShape targetShape)
    {
        if (grad.Shape == targetShape)
        {
            return grad;
        }

        IrValue cur = grad;
        while (cur.Shape.Rank > targetShape.Rank)
        {
            cur = b.Sum(cur, axis: 0, keepDims: false);
        }

        for (int axis = 0; axis < targetShape.Rank; axis++)
        {
            if (targetShape[axis] == 1 && cur.Shape[axis] > 1)
            {
                cur = b.Sum(cur, axis: axis, keepDims: true);
            }
        }

        return cur.Shape == targetShape ? cur : b.Reshape(cur, targetShape);
    }

    private static void Accumulate(IrGraphBuilder b, Dictionary<int, IrValue> adjoints, int fwdValueId, IrValue gradContribution)
    {
        if (adjoints.TryGetValue(fwdValueId, out var existing))
        {
            adjoints[fwdValueId] = b.Add(existing, gradContribution);
        }
        else
        {
            adjoints[fwdValueId] = gradContribution;
        }
    }
}
