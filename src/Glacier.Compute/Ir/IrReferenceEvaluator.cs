// <copyright file="IrReferenceEvaluator.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Compute.Ir;

using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;

/// <summary>
/// Execution result returned by <see cref="IrReferenceEvaluator"/>.
/// </summary>
public sealed class IrEvaluationResult
{
    private readonly Dictionary<int, float[]> _valuesById;
    private readonly Dictionary<string, float[]> _valuesByName;

    internal IrEvaluationResult(Dictionary<int, float[]> valuesById, IReadOnlyList<IrValue> outputs)
    {
        _valuesById = valuesById;
        _valuesByName = new Dictionary<string, float[]>(StringComparer.Ordinal);
        Outputs = new float[outputs.Count][];
        for (int i = 0; i < outputs.Count; i++)
        {
            float[] arr = _valuesById[outputs[i].Id];
            Outputs[i] = arr;
            _valuesByName[outputs[i].Name] = arr;
        }
    }

    /// <summary>Gets the evaluated output buffers in graph output order.</summary>
    public float[][] Outputs { get; }

    /// <summary>Gets the primary (first) output tensor buffer.</summary>
    public float[] PrimaryOutput => Outputs[0];

    /// <summary>Gets the buffer produced for a given SSA <see cref="IrValue"/>.</summary>
    public float[] GetValue(IrValue value) => _valuesById[value.Id];

    /// <summary>Gets the buffer produced for a given SSA value ID.</summary>
    public float[] GetValue(int valueId) => _valuesById[valueId];

    /// <summary>Gets the output buffer by output value name.</summary>
    public float[] GetOutput(string name) => _valuesByName[name];
}

/// <summary>
/// Deterministic CPU reference interpreter for executing unfused and fused <see cref="IrGraph"/> instances.
/// Used for functional validation and verifying numerical equivalence across compiler optimization passes.
/// </summary>
public static class IrReferenceEvaluator
{
    private const float GeluSqrt2OverPi = 0.7978845608028654f;
    private const float GeluCoeff = 0.044715f;

    /// <summary>
    /// Evaluates an <see cref="IrGraph"/> given named input tensor arrays.
    /// </summary>
    public static IrEvaluationResult Evaluate(
        IrGraph graph,
        IReadOnlyDictionary<string, float[]> inputs)
    {
        ArgumentNullException.ThrowIfNull(graph);
        ArgumentNullException.ThrowIfNull(inputs);

        var byId = new Dictionary<int, float[]>(graph.Inputs.Count);
        for (int i = 0; i < graph.Inputs.Count; i++)
        {
            var inp = graph.Inputs[i];
            if (!inputs.TryGetValue(inp.Name, out var data))
            {
                throw new KeyNotFoundException($"Missing input tensor '{inp.Name}' (%{inp.Id}) required by graph '{graph.Name}'.");
            }

            if (data.Length != inp.Shape.ElementCount)
            {
                throw new ArgumentException(
                    $"Input '{inp.Name}' length {data.Length} does not match expected shape {inp.Shape} ({inp.Shape.ElementCount} elements).",
                    nameof(inputs));
            }

            byId[inp.Id] = data;
        }

        return Evaluate(graph, byId);
    }

    /// <summary>
    /// Evaluates an <see cref="IrGraph"/> given input tensor arrays keyed by <see cref="IrValue.Id"/>.
    /// </summary>
    public static IrEvaluationResult Evaluate(
        IrGraph graph,
        IReadOnlyDictionary<int, float[]> inputsById)
    {
        ArgumentNullException.ThrowIfNull(graph);
        ArgumentNullException.ThrowIfNull(inputsById);

        var env = new Dictionary<int, float[]>(graph.Nodes.Count);
        for (int i = 0; i < graph.Inputs.Count; i++)
        {
            var inp = graph.Inputs[i];
            if (!inputsById.TryGetValue(inp.Id, out var data))
            {
                throw new KeyNotFoundException($"Missing input tensor %{inp.Id} ('{inp.Name}') required by graph '{graph.Name}'.");
            }

            if (data.Length != inp.Shape.ElementCount)
            {
                throw new ArgumentException(
                    $"Input %{inp.Id} ('{inp.Name}') length {data.Length} does not match expected shape {inp.Shape}.",
                    nameof(inputsById));
            }

            env[inp.Id] = data;
        }

        var nodes = graph.Nodes;
        for (int i = 0; i < nodes.Count; i++)
        {
            var node = nodes[i];
            if (node.OpCode == IrOpCode.Input)
            {
                continue;
            }

            float[] result = EvaluateNode(node, env);
            env[node.Output.Id] = result;
        }

        return new IrEvaluationResult(env, graph.Outputs);
    }

    /// <summary>
    /// Evaluates a single <see cref="IrNode"/> given resolved input arrays in <paramref name="env"/>.
    /// </summary>
    internal static float[] EvaluateNode(IrNode node, IReadOnlyDictionary<int, float[]> env)
    {
        switch (node.OpCode)
        {
            case IrOpCode.Constant:
                return node.ConstantValues.ToArray();

            case IrOpCode.Identity:
            case IrOpCode.Cast:
                return (float[])env[node.Inputs[0].Id].Clone();

            case IrOpCode.Reshape:
                return (float[])env[node.Inputs[0].Id].Clone();

            case IrOpCode.Broadcast:
                return BroadcastToShape(env[node.Inputs[0].Id], node.Inputs[0].Shape, node.Output.Shape);

            case IrOpCode.Transpose:
                return EvaluateTranspose(env[node.Inputs[0].Id], node.Inputs[0].Shape, node.Output.Shape, node.Permutation);

            case IrOpCode.Neg:
            case IrOpCode.Abs:
            case IrOpCode.Exp:
            case IrOpCode.Log:
            case IrOpCode.Sqrt:
            case IrOpCode.Rsqrt:
            case IrOpCode.Tanh:
            case IrOpCode.Sigmoid:
            case IrOpCode.Relu:
            case IrOpCode.Gelu:
            case IrOpCode.Silu:
            case IrOpCode.Step:
            case IrOpCode.Sign:
                return EvaluateUnary(node.OpCode, env[node.Inputs[0].Id]);

            case IrOpCode.Add:
            case IrOpCode.Sub:
            case IrOpCode.Mul:
            case IrOpCode.Div:
            case IrOpCode.Max:
            case IrOpCode.Min:
            case IrOpCode.Pow:
                return EvaluateBinary(
                    node.OpCode,
                    env[node.Inputs[0].Id],
                    node.Inputs[0].Shape,
                    env[node.Inputs[1].Id],
                    node.Inputs[1].Shape,
                    node.Output.Shape);

            case IrOpCode.Sum:
            case IrOpCode.Mean:
            case IrOpCode.Variance:
                return EvaluateReduction(
                    node.OpCode,
                    env[node.Inputs[0].Id],
                    node.Inputs[0].Shape,
                    node.Output.Shape,
                    node.Axis);

            case IrOpCode.Softmax:
                return EvaluateSoftmax(env[node.Inputs[0].Id], node.Inputs[0].Shape, node.Axis);

            case IrOpCode.LayerNorm:
                {
                    float[] x = env[node.Inputs[0].Id];
                    float[]? gamma = node.Inputs.Count > 1 ? env[node.Inputs[1].Id] : null;
                    float[]? beta = node.Inputs.Count > 2 ? env[node.Inputs[2].Id] : null;
                    return EvaluateLayerNorm(x, node.Inputs[0].Shape, gamma, beta, node.Axis, node.Epsilon);
                }

            case IrOpCode.MatMul:
                return EvaluateMatMul(
                    env[node.Inputs[0].Id],
                    node.Inputs[0].Shape,
                    env[node.Inputs[1].Id],
                    node.Inputs[1].Shape,
                    node.Output.Shape);

            case IrOpCode.FusedGemmEpilogue:
                {
                    float[] gemm = EvaluateMatMul(
                        env[node.Inputs[0].Id],
                        node.Inputs[0].Shape,
                        env[node.Inputs[1].Id],
                        node.Inputs[1].Shape,
                        node.Output.Shape);

                    if (node.Inputs.Count >= 3)
                    {
                        gemm = EvaluateBinary(
                            IrOpCode.Add,
                            gemm,
                            node.Output.Shape,
                            env[node.Inputs[2].Id],
                            node.Inputs[2].Shape,
                            node.Output.Shape);
                    }

                    ApplyEpilogueInPlace(gemm, node.Epilogue);
                    return gemm;
                }

            case IrOpCode.FusedResidualLayerNorm:
                {
                    float[] x = env[node.Inputs[0].Id];
                    float[] res = env[node.Inputs[1].Id];
                    float[]? gamma = node.Inputs.Count > 2 ? env[node.Inputs[2].Id] : null;
                    float[]? beta = node.Inputs.Count > 3 ? env[node.Inputs[3].Id] : null;

                    if (node.ResidualMode == ResidualLayerNormMode.PreNormAdd)
                    {
                        float[] sum = EvaluateBinary(
                            IrOpCode.Add,
                            x,
                            node.Inputs[0].Shape,
                            res,
                            node.Inputs[1].Shape,
                            node.Output.Shape);
                        return EvaluateLayerNorm(sum, node.Output.Shape, gamma, beta, node.Axis, node.Epsilon);
                    }
                    else
                    {
                        float[] normed = EvaluateLayerNorm(x, node.Inputs[0].Shape, gamma, beta, node.Axis, node.Epsilon);
                        return EvaluateBinary(
                            IrOpCode.Add,
                            normed,
                            node.Inputs[0].Shape,
                            res,
                            node.Inputs[1].Shape,
                            node.Output.Shape);
                    }
                }

            case IrOpCode.FusedElementwiseChain:
                return EvaluateFusedElementwiseChain(node, env);

            default:
                throw new NotSupportedException($"Unsupported IR opcode '{node.OpCode}' in IrReferenceEvaluator.");
        }
    }

    private static float[] EvaluateFusedElementwiseChain(IrNode node, IReadOnlyDictionary<int, float[]> env)
    {
        int len = checked((int)node.Output.Shape.ElementCount);
        var output = new float[len];
        var steps = node.FusedChainSteps;
        int inputCount = node.Inputs.Count;

        // Pre-broadcast all chain inputs to output shape so element indexing is flat & uniform
        var broadcastInputs = new float[inputCount][];
        for (int i = 0; i < inputCount; i++)
        {
            var inp = node.Inputs[i];
            float[] raw = env[inp.Id];
            broadcastInputs[i] = inp.Shape == node.Output.Shape
                ? raw
                : BroadcastToShape(raw, inp.Shape, node.Output.Shape);
        }

        Span<float> locals = steps.Length <= 64 ? stackalloc float[steps.Length] : new float[steps.Length];
        for (int elem = 0; elem < len; elem++)
        {
            for (int s = 0; s < steps.Length; s++)
            {
                var step = steps[s];
                float a = step.LeftSlot < 0
                    ? broadcastInputs[-1 - step.LeftSlot][elem]
                    : locals[step.LeftSlot];

                if (step.OpCode.IsUnaryElementwise())
                {
                    locals[s] = EvalUnaryScalar(step.OpCode, a);
                }
                else
                {
                    float b = step.UsesScalarConstant
                        ? step.ScalarConstant
                        : (step.RightSlot < 0
                            ? broadcastInputs[-1 - step.RightSlot][elem]
                            : locals[step.RightSlot]);
                    locals[s] = EvalBinaryScalar(step.OpCode, a, b);
                }
            }

            output[elem] = locals[steps.Length - 1];
        }

        return output;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float EvalUnaryScalar(IrOpCode op, float x) => op switch
    {
        IrOpCode.Identity or IrOpCode.Cast => x,
        IrOpCode.Neg => -x,
        IrOpCode.Abs => MathF.Abs(x),
        IrOpCode.Exp => MathF.Exp(x),
        IrOpCode.Log => MathF.Log(x),
        IrOpCode.Sqrt => MathF.Sqrt(x),
        IrOpCode.Rsqrt => 1.0f / MathF.Sqrt(x),
        IrOpCode.Tanh => MathF.Tanh(x),
        IrOpCode.Sigmoid => 1.0f / (1.0f + MathF.Exp(-x)),
        IrOpCode.Relu => MathF.Max(0.0f, x),
        IrOpCode.Gelu => 0.5f * x * (1.0f + MathF.Tanh(GeluSqrt2OverPi * (x + (GeluCoeff * x * x * x)))),
        IrOpCode.Silu => x / (1.0f + MathF.Exp(-x)),
        IrOpCode.Step => x > 0.0f ? 1.0f : 0.0f,
        IrOpCode.Sign => x > 0.0f ? 1.0f : (x < 0.0f ? -1.0f : 0.0f),
        _ => throw new NotSupportedException($"Unsupported unary IR opcode '{op}'.")
    };

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float EvalBinaryScalar(IrOpCode op, float a, float b) => op switch
    {
        IrOpCode.Add => a + b,
        IrOpCode.Sub => a - b,
        IrOpCode.Mul => a * b,
        IrOpCode.Div => a / b,
        IrOpCode.Max => MathF.Max(a, b),
        IrOpCode.Min => MathF.Min(a, b),
        IrOpCode.Pow => MathF.Pow(a, b),
        _ => throw new NotSupportedException($"Unsupported binary IR opcode '{op}'.")
    };

    private static float[] EvaluateUnary(IrOpCode op, float[] src)
    {
        var dst = new float[src.Length];
        for (int i = 0; i < src.Length; i++)
        {
            dst[i] = EvalUnaryScalar(op, src[i]);
        }

        return dst;
    }

    private static void ApplyEpilogueInPlace(float[] data, FusedEpilogueKind epilogue)
    {
        if (epilogue == FusedEpilogueKind.None)
        {
            return;
        }

        IrOpCode op = epilogue switch
        {
            FusedEpilogueKind.Relu => IrOpCode.Relu,
            FusedEpilogueKind.Gelu => IrOpCode.Gelu,
            FusedEpilogueKind.Silu => IrOpCode.Silu,
            _ => throw new ArgumentOutOfRangeException(nameof(epilogue), epilogue, "Unsupported epilogue kind.")
        };

        for (int i = 0; i < data.Length; i++)
        {
            data[i] = EvalUnaryScalar(op, data[i]);
        }
    }

    private static float[] EvaluateBinary(
        IrOpCode op,
        float[] a,
        IrShape shapeA,
        float[] b,
        IrShape shapeB,
        IrShape outShape)
    {
        int outLen = checked((int)outShape.ElementCount);
        var dst = new float[outLen];

        if (shapeA == outShape && shapeB == outShape)
        {
            for (int i = 0; i < outLen; i++)
            {
                dst[i] = EvalBinaryScalar(op, a[i], b[i]);
            }

            return dst;
        }

        if (shapeB.IsScalar)
        {
            float sb = b[0];
            for (int i = 0; i < outLen; i++)
            {
                dst[i] = EvalBinaryScalar(op, a[i], sb);
            }

            return dst;
        }

        if (shapeA.IsScalar)
        {
            float sa = a[0];
            for (int i = 0; i < outLen; i++)
            {
                dst[i] = EvalBinaryScalar(op, sa, b[i]);
            }

            return dst;
        }

        int rank = outShape.Rank;
        int[] outStrides = outShape.GetStrides();
        int[] stridesA = ComputeBroadcastStrides(shapeA, rank);
        int[] stridesB = ComputeBroadcastStrides(shapeB, rank);

        for (int idx = 0; idx < outLen; idx++)
        {
            int rem = idx;
            int offA = 0;
            int offB = 0;
            for (int d = 0; d < rank; d++)
            {
                int coord = rem / outStrides[d];
                rem %= outStrides[d];
                offA += coord * stridesA[d];
                offB += coord * stridesB[d];
            }

            dst[idx] = EvalBinaryScalar(op, a[offA], b[offB]);
        }

        return dst;
    }

    private static float[] BroadcastToShape(float[] src, IrShape srcShape, IrShape targetShape)
    {
        int outLen = checked((int)targetShape.ElementCount);
        if (srcShape == targetShape)
        {
            return (float[])src.Clone();
        }

        var dst = new float[outLen];
        if (srcShape.IsScalar)
        {
            Array.Fill(dst, src[0]);
            return dst;
        }

        int rank = targetShape.Rank;
        int[] outStrides = targetShape.GetStrides();
        int[] stridesSrc = ComputeBroadcastStrides(srcShape, rank);

        for (int idx = 0; idx < outLen; idx++)
        {
            int rem = idx;
            int off = 0;
            for (int d = 0; d < rank; d++)
            {
                int coord = rem / outStrides[d];
                rem %= outStrides[d];
                off += coord * stridesSrc[d];
            }

            dst[idx] = src[off];
        }

        return dst;
    }

    private static int[] ComputeBroadcastStrides(IrShape shape, int targetRank)
    {
        var result = new int[targetRank];
        int[] rawStrides = shape.GetStrides();
        int offset = targetRank - shape.Rank;
        for (int i = 0; i < shape.Rank; i++)
        {
            result[i + offset] = shape[i] == 1 ? 0 : rawStrides[i];
        }

        return result;
    }

    private static float[] EvaluateTranspose(
        float[] src,
        IrShape inShape,
        IrShape outShape,
        System.Collections.Immutable.ImmutableArray<int> perm)
    {
        int len = checked((int)outShape.ElementCount);
        var dst = new float[len];
        int rank = inShape.Rank;
        int[] inStrides = inShape.GetStrides();
        int[] outStrides = outShape.GetStrides();

        for (int outIdx = 0; outIdx < len; outIdx++)
        {
            int rem = outIdx;
            int inIdx = 0;
            for (int d = 0; d < rank; d++)
            {
                int coord = rem / outStrides[d];
                rem %= outStrides[d];
                inIdx += coord * inStrides[perm[d]];
            }

            dst[outIdx] = src[inIdx];
        }

        return dst;
    }

    private static float[] EvaluateReduction(
        IrOpCode op,
        float[] src,
        IrShape inShape,
        IrShape outShape,
        int axis)
    {
        int outLen = checked((int)outShape.ElementCount);
        var dst = new float[outLen];
        int axisDim = inShape[axis];
        int[] inStrides = inShape.GetStrides();
        int axisStride = inStrides[axis];

        int outerCount = 1;
        for (int i = 0; i < axis; i++)
        {
            outerCount *= inShape[i];
        }

        int innerCount = 1;
        for (int i = axis + 1; i < inShape.Rank; i++)
        {
            innerCount *= inShape[i];
        }

        int outerStride = axisDim * innerCount;
        for (int outer = 0; outer < outerCount; outer++)
        {
            for (int inner = 0; inner < innerCount; inner++)
            {
                int baseIn = (outer * outerStride) + inner;
                int outIdx = (outer * innerCount) + inner;

                double sum = 0.0;
                for (int k = 0; k < axisDim; k++)
                {
                    sum += src[baseIn + (k * axisStride)];
                }

                double mean = sum / axisDim;
                if (op == IrOpCode.Sum)
                {
                    dst[outIdx] = (float)sum;
                }
                else if (op == IrOpCode.Mean)
                {
                    dst[outIdx] = (float)mean;
                }
                else // Variance
                {
                    double varSum = 0.0;
                    for (int k = 0; k < axisDim; k++)
                    {
                        double diff = src[baseIn + (k * axisStride)] - mean;
                        varSum += diff * diff;
                    }

                    dst[outIdx] = (float)(varSum / axisDim);
                }
            }
        }

        return dst;
    }

    private static float[] EvaluateSoftmax(float[] src, IrShape shape, int axis)
    {
        var dst = new float[src.Length];
        int axisDim = shape[axis];
        int axisStride = shape.GetStrides()[axis];

        int outerCount = 1;
        for (int i = 0; i < axis; i++) outerCount *= shape[i];

        int innerCount = 1;
        for (int i = axis + 1; i < shape.Rank; i++) innerCount *= shape[i];

        int outerStride = axisDim * innerCount;
        for (int outer = 0; outer < outerCount; outer++)
        {
            for (int inner = 0; inner < innerCount; inner++)
            {
                int baseIdx = (outer * outerStride) + inner;
                float maxVal = float.NegativeInfinity;
                for (int k = 0; k < axisDim; k++)
                {
                    float v = src[baseIdx + (k * axisStride)];
                    if (v > maxVal) maxVal = v;
                }

                double sumExp = 0.0;
                for (int k = 0; k < axisDim; k++)
                {
                    float e = MathF.Exp(src[baseIdx + (k * axisStride)] - maxVal);
                    dst[baseIdx + (k * axisStride)] = e;
                    sumExp += e;
                }

                float invSum = (float)(1.0 / sumExp);
                for (int k = 0; k < axisDim; k++)
                {
                    dst[baseIdx + (k * axisStride)] *= invSum;
                }
            }
        }

        return dst;
    }

    private static float[] EvaluateLayerNorm(
        float[] src,
        IrShape shape,
        float[]? gamma,
        float[]? beta,
        int axis,
        float epsilon)
    {
        var dst = new float[src.Length];
        int axisDim = shape[axis];
        int axisStride = shape.GetStrides()[axis];

        int outerCount = 1;
        for (int i = 0; i < axis; i++) outerCount *= shape[i];

        int innerCount = 1;
        for (int i = axis + 1; i < shape.Rank; i++) innerCount *= shape[i];

        int outerStride = axisDim * innerCount;
        for (int outer = 0; outer < outerCount; outer++)
        {
            for (int inner = 0; inner < innerCount; inner++)
            {
                int baseIdx = (outer * outerStride) + inner;
                double sum = 0.0;
                for (int k = 0; k < axisDim; k++)
                {
                    sum += src[baseIdx + (k * axisStride)];
                }

                double mean = sum / axisDim;
                double varSum = 0.0;
                for (int k = 0; k < axisDim; k++)
                {
                    double diff = src[baseIdx + (k * axisStride)] - mean;
                    varSum += diff * diff;
                }

                double invStd = 1.0 / Math.Sqrt((varSum / axisDim) + epsilon);
                for (int k = 0; k < axisDim; k++)
                {
                    double xHat = (src[baseIdx + (k * axisStride)] - mean) * invStd;
                    double val = xHat;
                    if (gamma is not null) val *= gamma[k];
                    if (beta is not null) val += beta[k];
                    dst[baseIdx + (k * axisStride)] = (float)val;
                }
            }
        }

        return dst;
    }

    private static float[] EvaluateMatMul(
        float[] a,
        IrShape shapeA,
        float[] b,
        IrShape shapeB,
        IrShape outShape)
    {
        int m = shapeA[shapeA.Rank - 2];
        int k = shapeA[shapeA.Rank - 1];
        int n = shapeB[shapeB.Rank - 1];

        int outLen = checked((int)outShape.ElementCount);
        var dst = new float[outLen];

        int batchRank = outShape.Rank - 2;
        if (batchRank == 0)
        {
            Multiply2D(a, 0, b, 0, dst, 0, m, n, k);
            return dst;
        }

        var batchOutShape = new IrShape(outShape.Dimensions[..batchRank]);
        var batchAShape = new IrShape(shapeA.Dimensions[..^2]);
        var batchBShape = new IrShape(shapeB.Dimensions[..^2]);

        int batchCount = checked((int)batchOutShape.ElementCount);
        int[] batchOutStrides = batchOutShape.GetStrides();
        int[] stridesA = ComputeBroadcastStrides(batchAShape, batchRank);
        int[] stridesB = ComputeBroadcastStrides(batchBShape, batchRank);

        int matSizeA = m * k;
        int matSizeB = k * n;
        int matSizeOut = m * n;

        for (int bIdx = 0; bIdx < batchCount; bIdx++)
        {
            int rem = bIdx;
            int batchOffA = 0;
            int batchOffB = 0;
            for (int d = 0; d < batchRank; d++)
            {
                int coord = rem / batchOutStrides[d];
                rem %= batchOutStrides[d];
                batchOffA += coord * stridesA[d];
                batchOffB += coord * stridesB[d];
            }

            Multiply2D(a, batchOffA * matSizeA, b, batchOffB * matSizeB, dst, bIdx * matSizeOut, m, n, k);
        }

        return dst;
    }

    private static void Multiply2D(
        float[] a,
        int offA,
        float[] b,
        int offB,
        float[] c,
        int offC,
        int m,
        int n,
        int k)
    {
        for (int i = 0; i < m; i++)
        {
            int rowA = offA + (i * k);
            int rowC = offC + (i * n);
            for (int j = 0; j < n; j++)
            {
                double acc = 0.0;
                for (int p = 0; p < k; p++)
                {
                    acc += a[rowA + p] * b[offB + (p * n) + j];
                }

                c[rowC + j] = (float)acc;
            }
        }
    }
}
