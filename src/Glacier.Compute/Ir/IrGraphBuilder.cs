// <copyright file="IrGraphBuilder.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Compute.Ir;

using System;
using System.Collections.Generic;
using System.Collections.Immutable;
using System.Linq;

/// <summary>
/// Fluent SSA graph builder with static shape inference and validation.
/// </summary>
public sealed class IrGraphBuilder
{
    private readonly string _graphName;
    private readonly List<IrNode> _nodes = new();
    private readonly List<IrValue> _inputs = new();
    private readonly List<IrValue> _outputs = new();
    private int _nextNodeId;
    private int _nextValueId;

    /// <summary>
    /// Initializes a new instance of the <see cref="IrGraphBuilder"/> class.
    /// </summary>
    public IrGraphBuilder(string graphName = "glacier_ir_graph")
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(graphName);
        _graphName = graphName;
    }

    /// <summary>Gets the current nodes registered in the builder.</summary>
    public IReadOnlyList<IrNode> Nodes => _nodes;

    /// <summary>Declares an external graph input tensor.</summary>
    public IrValue Input(string name, IrShape shape, IrDataType dataType = IrDataType.Float32)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        var val = EmitNode(IrOpCode.Input, name, Array.Empty<IrValue>(), dataType, shape);
        _inputs.Add(val);
        return val;
    }

    /// <summary>Creates a scalar constant SSA value.</summary>
    public IrValue Constant(float scalar, string? name = null, IrDataType dataType = IrDataType.Float32)
    {
        return EmitNode(
            IrOpCode.Constant,
            name ?? $"const_{_nextValueId}",
            Array.Empty<IrValue>(),
            dataType,
            IrShape.Scalar,
            constantValues: new[] { scalar });
    }

    /// <summary>Creates a constant tensor SSA value.</summary>
    public IrValue Constant(ReadOnlySpan<float> values, IrShape shape, string? name = null, IrDataType dataType = IrDataType.Float32)
    {
        if (values.Length != shape.ElementCount)
        {
            throw new ArgumentException(
                $"Constant value count ({values.Length}) does not match shape {shape} ({shape.ElementCount} elements).",
                nameof(values));
        }

        return EmitNode(
            IrOpCode.Constant,
            name ?? $"const_{_nextValueId}",
            Array.Empty<IrValue>(),
            dataType,
            shape,
            constantValues: values.ToArray());
    }

    /// <summary>Creates a filled constant tensor of the specified shape.</summary>
    public IrValue ConstantFilled(float fillValue, IrShape shape, string? name = null, IrDataType dataType = IrDataType.Float32)
    {
        long count = shape.ElementCount;
        if (count > int.MaxValue)
        {
            throw new ArgumentOutOfRangeException(nameof(shape), "Constant tensor too large to materialize.");
        }

        var data = new float[count];
        Array.Fill(data, fillValue);
        return EmitNode(
            IrOpCode.Constant,
            name ?? $"const_{_nextValueId}",
            Array.Empty<IrValue>(),
            dataType,
            shape,
            constantValues: data);
    }

    /// <summary>Emits an identity pass-through.</summary>
    public IrValue Identity(IrValue x, string? name = null) =>
        EmitUnary(IrOpCode.Identity, x, name);

    /// <summary>Emits a data type cast.</summary>
    public IrValue Cast(IrValue x, IrDataType targetType, string? name = null)
    {
        ArgumentNullException.ThrowIfNull(x);
        return EmitNode(IrOpCode.Cast, name ?? $"cast_{_nextValueId}", new[] { x }, targetType, x.Shape);
    }

    // --- Unary Elementwise ---
    /// <summary>Negates elements: -x.</summary>
    public IrValue Neg(IrValue x, string? name = null) => EmitUnary(IrOpCode.Neg, x, name);

    /// <summary>Elementwise absolute value.</summary>
    public IrValue Abs(IrValue x, string? name = null) => EmitUnary(IrOpCode.Abs, x, name);

    /// <summary>Elementwise natural exponential.</summary>
    public IrValue Exp(IrValue x, string? name = null) => EmitUnary(IrOpCode.Exp, x, name);

    /// <summary>Elementwise natural logarithm.</summary>
    public IrValue Log(IrValue x, string? name = null) => EmitUnary(IrOpCode.Log, x, name);

    /// <summary>Elementwise square root.</summary>
    public IrValue Sqrt(IrValue x, string? name = null) => EmitUnary(IrOpCode.Sqrt, x, name);

    /// <summary>Elementwise reciprocal square root.</summary>
    public IrValue Rsqrt(IrValue x, string? name = null) => EmitUnary(IrOpCode.Rsqrt, x, name);

    /// <summary>Elementwise hyperbolic tangent.</summary>
    public IrValue Tanh(IrValue x, string? name = null) => EmitUnary(IrOpCode.Tanh, x, name);

    /// <summary>Elementwise sigmoid activation.</summary>
    public IrValue Sigmoid(IrValue x, string? name = null) => EmitUnary(IrOpCode.Sigmoid, x, name);

    /// <summary>Elementwise ReLU activation.</summary>
    public IrValue Relu(IrValue x, string? name = null) => EmitUnary(IrOpCode.Relu, x, name);

    /// <summary>Elementwise GELU activation (tanh approximation).</summary>
    public IrValue Gelu(IrValue x, string? name = null) => EmitUnary(IrOpCode.Gelu, x, name);

    /// <summary>Elementwise SiLU (Swish) activation.</summary>
    public IrValue Silu(IrValue x, string? name = null) => EmitUnary(IrOpCode.Silu, x, name);

    /// <summary>Elementwise Heaviside step (x &gt; 0 ? 1 : 0).</summary>
    public IrValue Step(IrValue x, string? name = null) => EmitUnary(IrOpCode.Step, x, name);

    /// <summary>Elementwise sign (-1, 0, +1).</summary>
    public IrValue Sign(IrValue x, string? name = null) => EmitUnary(IrOpCode.Sign, x, name);

    // --- Binary Elementwise ---
    /// <summary>Broadcasted elementwise addition.</summary>
    public IrValue Add(IrValue a, IrValue b, string? name = null) => EmitBinary(IrOpCode.Add, a, b, name);

    /// <summary>Broadcasted elementwise subtraction.</summary>
    public IrValue Sub(IrValue a, IrValue b, string? name = null) => EmitBinary(IrOpCode.Sub, a, b, name);

    /// <summary>Broadcasted elementwise multiplication.</summary>
    public IrValue Mul(IrValue a, IrValue b, string? name = null) => EmitBinary(IrOpCode.Mul, a, b, name);

    /// <summary>Broadcasted elementwise division.</summary>
    public IrValue Div(IrValue a, IrValue b, string? name = null) => EmitBinary(IrOpCode.Div, a, b, name);

    /// <summary>Broadcasted elementwise maximum.</summary>
    public IrValue Max(IrValue a, IrValue b, string? name = null) => EmitBinary(IrOpCode.Max, a, b, name);

    /// <summary>Broadcasted elementwise minimum.</summary>
    public IrValue Min(IrValue a, IrValue b, string? name = null) => EmitBinary(IrOpCode.Min, a, b, name);

    /// <summary>Broadcasted elementwise power.</summary>
    public IrValue Pow(IrValue a, IrValue b, string? name = null) => EmitBinary(IrOpCode.Pow, a, b, name);

    // --- Reductions, Shape & Normalization ---
    /// <summary>Sum reduction along an axis.</summary>
    public IrValue Sum(IrValue x, int axis = -1, bool keepDims = false, string? name = null)
    {
        ArgumentNullException.ThrowIfNull(x);
        if (x.Shape.IsScalar)
        {
            return Identity(x, name);
        }

        int normAxis = x.Shape.NormalizeAxis(axis);
        IrShape outShape = ComputeReducedShape(x.Shape, normAxis, keepDims);
        return EmitNode(
            IrOpCode.Sum,
            name ?? $"sum_{_nextValueId}",
            new[] { x },
            x.DataType,
            outShape,
            axis: normAxis,
            keepDims: keepDims);
    }

    /// <summary>Mean reduction along an axis.</summary>
    public IrValue Mean(IrValue x, int axis = -1, bool keepDims = false, string? name = null)
    {
        ArgumentNullException.ThrowIfNull(x);
        if (x.Shape.IsScalar)
        {
            return Identity(x, name);
        }

        int normAxis = x.Shape.NormalizeAxis(axis);
        IrShape outShape = ComputeReducedShape(x.Shape, normAxis, keepDims);
        return EmitNode(
            IrOpCode.Mean,
            name ?? $"mean_{_nextValueId}",
            new[] { x },
            x.DataType,
            outShape,
            axis: normAxis,
            keepDims: keepDims);
    }

    /// <summary>Variance reduction along an axis.</summary>
    public IrValue Variance(IrValue x, int axis = -1, bool keepDims = false, string? name = null)
    {
        ArgumentNullException.ThrowIfNull(x);
        int normAxis = x.Shape.NormalizeAxis(axis);
        IrShape outShape = ComputeReducedShape(x.Shape, normAxis, keepDims);
        return EmitNode(
            IrOpCode.Variance,
            name ?? $"var_{_nextValueId}",
            new[] { x },
            x.DataType,
            outShape,
            axis: normAxis,
            keepDims: keepDims);
    }

    /// <summary>Softmax along an axis.</summary>
    public IrValue Softmax(IrValue x, int axis = -1, string? name = null)
    {
        ArgumentNullException.ThrowIfNull(x);
        int normAxis = x.Shape.NormalizeAxis(axis);
        return EmitNode(
            IrOpCode.Softmax,
            name ?? $"softmax_{_nextValueId}",
            new[] { x },
            x.DataType,
            x.Shape,
            axis: normAxis);
    }

    /// <summary>Layer normalization along the specified normalized axis with optional affine gamma/beta.</summary>
    public IrValue LayerNorm(
        IrValue x,
        IrValue? gamma = null,
        IrValue? beta = null,
        int axis = -1,
        float epsilon = 1e-5f,
        string? name = null)
    {
        ArgumentNullException.ThrowIfNull(x);
        int normAxis = x.Shape.NormalizeAxis(axis);
        int hiddenDim = x.Shape[normAxis];

        var inputs = new List<IrValue>(3) { x };
        if (gamma is not null)
        {
            if (gamma.Shape.ElementCount != hiddenDim)
            {
                throw new InvalidOperationException($"LayerNorm gamma size ({gamma.Shape.ElementCount}) must match normalized dimension ({hiddenDim}).");
            }

            inputs.Add(gamma);
        }

        if (beta is not null)
        {
            if (gamma is null)
            {
                throw new ArgumentException("Cannot specify LayerNorm beta without gamma.", nameof(beta));
            }

            if (beta.Shape.ElementCount != hiddenDim)
            {
                throw new InvalidOperationException($"LayerNorm beta size ({beta.Shape.ElementCount}) must match normalized dimension ({hiddenDim}).");
            }

            inputs.Add(beta);
        }

        return EmitNode(
            IrOpCode.LayerNorm,
            name ?? $"layernorm_{_nextValueId}",
            inputs.ToArray(),
            x.DataType,
            x.Shape,
            axis: normAxis,
            epsilon: epsilon);
    }

    /// <summary>Reshapes a tensor preserving total element count.</summary>
    public IrValue Reshape(IrValue x, IrShape targetShape, string? name = null)
    {
        ArgumentNullException.ThrowIfNull(x);
        if (x.Shape.ElementCount != targetShape.ElementCount)
        {
            throw new InvalidOperationException(
                $"Cannot reshape tensor of {x.Shape.ElementCount} elements ({x.Shape}) into {targetShape} ({targetShape.ElementCount}).");
        }

        return EmitNode(
            IrOpCode.Reshape,
            name ?? $"reshape_{_nextValueId}",
            new[] { x },
            x.DataType,
            targetShape,
            targetShape: targetShape);
    }

    /// <summary>Permutes tensor dimensions (defaults to reversing last two dimensions when <paramref name="permutation"/> is null).</summary>
    public IrValue Transpose(IrValue x, int[]? permutation = null, string? name = null)
    {
        ArgumentNullException.ThrowIfNull(x);
        int rank = x.Shape.Rank;
        if (rank < 2)
        {
            return Identity(x, name);
        }

        int[] perm;
        if (permutation is null)
        {
            perm = new int[rank];
            for (int i = 0; i < rank; i++)
            {
                perm[i] = i;
            }

            (perm[rank - 2], perm[rank - 1]) = (perm[rank - 1], perm[rank - 2]);
        }
        else
        {
            if (permutation.Length != rank)
            {
                throw new ArgumentException($"Permutation length ({permutation.Length}) must equal rank ({rank}).", nameof(permutation));
            }

            perm = (int[])permutation.Clone();
        }

        var seen = new bool[rank];
        int[] outDims = new int[rank];
        for (int i = 0; i < rank; i++)
        {
            int p = perm[i];
            if (p < 0 || p >= rank || seen[p])
            {
                throw new ArgumentException("Invalid transpose permutation.", nameof(permutation));
            }

            seen[p] = true;
            outDims[i] = x.Shape[p];
        }

        return EmitNode(
            IrOpCode.Transpose,
            name ?? $"transpose_{_nextValueId}",
            new[] { x },
            x.DataType,
            new IrShape(outDims),
            permutation: ImmutableArray.Create(perm));
    }

    /// <summary>Explicitly broadcasts a tensor to <paramref name="targetShape"/>.</summary>
    public IrValue Broadcast(IrValue x, IrShape targetShape, string? name = null)
    {
        ArgumentNullException.ThrowIfNull(x);
        if (!IrShape.TryBroadcast(x.Shape, targetShape, out var result) || result != targetShape)
        {
            throw new InvalidOperationException($"Cannot broadcast shape {x.Shape} to {targetShape}.");
        }

        return EmitNode(
            IrOpCode.Broadcast,
            name ?? $"broadcast_{_nextValueId}",
            new[] { x },
            x.DataType,
            targetShape,
            targetShape: targetShape);
    }

    /// <summary>Matrix multiplication: (..., M, K) x (..., K, N) -> (..., M, N).</summary>
    public IrValue MatMul(IrValue a, IrValue b, string? name = null)
    {
        ArgumentNullException.ThrowIfNull(a);
        ArgumentNullException.ThrowIfNull(b);

        if (a.Shape.Rank < 2 || b.Shape.Rank < 2)
        {
            throw new InvalidOperationException($"MatMul requires rank >= 2 inputs; got {a.Shape} and {b.Shape}.");
        }

        int m = a.Shape[a.Shape.Rank - 2];
        int kA = a.Shape[a.Shape.Rank - 1];
        int kB = b.Shape[b.Shape.Rank - 2];
        int n = b.Shape[b.Shape.Rank - 1];

        if (kA != kB)
        {
            throw new InvalidOperationException($"MatMul inner dimension mismatch: {a.Shape} x {b.Shape}.");
        }

        IrShape batchA = new(a.Shape.Dimensions[..(a.Shape.Rank - 2)]);
        IrShape batchB = new(b.Shape.Dimensions[..(b.Shape.Rank - 2)]);
        IrShape batchOut = IrShape.Broadcast(batchA, batchB);

        int[] outDims = new int[batchOut.Rank + 2];
        batchOut.Dimensions.CopyTo(outDims);
        outDims[^2] = m;
        outDims[^1] = n;

        return EmitNode(
            IrOpCode.MatMul,
            name ?? $"matmul_{_nextValueId}",
            new[] { a, b },
            PromoteType(a.DataType, b.DataType),
            new IrShape(outDims));
    }

    /// <summary>Emits a fused GEMM + optional Bias + epilogue activation super-node.</summary>
    public IrValue FusedGemmEpilogue(
        IrValue a,
        IrValue b,
        IrValue? bias,
        FusedEpilogueKind epilogue,
        string? name = null)
    {
        ArgumentNullException.ThrowIfNull(a);
        ArgumentNullException.ThrowIfNull(b);

        if (a.Shape.Rank < 2 || b.Shape.Rank < 2)
        {
            throw new InvalidOperationException($"FusedGemmEpilogue requires rank >= 2 inputs; got {a.Shape} and {b.Shape}.");
        }

        int m = a.Shape[a.Shape.Rank - 2];
        int kA = a.Shape[a.Shape.Rank - 1];
        int kB = b.Shape[b.Shape.Rank - 2];
        int n = b.Shape[b.Shape.Rank - 1];
        if (kA != kB)
        {
            throw new InvalidOperationException($"MatMul inner dimension mismatch: {a.Shape} x {b.Shape}.");
        }

        IrShape batchOut = IrShape.Broadcast(
            new IrShape(a.Shape.Dimensions[..(a.Shape.Rank - 2)]),
            new IrShape(b.Shape.Dimensions[..(b.Shape.Rank - 2)]));
        int[] outDims = new int[batchOut.Rank + 2];
        batchOut.Dimensions.CopyTo(outDims);
        outDims[^2] = m;
        outDims[^1] = n;
        var outShape = new IrShape(outDims);

        var inputs = bias is null ? new[] { a, b } : new[] { a, b, bias };
        if (bias is not null && !IrShape.TryBroadcast(outShape, bias.Shape, out var bc) || (bias is not null && IrShape.Broadcast(outShape, bias.Shape) != outShape))
        {
            throw new InvalidOperationException($"Bias shape {bias!.Shape} cannot broadcast onto {outShape}.");
        }

        return EmitNode(
            IrOpCode.FusedGemmEpilogue,
            name ?? $"fused_gemm_{epilogue.ToString().ToLowerInvariant()}_{_nextValueId}",
            inputs,
            PromoteType(a.DataType, b.DataType),
            outShape,
            epilogue: epilogue);
    }

    /// <summary>Emits a fused LayerNorm + ResidualAdd super-node.</summary>
    public IrValue FusedResidualLayerNorm(
        IrValue x,
        IrValue residual,
        IrValue? gamma = null,
        IrValue? beta = null,
        ResidualLayerNormMode mode = ResidualLayerNormMode.PostNormAdd,
        int axis = -1,
        float epsilon = 1e-5f,
        string? name = null)
    {
        ArgumentNullException.ThrowIfNull(x);
        ArgumentNullException.ThrowIfNull(residual);
        int normAxis = x.Shape.NormalizeAxis(axis);
        IrShape outShape = IrShape.Broadcast(x.Shape, residual.Shape);

        var inputs = new List<IrValue>(4) { x, residual };
        if (gamma is not null)
        {
            inputs.Add(gamma);
        }

        if (beta is not null)
        {
            if (gamma is null)
            {
                throw new ArgumentException("Cannot specify beta without gamma.", nameof(beta));
            }

            inputs.Add(beta);
        }

        return EmitNode(
            IrOpCode.FusedResidualLayerNorm,
            name ?? $"fused_res_ln_{_nextValueId}",
            inputs.ToArray(),
            x.DataType,
            outShape,
            residualMode: mode,
            axis: normAxis,
            epsilon: epsilon);
    }

    /// <summary>Emits a fused elementwise chain node.</summary>
    public IrValue FusedElementwiseChain(
        IReadOnlyList<IrValue> inputs,
        ImmutableArray<FusedElementwiseStep> steps,
        IrShape outputShape,
        IrDataType dataType = IrDataType.Float32,
        string? name = null)
    {
        ArgumentNullException.ThrowIfNull(inputs);
        if (steps.IsDefaultOrEmpty)
        {
            throw new ArgumentException("FusedElementwiseChain requires at least one step.", nameof(steps));
        }

        return EmitNode(
            IrOpCode.FusedElementwiseChain,
            name ?? $"fused_elem_{_nextValueId}",
            inputs.ToArray(),
            dataType,
            outputShape,
            fusedChainSteps: steps);
    }

    /// <summary>Marks output values on the builder (optional if passed directly to <see cref="Build(IrValue[])"/>).</summary>
    public IrGraphBuilder MarkOutputs(params IrValue[] outputs)
    {
        ArgumentNullException.ThrowIfNull(outputs);
        _outputs.Clear();
        _outputs.AddRange(outputs);
        return this;
    }

    /// <summary>Finalizes and validates the immutable <see cref="IrGraph"/>.</summary>
    public IrGraph Build(params IrValue[] outputs)
    {
        IrValue[] finalOutputs = outputs.Length > 0
            ? outputs
            : (_outputs.Count > 0 ? _outputs.ToArray() : new[] { _nodes[^1].Output });

        return new IrGraph(_graphName, _nodes.ToArray(), _inputs.ToArray(), finalOutputs);
    }

    internal IrValue EmitFromNodeTemplate(IrNode template, IrValue[] mappedInputs)
    {
        var val = EmitNode(
            template.OpCode,
            template.Name,
            mappedInputs,
            template.Output.DataType,
            template.Output.Shape,
            template.ConstantValues,
            template.Epilogue,
            template.ResidualMode,
            template.Epsilon,
            template.Axis,
            template.KeepDims,
            template.Permutation,
            template.TargetShape,
            template.FusedChainSteps,
            valueNameOverride: template.Output.Name);

        if (template.OpCode == IrOpCode.Input)
        {
            _inputs.Add(val);
        }

        return val;
    }

    private IrValue EmitUnary(IrOpCode opCode, IrValue x, string? name)
    {
        ArgumentNullException.ThrowIfNull(x);
        return EmitNode(
            opCode,
            name ?? $"{opCode.ToString().ToLowerInvariant()}_{_nextValueId}",
            new[] { x },
            x.DataType,
            x.Shape);
    }

    private IrValue EmitBinary(IrOpCode opCode, IrValue a, IrValue b, string? name)
    {
        ArgumentNullException.ThrowIfNull(a);
        ArgumentNullException.ThrowIfNull(b);
        IrShape outShape = IrShape.Broadcast(a.Shape, b.Shape);
        return EmitNode(
            opCode,
            name ?? $"{opCode.ToString().ToLowerInvariant()}_{_nextValueId}",
            new[] { a, b },
            PromoteType(a.DataType, b.DataType),
            outShape);
    }

    private IrValue EmitNode(
        IrOpCode opCode,
        string name,
        IrValue[] inputs,
        IrDataType dataType,
        IrShape shape,
        ReadOnlyMemory<float> constantValues = default,
        FusedEpilogueKind epilogue = FusedEpilogueKind.None,
        ResidualLayerNormMode residualMode = ResidualLayerNormMode.PostNormAdd,
        float epsilon = 1e-5f,
        int axis = -1,
        bool keepDims = false,
        ImmutableArray<int> permutation = default,
        IrShape? targetShape = null,
        ImmutableArray<FusedElementwiseStep> fusedChainSteps = default,
        string? valueNameOverride = null)
    {
        int nodeId = _nextNodeId++;
        int valueId = _nextValueId++;
        string valName = valueNameOverride ?? name;
        var outVal = new IrValue(valueId, valName, dataType, shape, nodeId, 0);
        var node = new IrNode(
            nodeId,
            opCode,
            name,
            inputs,
            new[] { outVal },
            constantValues,
            epilogue,
            residualMode,
            epsilon,
            axis,
            keepDims,
            permutation,
            targetShape,
            fusedChainSteps);
        _nodes.Add(node);
        return outVal;
    }

    private static IrShape ComputeReducedShape(IrShape input, int normAxis, bool keepDims)
    {
        if (keepDims)
        {
            int[] dims = input.ToArray();
            dims[normAxis] = 1;
            return new IrShape(dims);
        }

        if (input.Rank == 1)
        {
            return IrShape.Scalar;
        }

        int[] reduced = new int[input.Rank - 1];
        int dst = 0;
        for (int i = 0; i < input.Rank; i++)
        {
            if (i != normAxis)
            {
                reduced[dst++] = input[i];
            }
        }

        return new IrShape(reduced);
    }

    private static IrDataType PromoteType(IrDataType a, IrDataType b)
    {
        if (a == b)
        {
            return a;
        }

        if (a == IrDataType.Float64 || b == IrDataType.Float64) return IrDataType.Float64;
        if (a == IrDataType.Float32 || b == IrDataType.Float32) return IrDataType.Float32;
        if (a == IrDataType.Float16 || b == IrDataType.Float16) return IrDataType.Float16;
        if (a == IrDataType.BFloat16 || b == IrDataType.BFloat16) return IrDataType.BFloat16;
        if (a == IrDataType.Int64 || b == IrDataType.Int64) return IrDataType.Int64;
        return a;
    }
}
