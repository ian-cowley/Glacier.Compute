// <copyright file="IrNode.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Compute.Ir;

using System;
using System.Collections.Generic;
using System.Collections.Immutable;
using System.Text;

/// <summary>
/// Represents an immutable operation node in an SSA <see cref="IrGraph"/>.
/// </summary>
public sealed class IrNode
{
    /// <summary>Gets the unique node identifier within the owning <see cref="IrGraph"/>.</summary>
    public int Id { get; }

    /// <summary>Gets the operation code.</summary>
    public IrOpCode OpCode { get; }

    /// <summary>Gets the symbolic node name.</summary>
    public string Name { get; }

    /// <summary>Gets the ordered SSA input values consumed by this node.</summary>
    public IReadOnlyList<IrValue> Inputs { get; }

    /// <summary>Gets the SSA output values produced by this node.</summary>
    public IReadOnlyList<IrValue> Outputs { get; }

    /// <summary>Gets the primary output value produced by this node.</summary>
    public IrValue Output => Outputs[0];

    /// <summary>Gets the inline constant tensor data when <see cref="OpCode"/> is <see cref="IrOpCode.Constant"/>.</summary>
    public ReadOnlyMemory<float> ConstantValues { get; }

    /// <summary>Gets the fused epilogue activation for <see cref="IrOpCode.FusedGemmEpilogue"/>.</summary>
    public FusedEpilogueKind Epilogue { get; }

    /// <summary>Gets the residual addition ordering for <see cref="IrOpCode.FusedResidualLayerNorm"/>.</summary>
    public ResidualLayerNormMode ResidualMode { get; }

    /// <summary>Gets the numerical stability epsilon for <see cref="IrOpCode.LayerNorm"/> and <see cref="IrOpCode.FusedResidualLayerNorm"/>.</summary>
    public float Epsilon { get; }

    /// <summary>Gets the target reduction/normalization axis.</summary>
    public int Axis { get; }

    /// <summary>Gets a value indicating whether reductions preserve reduced dimensions as size 1.</summary>
    public bool KeepDims { get; }

    /// <summary>Gets the dimension permutation for <see cref="IrOpCode.Transpose"/>.</summary>
    public ImmutableArray<int> Permutation { get; }

    /// <summary>Gets the target shape for <see cref="IrOpCode.Reshape"/> or <see cref="IrOpCode.Broadcast"/>.</summary>
    public IrShape? TargetShape { get; }

    /// <summary>Gets the micro-operation steps for <see cref="IrOpCode.FusedElementwiseChain"/>.</summary>
    public ImmutableArray<FusedElementwiseStep> FusedChainSteps { get; }

    /// <summary>Gets whether this node is a pure fused compiler super-op.</summary>
    public bool IsFusedOp =>
        OpCode is IrOpCode.FusedGemmEpilogue or IrOpCode.FusedResidualLayerNorm or IrOpCode.FusedElementwiseChain;

    internal IrNode(
        int id,
        IrOpCode opCode,
        string name,
        IReadOnlyList<IrValue> inputs,
        IReadOnlyList<IrValue> outputs,
        ReadOnlyMemory<float> constantValues = default,
        FusedEpilogueKind epilogue = FusedEpilogueKind.None,
        ResidualLayerNormMode residualMode = ResidualLayerNormMode.PostNormAdd,
        float epsilon = 1e-5f,
        int axis = -1,
        bool keepDims = false,
        ImmutableArray<int> permutation = default,
        IrShape? targetShape = null,
        ImmutableArray<FusedElementwiseStep> fusedChainSteps = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        ArgumentNullException.ThrowIfNull(inputs);
        ArgumentNullException.ThrowIfNull(outputs);
        if (outputs.Count == 0)
        {
            throw new ArgumentException("An IR node must produce at least one output value.", nameof(outputs));
        }

        Id = id;
        OpCode = opCode;
        Name = name;
        Inputs = inputs;
        Outputs = outputs;
        ConstantValues = constantValues;
        Epilogue = epilogue;
        ResidualMode = residualMode;
        Epsilon = epsilon;
        Axis = axis;
        KeepDims = keepDims;
        Permutation = permutation.IsDefault ? ImmutableArray<int>.Empty : permutation;
        TargetShape = targetShape;
        FusedChainSteps = fusedChainSteps.IsDefault ? ImmutableArray<FusedElementwiseStep>.Empty : fusedChainSteps;
    }

    /// <inheritdoc/>
    public override string ToString()
    {
        var sb = new StringBuilder();
        sb.Append(Output).Append(" = ").Append(OpCode);
        if (OpCode == IrOpCode.FusedGemmEpilogue)
        {
            sb.Append('[').Append(Epilogue).Append(']');
        }
        else if (OpCode == IrOpCode.FusedResidualLayerNorm)
        {
            sb.Append('[').Append(ResidualMode).Append(']');
        }
        else if (OpCode == IrOpCode.FusedElementwiseChain)
        {
            sb.Append('[').Append(FusedChainSteps.Length).Append(" steps]");
        }

        sb.Append('(');
        for (int i = 0; i < Inputs.Count; i++)
        {
            if (i > 0)
            {
                sb.Append(", ");
            }

            sb.Append('%').Append(Inputs[i].Id);
        }

        sb.Append(')');
        return sb.ToString();
    }
}

/// <summary>
/// Classification helpers for <see cref="IrOpCode"/>.
/// </summary>
public static class IrOpCodeExtensions
{
    /// <summary>Returns true if the opcode is a unary elementwise operator.</summary>
    public static bool IsUnaryElementwise(this IrOpCode op) => op is
        IrOpCode.Identity or
        IrOpCode.Cast or
        IrOpCode.Neg or
        IrOpCode.Abs or
        IrOpCode.Exp or
        IrOpCode.Log or
        IrOpCode.Sqrt or
        IrOpCode.Rsqrt or
        IrOpCode.Tanh or
        IrOpCode.Sigmoid or
        IrOpCode.Relu or
        IrOpCode.Gelu or
        IrOpCode.Silu or
        IrOpCode.Step or
        IrOpCode.Sign;

    /// <summary>Returns true if the opcode is a binary elementwise operator.</summary>
    public static bool IsBinaryElementwise(this IrOpCode op) => op is
        IrOpCode.Add or
        IrOpCode.Sub or
        IrOpCode.Mul or
        IrOpCode.Div or
        IrOpCode.Max or
        IrOpCode.Min or
        IrOpCode.Pow;

    /// <summary>Returns true if the opcode is any fusable elementwise arithmetic/activation operator.</summary>
    public static bool IsElementwise(this IrOpCode op) => op.IsUnaryElementwise() || op.IsBinaryElementwise();
}
