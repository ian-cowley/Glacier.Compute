// <copyright file="ConstantFoldingPass.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Compute.Compiler;

using System;
using System.Collections.Generic;
using Glacier.Compute.Ir;

/// <summary>
/// Evaluates compile-time constant subgraphs and simplifies algebraic identities
/// (<c>x + 0</c>, <c>x - 0</c>, <c>x * 1</c>, <c>x * 0</c>, <c>x / 1</c>, <c>Neg(Neg(x))</c>, <c>Identity(x)</c>).
/// </summary>
public sealed class ConstantFoldingPass : IGraphPass
{
    /// <inheritdoc/>
    public string Name => nameof(ConstantFoldingPass);

    /// <summary>Gets the number of nodes folded or algebraically simplified in the last run.</summary>
    public int LastFoldedCount { get; private set; }

    /// <inheritdoc/>
    public IrGraph Run(IrGraph graph)
    {
        ArgumentNullException.ThrowIfNull(graph);

        var builder = new IrGraphBuilder(graph.Name);
        var valueMap = new Dictionary<int, IrValue>(graph.Values.Count);
        var constEnv = new Dictionary<int, float[]>();
        var originNodeMap = new Dictionary<int, IrOpCode>();
        var originUnaryInputMap = new Dictionary<int, IrValue>();
        int foldedCount = 0;

        var nodes = graph.Nodes;
        for (int i = 0; i < nodes.Count; i++)
        {
            var node = nodes[i];
            if (node.OpCode == IrOpCode.Input)
            {
                IrValue inp = builder.EmitFromNodeTemplate(node, Array.Empty<IrValue>());
                valueMap[node.Output.Id] = inp;
                originNodeMap[inp.Id] = IrOpCode.Input;
                continue;
            }

            if (node.OpCode == IrOpCode.Constant)
            {
                IrValue c = builder.EmitFromNodeTemplate(node, Array.Empty<IrValue>());
                valueMap[node.Output.Id] = c;
                constEnv[node.Output.Id] = node.ConstantValues.ToArray();
                originNodeMap[c.Id] = IrOpCode.Constant;
                continue;
            }

            // Check if all inputs are compile-time constants -> full constant evaluation
            bool allConst = node.Inputs.Count > 0;
            for (int j = 0; j < node.Inputs.Count; j++)
            {
                if (!constEnv.ContainsKey(node.Inputs[j].Id))
                {
                    allConst = false;
                    break;
                }
            }

            if (allConst)
            {
                float[] foldedData = IrReferenceEvaluator.EvaluateNode(node, constEnv);
                IrValue foldedVal = node.Output.Shape.IsScalar
                    ? builder.Constant(foldedData[0], node.Output.Name, node.Output.DataType)
                    : builder.Constant(foldedData, node.Output.Shape, node.Output.Name, node.Output.DataType);

                valueMap[node.Output.Id] = foldedVal;
                constEnv[node.Output.Id] = foldedData;
                originNodeMap[foldedVal.Id] = IrOpCode.Constant;
                foldedCount++;
                continue;
            }

            // Remap inputs
            var mappedInputs = new IrValue[node.Inputs.Count];
            for (int j = 0; j < node.Inputs.Count; j++)
            {
                mappedInputs[j] = valueMap[node.Inputs[j].Id];
            }

            // Algebraic identity simplifications
            if (TrySimplifyAlgebraic(
                    builder,
                    node,
                    mappedInputs,
                    constEnv,
                    originNodeMap,
                    originUnaryInputMap,
                    out IrValue? simplified,
                    out float[]? simplifiedConst))
            {
                valueMap[node.Output.Id] = simplified!;
                if (simplifiedConst is not null)
                {
                    constEnv[node.Output.Id] = simplifiedConst;
                    originNodeMap[simplified!.Id] = IrOpCode.Constant;
                }

                foldedCount++;
                continue;
            }

            IrValue emitted = builder.EmitFromNodeTemplate(node, mappedInputs);
            valueMap[node.Output.Id] = emitted;
            originNodeMap[emitted.Id] = node.OpCode;
            if (mappedInputs.Length == 1)
            {
                originUnaryInputMap[emitted.Id] = mappedInputs[0];
            }
        }

        LastFoldedCount = foldedCount;

        var newOutputs = new IrValue[graph.Outputs.Count];
        for (int i = 0; i < graph.Outputs.Count; i++)
        {
            newOutputs[i] = valueMap[graph.Outputs[i].Id];
        }

        IrGraph foldedGraph = builder.Build(newOutputs);
        return new DeadCodeEliminationPass().Run(foldedGraph);
    }

    private static bool TrySimplifyAlgebraic(
        IrGraphBuilder builder,
        IrNode origNode,
        IrValue[] mappedInputs,
        Dictionary<int, float[]> constEnv,
        Dictionary<int, IrOpCode> originNodeMap,
        Dictionary<int, IrValue> originUnaryInputMap,
        out IrValue? simplified,
        out float[]? simplifiedConst)
    {
        simplified = null;
        simplifiedConst = null;
        IrShape outShape = origNode.Output.Shape;

        switch (origNode.OpCode)
        {
            case IrOpCode.Identity:
                simplified = mappedInputs[0];
                return true;

            case IrOpCode.Neg:
                if (originNodeMap.TryGetValue(mappedInputs[0].Id, out var innerOp) &&
                    innerOp == IrOpCode.Neg &&
                    originUnaryInputMap.TryGetValue(mappedInputs[0].Id, out var innerInput))
                {
                    simplified = innerInput;
                    return true;
                }
                return false;

            case IrOpCode.Add:
                if (IsConstantFilledWith(origNode.Inputs[1].Id, 0.0f, constEnv) && mappedInputs[0].Shape == outShape)
                {
                    simplified = mappedInputs[0];
                    return true;
                }
                if (IsConstantFilledWith(origNode.Inputs[0].Id, 0.0f, constEnv) && mappedInputs[1].Shape == outShape)
                {
                    simplified = mappedInputs[1];
                    return true;
                }
                return false;

            case IrOpCode.Sub:
                if (IsConstantFilledWith(origNode.Inputs[1].Id, 0.0f, constEnv) && mappedInputs[0].Shape == outShape)
                {
                    simplified = mappedInputs[0];
                    return true;
                }
                return false;

            case IrOpCode.Mul:
                if (IsConstantFilledWith(origNode.Inputs[1].Id, 1.0f, constEnv) && mappedInputs[0].Shape == outShape)
                {
                    simplified = mappedInputs[0];
                    return true;
                }
                if (IsConstantFilledWith(origNode.Inputs[0].Id, 1.0f, constEnv) && mappedInputs[1].Shape == outShape)
                {
                    simplified = mappedInputs[1];
                    return true;
                }
                if (IsConstantFilledWith(origNode.Inputs[0].Id, 0.0f, constEnv) ||
                    IsConstantFilledWith(origNode.Inputs[1].Id, 0.0f, constEnv))
                {
                    simplified = outShape.IsScalar
                        ? builder.Constant(0.0f, origNode.Output.Name, origNode.Output.DataType)
                        : builder.ConstantFilled(0.0f, outShape, origNode.Output.Name, origNode.Output.DataType);
                    var zeros = new float[outShape.ElementCount];
                    simplifiedConst = zeros;
                    return true;
                }
                return false;

            case IrOpCode.Div:
                if (IsConstantFilledWith(origNode.Inputs[1].Id, 1.0f, constEnv) && mappedInputs[0].Shape == outShape)
                {
                    simplified = mappedInputs[0];
                    return true;
                }
                return false;

            default:
                return false;
        }
    }

    private static bool IsConstantFilledWith(int origValueId, float expected, Dictionary<int, float[]> constEnv)
    {
        if (!constEnv.TryGetValue(origValueId, out var data) || data.Length == 0)
        {
            return false;
        }

        for (int i = 0; i < data.Length; i++)
        {
            if (data[i] != expected)
            {
                return false;
            }
        }

        return true;
    }
}
