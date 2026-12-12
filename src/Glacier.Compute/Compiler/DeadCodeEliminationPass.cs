// <copyright file="DeadCodeEliminationPass.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Compute.Compiler;

using System;
using System.Collections.Generic;
using Glacier.Compute.Ir;

/// <summary>
/// Eliminates unreachable SSA nodes and unused constants whose outputs do not contribute to any graph output.
/// </summary>
public sealed class DeadCodeEliminationPass : IGraphPass
{
    private readonly bool _pruneUnusedInputs;

    /// <summary>
    /// Initializes a new instance of the <see cref="DeadCodeEliminationPass"/> class.
    /// </summary>
    /// <param name="pruneUnusedInputs">If true, unreferenced graph inputs are also removed; defaults to false to preserve input signatures.</param>
    public DeadCodeEliminationPass(bool pruneUnusedInputs = false)
    {
        _pruneUnusedInputs = pruneUnusedInputs;
    }

    /// <inheritdoc/>
    public string Name => nameof(DeadCodeEliminationPass);

    /// <summary>Gets the number of dead nodes removed in the last run.</summary>
    public int LastRemovedCount { get; private set; }

    /// <inheritdoc/>
    public IrGraph Run(IrGraph graph)
    {
        ArgumentNullException.ThrowIfNull(graph);

        var liveNodeIds = new HashSet<int>();
        var queue = new Queue<IrNode>();

        for (int i = 0; i < graph.Outputs.Count; i++)
        {
            var prodNode = graph.GetNode(graph.Outputs[i].ProducerNodeId);
            if (liveNodeIds.Add(prodNode.Id))
            {
                queue.Enqueue(prodNode);
            }
        }

        while (queue.Count > 0)
        {
            var current = queue.Dequeue();
            for (int j = 0; j < current.Inputs.Count; j++)
            {
                var prod = graph.GetNode(current.Inputs[j].ProducerNodeId);
                if (liveNodeIds.Add(prod.Id))
                {
                    queue.Enqueue(prod);
                }
            }
        }

        if (!_pruneUnusedInputs)
        {
            for (int i = 0; i < graph.Nodes.Count; i++)
            {
                if (graph.Nodes[i].OpCode == IrOpCode.Input)
                {
                    liveNodeIds.Add(graph.Nodes[i].Id);
                }
            }
        }

        var builder = new IrGraphBuilder(graph.Name);
        var valueMap = new Dictionary<int, IrValue>(liveNodeIds.Count);
        int removed = 0;

        for (int i = 0; i < graph.Nodes.Count; i++)
        {
            var node = graph.Nodes[i];
            if (!liveNodeIds.Contains(node.Id))
            {
                removed++;
                continue;
            }

            var mappedInputs = new IrValue[node.Inputs.Count];
            for (int j = 0; j < node.Inputs.Count; j++)
            {
                mappedInputs[j] = valueMap[node.Inputs[j].Id];
            }

            valueMap[node.Output.Id] = builder.EmitFromNodeTemplate(node, mappedInputs);
        }

        LastRemovedCount = removed;

        var newOutputs = new IrValue[graph.Outputs.Count];
        for (int i = 0; i < graph.Outputs.Count; i++)
        {
            newOutputs[i] = valueMap[graph.Outputs[i].Id];
        }

        return builder.Build(newOutputs);
    }
}
