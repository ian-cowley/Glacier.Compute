// <copyright file="IrGraph.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Compute.Ir;

using System;
using System.Collections.Generic;
using System.Collections.Immutable;
using System.Text;

/// <summary>
/// Immutable SSA computational graph containing typed <see cref="IrNode"/> operations and <see cref="IrValue"/> edges.
/// </summary>
public sealed class IrGraph
{
    private readonly Dictionary<int, IrNode> _nodeById;
    private readonly Dictionary<int, IrValue> _valueById;
    private readonly HashSet<int> _outputValueIds;

    /// <summary>Gets the name of this compute graph.</summary>
    public string Name { get; }

    /// <summary>Gets the ordered nodes in this graph (in topological order).</summary>
    public IReadOnlyList<IrNode> Nodes { get; }

    /// <summary>Gets the external input values of this graph.</summary>
    public IReadOnlyList<IrValue> Inputs { get; }

    /// <summary>Gets the terminal output values of this graph.</summary>
    public IReadOnlyList<IrValue> Outputs { get; }

    /// <summary>Gets all SSA values defined in this graph.</summary>
    public IReadOnlyDictionary<int, IrValue> Values => _valueById;

    internal IrGraph(
        string name,
        IReadOnlyList<IrNode> nodes,
        IReadOnlyList<IrValue> inputs,
        IReadOnlyList<IrValue> outputs)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        ArgumentNullException.ThrowIfNull(nodes);
        ArgumentNullException.ThrowIfNull(inputs);
        ArgumentNullException.ThrowIfNull(outputs);

        Name = name;
        _nodeById = new Dictionary<int, IrNode>(nodes.Count);
        _valueById = new Dictionary<int, IrValue>(nodes.Count);

        for (int i = 0; i < nodes.Count; i++)
        {
            var node = nodes[i];
            if (!_nodeById.TryAdd(node.Id, node))
            {
                throw new InvalidOperationException($"Duplicate IR node ID {node.Id}.");
            }

            for (int o = 0; o < node.Outputs.Count; o++)
            {
                var val = node.Outputs[o];
                if (val.ProducerNodeId != node.Id)
                {
                    throw new InvalidOperationException($"Value %{val.Id} claims producer {val.ProducerNodeId}, expected {node.Id}.");
                }

                if (!_valueById.TryAdd(val.Id, val))
                {
                    throw new InvalidOperationException($"Duplicate IR value ID %{val.Id}.");
                }
            }
        }

        Inputs = inputs;
        Outputs = outputs;
        _outputValueIds = new HashSet<int>(outputs.Count);
        for (int i = 0; i < outputs.Count; i++)
        {
            _outputValueIds.Add(outputs[i].Id);
        }

        Nodes = TopologicalSort(nodes, _nodeById);
        Validate();
    }

    /// <summary>Looks up a node by its unique ID.</summary>
    public IrNode GetNode(int nodeId) => _nodeById[nodeId];

    /// <summary>Attempts to look up a node by its unique ID.</summary>
    public bool TryGetNode(int nodeId, out IrNode? node) => _nodeById.TryGetValue(nodeId, out node);

    /// <summary>Looks up an SSA value by its unique ID.</summary>
    public IrValue GetValue(int valueId) => _valueById[valueId];

    /// <summary>Attempts to look up an SSA value by its unique ID.</summary>
    public bool TryGetValue(int valueId, out IrValue? value) => _valueById.TryGetValue(valueId, out value);

    /// <summary>Returns whether the specified value ID is a graph output.</summary>
    public bool IsOutput(int valueId) => _outputValueIds.Contains(valueId);

    /// <summary>Returns all consumer nodes that read the specified SSA value.</summary>
    public IReadOnlyList<IrNode> GetConsumers(int valueId)
    {
        var consumers = new List<IrNode>();
        for (int i = 0; i < Nodes.Count; i++)
        {
            var node = Nodes[i];
            for (int j = 0; j < node.Inputs.Count; j++)
            {
                if (node.Inputs[j].Id == valueId)
                {
                    consumers.Add(node);
                    break;
                }
            }
        }

        return consumers;
    }

    /// <summary>Returns a map from each SSA value ID to its list of consumer nodes.</summary>
    public Dictionary<int, List<IrNode>> BuildConsumerMap()
    {
        var map = new Dictionary<int, List<IrNode>>(_valueById.Count);
        foreach (int id in _valueById.Keys)
        {
            map[id] = new List<IrNode>();
        }

        for (int i = 0; i < Nodes.Count; i++)
        {
            var node = Nodes[i];
            var seenInNode = new HashSet<int>();
            for (int j = 0; j < node.Inputs.Count; j++)
            {
                int inId = node.Inputs[j].Id;
                if (seenInNode.Add(inId) && map.TryGetValue(inId, out var list))
                {
                    list.Add(node);
                }
            }
        }

        return map;
    }

    /// <summary>
    /// Validates SSA graph invariants: single definition, defined-before-use topological ordering, and valid outputs.
    /// </summary>
    public void Validate()
    {
        var definedValues = new HashSet<int>(_valueById.Count);

        for (int i = 0; i < Nodes.Count; i++)
        {
            var node = Nodes[i];
            for (int j = 0; j < node.Inputs.Count; j++)
            {
                var input = node.Inputs[j];
                if (!_valueById.TryGetValue(input.Id, out var registered) || !ReferenceEquals(registered, input))
                {
                    throw new InvalidOperationException(
                        $"Node {node.Id} ({node.Name}) references foreign or unregistered input %{input.Id}.");
                }

                if (!definedValues.Contains(input.Id))
                {
                    throw new InvalidOperationException(
                        $"SSA dominance violation: Node {node.Id} ({node.Name}) consumes %{input.Id} before its definition.");
                }
            }

            for (int o = 0; o < node.Outputs.Count; o++)
            {
                definedValues.Add(node.Outputs[o].Id);
            }
        }

        for (int i = 0; i < Inputs.Count; i++)
        {
            if (!_valueById.ContainsKey(Inputs[i].Id))
            {
                throw new InvalidOperationException($"Graph input %{Inputs[i].Id} is not present in graph values.");
            }
        }

        for (int i = 0; i < Outputs.Count; i++)
        {
            if (!_valueById.ContainsKey(Outputs[i].Id))
            {
                throw new InvalidOperationException($"Graph output %{Outputs[i].Id} is not present in graph values.");
            }
        }
    }

    /// <summary>
    /// Creates a deep structural copy of this graph using a fresh <see cref="IrGraphBuilder"/>.
    /// </summary>
    public IrGraph Clone(string? newName = null)
    {
        var builder = new IrGraphBuilder(newName ?? Name);
        var valueMap = new Dictionary<int, IrValue>(_valueById.Count);

        for (int i = 0; i < Nodes.Count; i++)
        {
            var node = Nodes[i];
            var mappedInputs = new IrValue[node.Inputs.Count];
            for (int j = 0; j < node.Inputs.Count; j++)
            {
                mappedInputs[j] = valueMap[node.Inputs[j].Id];
            }

            IrValue clonedOut = builder.EmitFromNodeTemplate(node, mappedInputs);
            valueMap[node.Output.Id] = clonedOut;
        }

        var outputs = new IrValue[Outputs.Count];
        for (int i = 0; i < Outputs.Count; i++)
        {
            outputs[i] = valueMap[Outputs[i].Id];
        }

        return builder.Build(outputs);
    }

    /// <summary>Returns nodes in deterministic topological order (Kahn's algorithm).</summary>
    public IReadOnlyList<IrNode> TopologicalSort() => Nodes;

    private static ImmutableArray<IrNode> TopologicalSort(
        IReadOnlyList<IrNode> nodes,
        Dictionary<int, IrNode> nodeById)
    {
        if (nodes.Count == 0)
        {
            return ImmutableArray<IrNode>.Empty;
        }

        var inDegree = new Dictionary<int, int>(nodes.Count);
        var adj = new Dictionary<int, List<int>>(nodes.Count);
        var orderIndex = new Dictionary<int, int>(nodes.Count);

        for (int i = 0; i < nodes.Count; i++)
        {
            int id = nodes[i].Id;
            inDegree[id] = 0;
            adj[id] = new List<int>();
            orderIndex[id] = i;
        }

        for (int i = 0; i < nodes.Count; i++)
        {
            var node = nodes[i];
            var uniqueProducers = new HashSet<int>();
            for (int j = 0; j < node.Inputs.Count; j++)
            {
                int prodNodeId = node.Inputs[j].ProducerNodeId;
                if (!nodeById.ContainsKey(prodNodeId))
                {
                    throw new InvalidOperationException($"Missing producer node {prodNodeId} for input %{node.Inputs[j].Id}.");
                }

                if (prodNodeId == node.Id)
                {
                    throw new InvalidOperationException($"Self-loop detected on IR node {node.Id}.");
                }

                if (uniqueProducers.Add(prodNodeId))
                {
                    adj[prodNodeId].Add(node.Id);
                    inDegree[node.Id]++;
                }
            }
        }

        // Priority queue keyed by original insertion order preserves builder ordering when unconstrained.
        var ready = new PriorityQueue<IrNode, int>();
        for (int i = 0; i < nodes.Count; i++)
        {
            if (inDegree[nodes[i].Id] == 0)
            {
                ready.Enqueue(nodes[i], orderIndex[nodes[i].Id]);
            }
        }

        var sorted = ImmutableArray.CreateBuilder<IrNode>(nodes.Count);
        while (ready.TryDequeue(out var current, out _))
        {
            sorted.Add(current);
            List<int> dependents = adj[current.Id];
            for (int i = 0; i < dependents.Count; i++)
            {
                int depId = dependents[i];
                int deg = --inDegree[depId];
                if (deg == 0)
                {
                    ready.Enqueue(nodeById[depId], orderIndex[depId]);
                }
            }
        }

        if (sorted.Count != nodes.Count)
        {
            throw new InvalidOperationException("Cycle detected in IR graph; SSA graphs must be acyclic.");
        }

        return sorted.MoveToImmutable();
    }

    /// <summary>Formats a human-readable textual dump of the SSA graph.</summary>
    public string ToDebugString()
    {
        var sb = new StringBuilder();
        sb.Append("graph ").Append(Name).AppendLine(" {");
        for (int i = 0; i < Nodes.Count; i++)
        {
            sb.Append("  ").AppendLine(Nodes[i].ToString());
        }

        sb.Append("  return ");
        for (int i = 0; i < Outputs.Count; i++)
        {
            if (i > 0)
            {
                sb.Append(", ");
            }

            sb.Append('%').Append(Outputs[i].Id);
        }

        sb.AppendLine();
        sb.Append('}');
        return sb.ToString();
    }
}
