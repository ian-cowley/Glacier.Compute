// <copyright file="OperatorFusionPass.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Compute.Compiler;

using System;
using System.Collections.Generic;
using System.Collections.Immutable;
using Glacier.Compute.Ir;

/// <summary>
/// Performs vertical and horizontal operator fusion over SSA <see cref="IrGraph"/> instances:
/// <list type="bullet">
/// <item><description><c>MatMul + Bias + GELU/ReLU/SiLU</c> (and <c>MatMul + Bias</c>/<c>MatMul + Activation</c>) -&gt; <see cref="IrOpCode.FusedGemmEpilogue"/></description></item>
/// <item><description><c>LayerNorm + ResidualAdd</c> (both post-norm and pre-norm residual add) -&gt; <see cref="IrOpCode.FusedResidualLayerNorm"/></description></item>
/// <item><description>Maximal convex elementwise DAG chains (&gt;= 2 ops) -&gt; <see cref="IrOpCode.FusedElementwiseChain"/></description></item>
/// </list>
/// </summary>
public sealed class OperatorFusionPass : IGraphPass
{
    /// <inheritdoc/>
    public string Name => nameof(OperatorFusionPass);

    /// <summary>Gets the count of GEMM epilogue fusions applied in the last run.</summary>
    public int LastGemmFusions { get; private set; }

    /// <summary>Gets the count of residual LayerNorm fusions applied in the last run.</summary>
    public int LastResidualLayerNormFusions { get; private set; }

    /// <summary>Gets the count of elementwise chain fusions applied in the last run.</summary>
    public int LastElementwiseChainFusions { get; private set; }

    /// <inheritdoc/>
    public IrGraph Run(IrGraph graph)
    {
        ArgumentNullException.ThrowIfNull(graph);

        LastGemmFusions = 0;
        LastResidualLayerNormFusions = 0;
        LastElementwiseChainFusions = 0;

        // Phase 1: Algebraic / architectural super-op fusions (GEMM+Bias+Epilogue and LayerNorm+ResidualAdd)
        IrGraph afterSuperOps = FuseSuperOps(graph);

        // Phase 2: Maximal convex elementwise chain fusion over remaining unfused elementwise ops
        IrGraph afterElementwise = FuseElementwiseChains(afterSuperOps);

        return afterElementwise;
    }

    private IrGraph FuseSuperOps(IrGraph graph)
    {
        var consumers = graph.BuildConsumerMap();
        var topoOrder = graph.Nodes;
        var topoIndex = new Dictionary<int, int>(topoOrder.Count);
        for (int i = 0; i < topoOrder.Count; i++)
        {
            topoIndex[topoOrder[i].Id] = i;
        }

        // Map from fused node ID -> replacement descriptor on the terminal node of the pattern
        var skipNodeIds = new HashSet<int>();
        var gemmReplacements = new Dictionary<int, (IrNode MatMul, IrValue? Bias, FusedEpilogueKind Epilogue, int OrigOutputValId)>();
        var resLnReplacements = new Dictionary<int, (IrValue X, IrValue Residual, IrValue? Gamma, IrValue? Beta, ResidualLayerNormMode Mode, int Axis, float Epsilon, int OrigOutputValId)>();

        for (int i = 0; i < topoOrder.Count; i++)
        {
            var node = topoOrder[i];
            if (skipNodeIds.Contains(node.Id))
            {
                continue;
            }

            // 1. MatMul + Bias + GELU/ReLU/SiLU -> FusedGemmEpilogue
            if (node.OpCode == IrOpCode.MatMul &&
                !graph.IsOutput(node.Output.Id) &&
                consumers[node.Output.Id].Count == 1)
            {
                IrNode c1 = consumers[node.Output.Id][0];
                if (!skipNodeIds.Contains(c1.Id) && c1.OpCode == IrOpCode.Add)
                {
                    IrValue? bias = GetOtherBinaryInput(c1, node.Output.Id);
                    if (bias is not null &&
                        c1.Output.Shape == node.Output.Shape &&
                        !DependsOn(graph, bias, node.Id))
                    {
                        if (!graph.IsOutput(c1.Output.Id) &&
                            consumers[c1.Output.Id].Count == 1 &&
                            TryGetEpilogueKind(consumers[c1.Output.Id][0].OpCode, out FusedEpilogueKind epilogue))
                        {
                            IrNode c2 = consumers[c1.Output.Id][0];
                            if (!skipNodeIds.Contains(c2.Id))
                            {
                                skipNodeIds.Add(node.Id);
                                skipNodeIds.Add(c1.Id);
                                skipNodeIds.Add(c2.Id);
                                gemmReplacements[c2.Id] = (node, bias, epilogue, c2.Output.Id);
                                LastGemmFusions++;
                                continue;
                            }
                        }

                        // MatMul + Bias (no activation)
                        skipNodeIds.Add(node.Id);
                        skipNodeIds.Add(c1.Id);
                        gemmReplacements[c1.Id] = (node, bias, FusedEpilogueKind.None, c1.Output.Id);
                        LastGemmFusions++;
                        continue;
                    }
                }
                else if (!skipNodeIds.Contains(c1.Id) && TryGetEpilogueKind(c1.OpCode, out FusedEpilogueKind epilogueOnly))
                {
                    skipNodeIds.Add(node.Id);
                    skipNodeIds.Add(c1.Id);
                    gemmReplacements[c1.Id] = (node, null, epilogueOnly, c1.Output.Id);
                    LastGemmFusions++;
                    continue;
                }
            }

            // 2a. LayerNorm + ResidualAdd (PostNormAdd): Add(LayerNorm(x), residual)
            if (node.OpCode == IrOpCode.LayerNorm &&
                !graph.IsOutput(node.Output.Id) &&
                consumers[node.Output.Id].Count == 1)
            {
                IrNode addNode = consumers[node.Output.Id][0];
                if (!skipNodeIds.Contains(addNode.Id) && addNode.OpCode == IrOpCode.Add)
                {
                    IrValue? residual = GetOtherBinaryInput(addNode, node.Output.Id);
                    if (residual is not null &&
                        addNode.Output.Shape == node.Output.Shape &&
                        !DependsOn(graph, residual, node.Id))
                    {
                        IrValue x = node.Inputs[0];
                        IrValue? gamma = node.Inputs.Count > 1 ? node.Inputs[1] : null;
                        IrValue? beta = node.Inputs.Count > 2 ? node.Inputs[2] : null;
                        skipNodeIds.Add(node.Id);
                        skipNodeIds.Add(addNode.Id);
                        resLnReplacements[addNode.Id] = (
                            x,
                            residual,
                            gamma,
                            beta,
                            ResidualLayerNormMode.PostNormAdd,
                            node.Axis,
                            node.Epsilon,
                            addNode.Output.Id);
                        LastResidualLayerNormFusions++;
                        continue;
                    }
                }
            }

            // 2b. ResidualAdd + LayerNorm (PreNormAdd): LayerNorm(Add(x, residual))
            if (node.OpCode == IrOpCode.Add &&
                !graph.IsOutput(node.Output.Id) &&
                consumers[node.Output.Id].Count == 1)
            {
                IrNode lnNode = consumers[node.Output.Id][0];
                if (!skipNodeIds.Contains(lnNode.Id) &&
                    lnNode.OpCode == IrOpCode.LayerNorm &&
                    lnNode.Inputs[0].Id == node.Output.Id &&
                    node.Output.Shape == node.Inputs[0].Shape &&
                    !DependsOn(graph, node.Inputs[0], node.Id))
                {
                    // Ensure gamma/beta do not depend on addNode (always true in valid SSA, checked anyway)
                    bool paramsOk = true;
                    for (int p = 1; p < lnNode.Inputs.Count; p++)
                    {
                        if (DependsOn(graph, lnNode.Inputs[p], node.Id))
                        {
                            paramsOk = false;
                            break;
                        }
                    }

                    if (paramsOk)
                    {
                        IrValue? gamma = lnNode.Inputs.Count > 1 ? lnNode.Inputs[1] : null;
                        IrValue? beta = lnNode.Inputs.Count > 2 ? lnNode.Inputs[2] : null;
                        skipNodeIds.Add(node.Id);
                        skipNodeIds.Add(lnNode.Id);
                        resLnReplacements[lnNode.Id] = (
                            node.Inputs[0],
                            node.Inputs[1],
                            gamma,
                            beta,
                            ResidualLayerNormMode.PreNormAdd,
                            lnNode.Axis,
                            lnNode.Epsilon,
                            lnNode.Output.Id);
                        LastResidualLayerNormFusions++;
                    }
                }
            }
        }

        if (skipNodeIds.Count == 0)
        {
            return graph;
        }

        var builder = new IrGraphBuilder(graph.Name);
        var valueMap = new Dictionary<int, IrValue>(graph.Values.Count);

        for (int i = 0; i < topoOrder.Count; i++)
        {
            var node = topoOrder[i];
            if (gemmReplacements.TryGetValue(node.Id, out var gemm))
            {
                IrValue a = valueMap[gemm.MatMul.Inputs[0].Id];
                IrValue b = valueMap[gemm.MatMul.Inputs[1].Id];
                IrValue? bias = gemm.Bias is not null ? valueMap[gemm.Bias.Id] : null;
                IrValue fused = builder.FusedGemmEpilogue(a, b, bias, gemm.Epilogue, node.Output.Name);
                valueMap[gemm.OrigOutputValId] = fused;
                continue;
            }

            if (resLnReplacements.TryGetValue(node.Id, out var rln))
            {
                IrValue x = valueMap[rln.X.Id];
                IrValue res = valueMap[rln.Residual.Id];
                IrValue? gamma = rln.Gamma is not null ? valueMap[rln.Gamma.Id] : null;
                IrValue? beta = rln.Beta is not null ? valueMap[rln.Beta.Id] : null;
                IrValue fused = builder.FusedResidualLayerNorm(
                    x,
                    res,
                    gamma,
                    beta,
                    rln.Mode,
                    rln.Axis,
                    rln.Epsilon,
                    node.Output.Name);
                valueMap[rln.OrigOutputValId] = fused;
                continue;
            }

            if (skipNodeIds.Contains(node.Id))
            {
                continue;
            }

            var mappedInputs = new IrValue[node.Inputs.Count];
            for (int j = 0; j < node.Inputs.Count; j++)
            {
                mappedInputs[j] = valueMap[node.Inputs[j].Id];
            }

            valueMap[node.Output.Id] = builder.EmitFromNodeTemplate(node, mappedInputs);
        }

        var outputs = new IrValue[graph.Outputs.Count];
        for (int i = 0; i < graph.Outputs.Count; i++)
        {
            outputs[i] = valueMap[graph.Outputs[i].Id];
        }

        return builder.Build(outputs);
    }

    private IrGraph FuseElementwiseChains(IrGraph graph)
    {
        var consumers = graph.BuildConsumerMap();
        var topo = graph.Nodes;
        var topoPos = new Dictionary<int, int>(topo.Count);
        for (int i = 0; i < topo.Count; i++)
        {
            topoPos[topo[i].Id] = i;
        }

        var claimedNodeIds = new HashSet<int>();
        var chainByRootId = new Dictionary<int, List<IrNode>>();

        // Sweep in reverse topological order to form maximal convex elementwise chains
        for (int i = topo.Count - 1; i >= 0; i--)
        {
            IrNode root = topo[i];
            if (claimedNodeIds.Contains(root.Id) || !root.OpCode.IsElementwise() || root.OpCode == IrOpCode.Identity || root.OpCode == IrOpCode.Cast)
            {
                continue;
            }

            var cluster = new List<IrNode> { root };
            var clusterSet = new HashSet<int> { root.Id };
            var workQueue = new Queue<IrNode>();
            EnqueueElementwiseProducers(graph, root, workQueue);

            while (workQueue.Count > 0)
            {
                IrNode candidate = workQueue.Dequeue();
                if (clusterSet.Contains(candidate.Id) || claimedNodeIds.Contains(candidate.Id))
                {
                    continue;
                }

                if (!candidate.OpCode.IsElementwise() || candidate.OpCode == IrOpCode.Identity || candidate.OpCode == IrOpCode.Cast)
                {
                    continue;
                }

                if (graph.IsOutput(candidate.Output.Id))
                {
                    continue;
                }

                if (candidate.Output.Shape != root.Output.Shape || candidate.Output.DataType != root.Output.DataType)
                {
                    continue;
                }

                // Convexity safety: ALL consumers of candidate.Output must belong to clusterSet
                List<IrNode> candConsumers = consumers[candidate.Output.Id];
                bool allConsumersInside = candConsumers.Count > 0;
                for (int c = 0; c < candConsumers.Count; c++)
                {
                    if (!clusterSet.Contains(candConsumers[c].Id))
                    {
                        allConsumersInside = false;
                        break;
                    }
                }

                if (!allConsumersInside)
                {
                    continue;
                }

                clusterSet.Add(candidate.Id);
                cluster.Add(candidate);
                EnqueueElementwiseProducers(graph, candidate, workQueue);
            }

            if (cluster.Count >= 2)
            {
                cluster.Sort((a, b) => topoPos[a.Id].CompareTo(topoPos[b.Id]));
                for (int k = 0; k < cluster.Count; k++)
                {
                    claimedNodeIds.Add(cluster[k].Id);
                }

                chainByRootId[root.Id] = cluster;
                LastElementwiseChainFusions++;
            }
        }

        if (chainByRootId.Count == 0)
        {
            return graph;
        }

        var builder = new IrGraphBuilder(graph.Name);
        var valueMap = new Dictionary<int, IrValue>(graph.Values.Count);

        for (int i = 0; i < topo.Count; i++)
        {
            IrNode node = topo[i];
            if (chainByRootId.TryGetValue(node.Id, out List<IrNode>? cluster))
            {
                IrValue fusedChain = BuildFusedChainNode(graph, builder, cluster, node, valueMap);
                valueMap[node.Output.Id] = fusedChain;
                continue;
            }

            if (claimedNodeIds.Contains(node.Id))
            {
                continue;
            }

            var mappedInputs = new IrValue[node.Inputs.Count];
            for (int j = 0; j < node.Inputs.Count; j++)
            {
                mappedInputs[j] = valueMap[node.Inputs[j].Id];
            }

            valueMap[node.Output.Id] = builder.EmitFromNodeTemplate(node, mappedInputs);
        }

        var outputs = new IrValue[graph.Outputs.Count];
        for (int i = 0; i < graph.Outputs.Count; i++)
        {
            outputs[i] = valueMap[graph.Outputs[i].Id];
        }

        IrGraph fusedGraph = builder.Build(outputs);
        return new DeadCodeEliminationPass().Run(fusedGraph);
    }

    private static IrValue BuildFusedChainNode(
        IrGraph origGraph,
        IrGraphBuilder builder,
        List<IrNode> cluster,
        IrNode root,
        Dictionary<int, IrValue> valueMap)
    {
        var clusterOutputStepIndex = new Dictionary<int, int>(cluster.Count);
        for (int s = 0; s < cluster.Count; s++)
        {
            clusterOutputStepIndex[cluster[s].Output.Id] = s;
        }

        var externalInputs = new List<IrValue>();
        var externalSlotMap = new Dictionary<int, int>();

        int ResolveInputSlot(IrValue origVal)
        {
            if (clusterOutputStepIndex.TryGetValue(origVal.Id, out int stepIdx))
            {
                return stepIdx;
            }

            if (externalSlotMap.TryGetValue(origVal.Id, out int extSlot))
            {
                return extSlot;
            }

            int idx = externalInputs.Count;
            externalInputs.Add(valueMap[origVal.Id]);
            int slot = -1 - idx;
            externalSlotMap[origVal.Id] = slot;
            return slot;
        }

        bool TryGetScalarConstant(IrValue origVal, out float scalar)
        {
            IrNode prod = origGraph.GetNode(origVal.ProducerNodeId);
            if (prod.OpCode == IrOpCode.Constant && prod.Output.Shape.IsScalar && prod.ConstantValues.Length == 1)
            {
                scalar = prod.ConstantValues.Span[0];
                return true;
            }

            scalar = 0.0f;
            return false;
        }

        var steps = ImmutableArray.CreateBuilder<FusedElementwiseStep>(cluster.Count);
        for (int s = 0; s < cluster.Count; s++)
        {
            IrNode stepNode = cluster[s];
            if (stepNode.OpCode.IsUnaryElementwise())
            {
                int leftSlot = ResolveInputSlot(stepNode.Inputs[0]);
                steps.Add(new FusedElementwiseStep(stepNode.OpCode, leftSlot));
            }
            else
            {
                IrValue leftVal = stepNode.Inputs[0];
                IrValue rightVal = stepNode.Inputs[1];

                // If right operand is a scalar constant, inline it cleanly into the step
                if (TryGetScalarConstant(rightVal, out float scalarConst))
                {
                    int leftSlot = ResolveInputSlot(leftVal);
                    steps.Add(new FusedElementwiseStep(stepNode.OpCode, leftSlot, -1, scalarConst, UsesScalarConstant: true));
                }
                else
                {
                    int leftSlot = ResolveInputSlot(leftVal);
                    int rightSlot = ResolveInputSlot(rightVal);
                    steps.Add(new FusedElementwiseStep(stepNode.OpCode, leftSlot, rightSlot));
                }
            }
        }

        return builder.FusedElementwiseChain(
            externalInputs,
            steps.MoveToImmutable(),
            root.Output.Shape,
            root.Output.DataType,
            root.Output.Name);
    }

    private static void EnqueueElementwiseProducers(IrGraph graph, IrNode node, Queue<IrNode> queue)
    {
        for (int j = 0; j < node.Inputs.Count; j++)
        {
            IrNode prod = graph.GetNode(node.Inputs[j].ProducerNodeId);
            queue.Enqueue(prod);
        }
    }

    private static IrValue? GetOtherBinaryInput(IrNode binaryNode, int knownValueId)
    {
        if (binaryNode.Inputs.Count != 2)
        {
            return null;
        }

        if (binaryNode.Inputs[0].Id == knownValueId && binaryNode.Inputs[1].Id != knownValueId)
        {
            return binaryNode.Inputs[1];
        }

        if (binaryNode.Inputs[1].Id == knownValueId && binaryNode.Inputs[0].Id != knownValueId)
        {
            return binaryNode.Inputs[0];
        }

        return null;
    }

    private static bool TryGetEpilogueKind(IrOpCode opCode, out FusedEpilogueKind epilogue)
    {
        switch (opCode)
        {
            case IrOpCode.Relu:
                epilogue = FusedEpilogueKind.Relu;
                return true;
            case IrOpCode.Gelu:
                epilogue = FusedEpilogueKind.Gelu;
                return true;
            case IrOpCode.Silu:
                epilogue = FusedEpilogueKind.Silu;
                return true;
            default:
                epilogue = FusedEpilogueKind.None;
                return false;
        }
    }

    private static bool DependsOn(IrGraph graph, IrValue value, int forbiddenProducerNodeId)
    {
        var visited = new HashSet<int>();
        var stack = new Stack<int>();
        stack.Push(value.ProducerNodeId);

        while (stack.Count > 0)
        {
            int nodeId = stack.Pop();
            if (nodeId == forbiddenProducerNodeId)
            {
                return true;
            }

            if (!visited.Add(nodeId))
            {
                continue;
            }

            IrNode node = graph.GetNode(nodeId);
            for (int j = 0; j < node.Inputs.Count; j++)
            {
                stack.Push(node.Inputs[j].ProducerNodeId);
            }
        }

        return false;
    }
}
