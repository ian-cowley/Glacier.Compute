// <copyright file="CompiledGraphPlan.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Compute.Compiler;

using System;
using System.Collections.Generic;
using Glacier.Compute.Assembler.Hip;
using Glacier.Compute.Assembler.Metal;
using Glacier.Compute.Assembler.Ptx;
using Glacier.Compute.Ir;
using Glacier.Compute.Pipeline;

/// <summary>
/// Configuration options for <see cref="GraphCompiler.Compile"/>.
/// </summary>
public sealed class GraphCompileOptions
{
    /// <summary>Gets or sets whether <see cref="ConstantFoldingPass"/> runs.</summary>
    public bool EnableConstantFolding { get; set; } = true;

    /// <summary>Gets or sets whether <see cref="OperatorFusionPass"/> runs.</summary>
    public bool EnableOperatorFusion { get; set; } = true;

    /// <summary>Gets or sets whether <see cref="DeadCodeEliminationPass"/> runs.</summary>
    public bool EnableDeadCodeElimination { get; set; } = true;

    /// <summary>Gets or sets whether NVIDIA PTX 8.0 assembly is emitted.</summary>
    public bool EmitPtx { get; set; } = true;

    /// <summary>Gets or sets whether SPIR-V 1.6 bytecode is emitted.</summary>
    public bool EmitSpirv { get; set; } = true;

    /// <summary>Gets or sets whether Apple Metal 3.1 MSL shaders are emitted.</summary>
    public bool EmitMsl { get; set; } = true;

    /// <summary>Gets or sets whether AMD HIP C++ shaders are emitted.</summary>
    public bool EmitHip { get; set; } = true;

    /// <summary>Gets or sets the target CUDA SM architecture for PTX emission.</summary>
    public string PtxTargetArch { get; set; } = PtxEmitter.DefaultTargetArch;

    /// <summary>Gets or sets the target AMD GPU architecture for HIP C++ emission.</summary>
    public string HipTargetArch { get; set; } = HipEmitter.DefaultTargetArch;

    /// <summary>Gets or sets the arena alignment in bytes for <see cref="StaticMemoryPlanner"/>.</summary>
    public ulong ArenaAlignmentBytes { get; set; } = StaticMemoryPlanner.DefaultAlignmentBytes;
}

/// <summary>
/// Telemetry summary collected during IR optimization, fusion, and memory planning.
/// </summary>
/// <param name="OriginalNodeCount">Total nodes in the unoptimized input graph.</param>
/// <param name="OptimizedNodeCount">Total nodes in the optimized &amp; fused graph.</param>
/// <param name="ConstantFoldedCount">Number of nodes eliminated via constant folding / algebraic simplification.</param>
/// <param name="DeadNodesRemoved">Number of dead nodes eliminated via DCE.</param>
/// <param name="GemmEpilogueFusions">Count of <see cref="IrOpCode.FusedGemmEpilogue"/> fusions.</param>
/// <param name="ResidualLayerNormFusions">Count of <see cref="IrOpCode.FusedResidualLayerNorm"/> fusions.</param>
/// <param name="ElementwiseChainFusions">Count of <see cref="IrOpCode.FusedElementwiseChain"/> fusions.</param>
/// <param name="PeakArenaBytes">Statically planned peak arena memory in bytes.</param>
/// <param name="NaiveTotalBytes">Unplanned naive sum of tensor allocations in bytes.</param>
public readonly record struct GraphCompileTelemetry(
    int OriginalNodeCount,
    int OptimizedNodeCount,
    int ConstantFoldedCount,
    int DeadNodesRemoved,
    int GemmEpilogueFusions,
    int ResidualLayerNormFusions,
    int ElementwiseChainFusions,
    ulong PeakArenaBytes,
    ulong NaiveTotalBytes);

/// <summary>
/// Represents a single lowered execution step inside a <see cref="CompiledGraphPlan"/>.
/// </summary>
public sealed class CompiledGraphStep
{
    internal CompiledGraphStep(
        int stepIndex,
        IrNode node,
        ComputeKernel kernel,
        Instruction[] loweredInstructions,
        IReadOnlyList<ArenaAllocation?> inputAllocations,
        ArenaAllocation? outputAllocation)
    {
        StepIndex = stepIndex;
        Node = node;
        Kernel = kernel;
        LoweredInstructions = loweredInstructions;
        InputAllocations = inputAllocations;
        OutputAllocation = outputAllocation;
    }

    /// <summary>Gets the 0-based execution step index.</summary>
    public int StepIndex { get; }

    /// <summary>Gets the optimized/fused IR node executed by this step.</summary>
    public IrNode Node { get; }

    /// <summary>Gets the multi-backend <see cref="ComputeKernel"/> (PTX 8.0, SPIR-V 1.6, MSL 3.1, AMD HIP C++).</summary>
    public ComputeKernel Kernel { get; }

    /// <summary>Gets the lowered <see cref="Instruction"/> stream.</summary>
    public IReadOnlyList<Instruction> LoweredInstructions { get; }

    /// <summary>Gets the planned arena allocations for intermediate inputs (null for external inputs/constants).</summary>
    public IReadOnlyList<ArenaAllocation?> InputAllocations { get; }

    /// <summary>Gets the planned arena allocation for this step's output.</summary>
    public ArenaAllocation? OutputAllocation { get; }
}

/// <summary>
/// Full compiled execution plan combining the optimized/fused SSA graph, non-aliasing static arena plan,
/// lowered PTX 8.0 / SPIR-V 1.6 / Metal 3.1 / AMD HIP C++ kernels, and reference equivalence verification.
/// </summary>
public sealed class CompiledGraphPlan
{
    internal CompiledGraphPlan(
        IrGraph originalGraph,
        IrGraph optimizedGraph,
        StaticMemoryPlan memoryPlan,
        IReadOnlyList<CompiledGraphStep> steps,
        string combinedMslLibrary,
        string combinedHipLibrary,
        GraphCompileTelemetry telemetry)
    {
        OriginalGraph = originalGraph;
        OptimizedGraph = optimizedGraph;
        MemoryPlan = memoryPlan;
        Steps = steps;
        CombinedMslLibrary = combinedMslLibrary;
        CombinedHipLibrary = combinedHipLibrary;
        Telemetry = telemetry;
    }

    /// <summary>Gets the original unfused input graph.</summary>
    public IrGraph OriginalGraph { get; }

    /// <summary>Gets the optimized and fused SSA graph.</summary>
    public IrGraph OptimizedGraph { get; }

    /// <summary>Gets the static arena memory plan.</summary>
    public StaticMemoryPlan MemoryPlan { get; }

    /// <summary>Gets the ordered lowered execution steps.</summary>
    public IReadOnlyList<CompiledGraphStep> Steps { get; }

    /// <summary>Gets the complete Metal 3.1 shader library source for all kernels in the compiled graph.</summary>
    public string CombinedMslLibrary { get; }

    /// <summary>Gets the complete AMD HIP C++ shader library source for all kernels in the compiled graph.</summary>
    public string CombinedHipLibrary { get; }

    /// <summary>Gets compilation optimization and memory telemetry.</summary>
    public GraphCompileTelemetry Telemetry { get; }

    /// <summary>
    /// Executes the optimized/fused graph on the CPU via <see cref="IrReferenceEvaluator"/>.
    /// </summary>
    public IrEvaluationResult ExecuteReference(IReadOnlyDictionary<string, float[]> inputs) =>
        IrReferenceEvaluator.Evaluate(OptimizedGraph, inputs);

    /// <summary>
    /// Evaluates both <see cref="OriginalGraph"/> and <see cref="OptimizedGraph"/> on <paramref name="inputs"/>
    /// and verifies elementwise numerical equivalence within <paramref name="tolerance"/>.
    /// </summary>
    public bool VerifyEquivalence(
        IReadOnlyDictionary<string, float[]> inputs,
        float tolerance,
        out float maxAbsoluteError)
    {
        IrEvaluationResult origRes = IrReferenceEvaluator.Evaluate(OriginalGraph, inputs);
        IrEvaluationResult optRes = IrReferenceEvaluator.Evaluate(OptimizedGraph, inputs);

        if (origRes.Outputs.Length != optRes.Outputs.Length)
        {
            maxAbsoluteError = float.PositiveInfinity;
            return false;
        }

        float maxErr = 0.0f;
        for (int o = 0; o < origRes.Outputs.Length; o++)
        {
            float[] a = origRes.Outputs[o];
            float[] b = optRes.Outputs[o];
            if (a.Length != b.Length)
            {
                maxAbsoluteError = float.PositiveInfinity;
                return false;
            }

            for (int i = 0; i < a.Length; i++)
            {
                float err = MathF.Abs(a[i] - b[i]);
                if (float.IsNaN(err) || err > maxErr)
                {
                    maxErr = err;
                }
            }
        }

        maxAbsoluteError = maxErr;
        return !float.IsNaN(maxErr) && maxErr <= tolerance;
    }
}

/// <summary>
/// End-to-end SSA IR compiler driver orchestrating optimization passes, operator fusion,
/// static memory planning, and multi-backend lowering (PTX 8.0, SPIR-V 1.6, Metal 3.1 MSL, AMD HIP C++).
/// </summary>
public static class GraphCompiler
{
    /// <summary>
    /// Compiles an SSA <see cref="IrGraph"/> into a <see cref="CompiledGraphPlan"/>.
    /// </summary>
    public static CompiledGraphPlan Compile(IrGraph graph, GraphCompileOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(graph);
        options ??= new GraphCompileOptions();

        IrGraph original = graph.Clone();
        IrGraph current = graph;

        int foldedCount = 0;
        int deadRemoved = 0;
        int gemmFusions = 0;
        int resLnFusions = 0;
        int elemFusions = 0;

        if (options.EnableDeadCodeElimination)
        {
            var dce1 = new DeadCodeEliminationPass();
            current = dce1.Run(current);
            deadRemoved += dce1.LastRemovedCount;
        }

        if (options.EnableConstantFolding)
        {
            var cf = new ConstantFoldingPass();
            current = cf.Run(current);
            foldedCount += cf.LastFoldedCount;
        }

        if (options.EnableOperatorFusion)
        {
            var fusion = new OperatorFusionPass();
            current = fusion.Run(current);
            gemmFusions = fusion.LastGemmFusions;
            resLnFusions = fusion.LastResidualLayerNormFusions;
            elemFusions = fusion.LastElementwiseChainFusions;
        }

        if (options.EnableDeadCodeElimination)
        {
            var dce2 = new DeadCodeEliminationPass();
            current = dce2.Run(current);
            deadRemoved += dce2.LastRemovedCount;
        }

        var planner = new StaticMemoryPlanner(options.ArenaAlignmentBytes);
        StaticMemoryPlan memoryPlan = planner.Plan(current);

        var steps = new List<CompiledGraphStep>(current.Nodes.Count);
        int stepIdx = 0;
        for (int i = 0; i < current.Nodes.Count; i++)
        {
            IrNode node = current.Nodes[i];
            if (node.OpCode is IrOpCode.Input or IrOpCode.Constant)
            {
                continue;
            }

            Instruction[] instructions = IrBackendLowering.LowerToInstructions(node);
            ComputeKernel kernel = IrBackendLowering.LowerKernel(
                node,
                kernelName: $"{current.Name}_step{stepIdx}_{node.OpCode}",
                ptxTargetArch: options.PtxTargetArch,
                includePtx: options.EmitPtx,
                includeSpirv: options.EmitSpirv,
                includeMsl: options.EmitMsl,
                includeHip: options.EmitHip,
                hipTargetArch: options.HipTargetArch);

            var inAllocs = new ArenaAllocation?[node.Inputs.Count];
            for (int j = 0; j < node.Inputs.Count; j++)
            {
                inAllocs[j] = memoryPlan.TryGetAllocation(node.Inputs[j].Id, out var alloc) ? alloc : null;
            }

            ArenaAllocation? outAlloc = memoryPlan.TryGetAllocation(node.Output.Id, out var oAlloc) ? oAlloc : null;
            steps.Add(new CompiledGraphStep(stepIdx++, node, kernel, instructions, inAllocs, outAlloc));
        }

        string mslLib = options.EmitMsl ? MslEmitter.EmitGraphLibrary(current) : string.Empty;
        string hipLib = options.EmitHip ? HipEmitter.EmitGraphLibrary(current, options.HipTargetArch) : string.Empty;
        var telemetry = new GraphCompileTelemetry(
            OriginalNodeCount: original.Nodes.Count,
            OptimizedNodeCount: current.Nodes.Count,
            ConstantFoldedCount: foldedCount,
            DeadNodesRemoved: deadRemoved,
            GemmEpilogueFusions: gemmFusions,
            ResidualLayerNormFusions: resLnFusions,
            ElementwiseChainFusions: elemFusions,
            PeakArenaBytes: memoryPlan.PeakArenaBytes,
            NaiveTotalBytes: memoryPlan.NaiveTotalBytes);

        return new CompiledGraphPlan(original, current, memoryPlan, steps, mslLib, hipLib, telemetry);
    }
}
