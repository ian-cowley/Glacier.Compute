// <copyright file="IGraphPass.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Compute.Compiler;

using System;
using System.Collections.Generic;
using Glacier.Compute.Ir;

/// <summary>
/// Contract for an immutable SSA IR transformation or optimization pass.
/// </summary>
public interface IGraphPass
{
    /// <summary>Gets the diagnostic name of this compiler pass.</summary>
    string Name { get; }

    /// <summary>
    /// Transforms an input <see cref="IrGraph"/> and returns the resulting <see cref="IrGraph"/>.
    /// </summary>
    IrGraph Run(IrGraph graph);
}

/// <summary>
/// Composes an ordered sequence of <see cref="IGraphPass"/> passes.
/// </summary>
public sealed class GraphPassPipeline
{
    private readonly IReadOnlyList<IGraphPass> _passes;

    /// <summary>
    /// Initializes a new instance of the <see cref="GraphPassPipeline"/> class.
    /// </summary>
    public GraphPassPipeline(params IGraphPass[] passes)
    {
        ArgumentNullException.ThrowIfNull(passes);
        _passes = passes;
    }

    /// <summary>Gets the ordered passes in this pipeline.</summary>
    public IReadOnlyList<IGraphPass> Passes => _passes;

    /// <summary>
    /// Creates the default optimizing compiler pipeline:
    /// <see cref="ConstantFoldingPass"/> -> <see cref="DeadCodeEliminationPass"/> ->
    /// <see cref="OperatorFusionPass"/> -> <see cref="DeadCodeEliminationPass"/>.
    /// </summary>
    public static GraphPassPipeline CreateDefault() =>
        new(
            new ConstantFoldingPass(),
            new DeadCodeEliminationPass(),
            new OperatorFusionPass(),
            new DeadCodeEliminationPass());

    /// <summary>
    /// Executes all configured passes sequentially over <paramref name="graph"/>.
    /// </summary>
    public IrGraph Run(IrGraph graph)
    {
        ArgumentNullException.ThrowIfNull(graph);
        IrGraph current = graph;
        for (int i = 0; i < _passes.Count; i++)
        {
            current = _passes[i].Run(current);
        }

        return current;
    }
}
