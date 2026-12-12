// <copyright file="StaticMemoryPlanner.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Compute.Compiler;

using System;
using System.Collections.Generic;
using Glacier.Compute.Ir;
using Glacier.Compute.Memory;

/// <summary>
/// Represents a statically planned buffer allocation for an SSA <see cref="IrValue"/> within a contiguous device arena.
/// </summary>
/// <param name="ValueId">The SSA value ID.</param>
/// <param name="ValueName">The symbolic SSA value name.</param>
/// <param name="OffsetBytes">Byte offset from the start of the static arena.</param>
/// <param name="SizeBytes">Exact logical tensor byte size.</param>
/// <param name="AlignedSizeBytes">256-byte (or configured) aligned byte footprint in the arena.</param>
/// <param name="FirstDefStep">Topological step index where the value is produced.</param>
/// <param name="LastUseStep">Topological step index where the value is last consumed (or <c>NodeCount</c> for graph outputs).</param>
public readonly record struct ArenaAllocation(
    int ValueId,
    string ValueName,
    ulong OffsetBytes,
    ulong SizeBytes,
    ulong AlignedSizeBytes,
    int FirstDefStep,
    int LastUseStep)
{
    /// <summary>Gets the exclusive end offset in bytes.</summary>
    public ulong EndOffsetBytes => OffsetBytes + AlignedSizeBytes;

    /// <summary>Returns true if this allocation's liveness interval overlaps another's.</summary>
    public bool OverlapsTime(in ArenaAllocation other) =>
        FirstDefStep <= other.LastUseStep && other.FirstDefStep <= LastUseStep;

    /// <summary>Returns true if this allocation's byte range overlaps another's.</summary>
    public bool OverlapsMemory(in ArenaAllocation other) =>
        OffsetBytes < other.EndOffsetBytes && other.OffsetBytes < EndOffsetBytes;
}

/// <summary>
/// Scoped arena lease backed by a <see cref="DeviceMemoryPool"/>.
/// </summary>
public sealed class ArenaLease : IDisposable
{
    private readonly DeviceMemoryPool _pool;
    private readonly StaticMemoryPlan _plan;
    private DevicePointer _arenaBase;
    private int _disposed;

    internal ArenaLease(DeviceMemoryPool pool, StaticMemoryPlan plan, DevicePointer arenaBase)
    {
        _pool = pool;
        _plan = plan;
        _arenaBase = arenaBase;
    }

    /// <summary>Gets the base device pointer of the allocated static arena.</summary>
    public DevicePointer BasePointer => _arenaBase;

    /// <summary>Resolves the non-aliasing <see cref="DevicePointer"/> for a planned SSA value.</summary>
    public DevicePointer GetValuePointer(IrValue value) => _plan.ResolvePointer(_arenaBase, value.Id);

    /// <summary>Resolves the non-aliasing <see cref="DevicePointer"/> for a planned SSA value ID.</summary>
    public DevicePointer GetValuePointer(int valueId) => _plan.ResolvePointer(_arenaBase, valueId);

    /// <inheritdoc/>
    public void Dispose()
    {
        if (System.Threading.Interlocked.Exchange(ref _disposed, 1) == 0)
        {
            if (!_arenaBase.IsNull)
            {
                _pool.Free(_arenaBase);
                _arenaBase = DevicePointer.Null;
            }
        }
    }
}

/// <summary>
/// Complete static arena layout and peak-memory telemetry produced by <see cref="StaticMemoryPlanner"/>.
/// </summary>
public sealed class StaticMemoryPlan
{
    private readonly Dictionary<int, ArenaAllocation> _allocationsByValueId;

    internal StaticMemoryPlan(
        ulong peakArenaBytes,
        ulong naiveTotalBytes,
        ulong alignmentBytes,
        IReadOnlyList<ArenaAllocation> allocations)
    {
        PeakArenaBytes = peakArenaBytes;
        NaiveTotalBytes = naiveTotalBytes;
        AlignmentBytes = alignmentBytes;
        Allocations = allocations;
        _allocationsByValueId = new Dictionary<int, ArenaAllocation>(allocations.Count);
        for (int i = 0; i < allocations.Count; i++)
        {
            _allocationsByValueId[allocations[i].ValueId] = allocations[i];
        }
    }

    /// <summary>Gets the statically planned peak arena size in bytes (after liveness reuse).</summary>
    public ulong PeakArenaBytes { get; }

    /// <summary>Gets the naive sum of all planned buffer sizes without liveness reuse.</summary>
    public ulong NaiveTotalBytes { get; }

    /// <summary>Gets the byte alignment used for offsets.</summary>
    public ulong AlignmentBytes { get; }

    /// <summary>Gets the total bytes saved via static liveness-based buffer reuse.</summary>
    public ulong MemorySavingsBytes => NaiveTotalBytes >= PeakArenaBytes ? NaiveTotalBytes - PeakArenaBytes : 0;

    /// <summary>Gets the memory compression ratio (<c>PeakArenaBytes / NaiveTotalBytes</c>, or 1.0 if empty).</summary>
    public double PeakToNaiveRatio => NaiveTotalBytes == 0 ? 1.0 : (double)PeakArenaBytes / NaiveTotalBytes;

    /// <summary>Gets all statically planned arena allocations.</summary>
    public IReadOnlyList<ArenaAllocation> Allocations { get; }

    /// <summary>Attempts to look up the arena allocation for an SSA value ID.</summary>
    public bool TryGetAllocation(int valueId, out ArenaAllocation allocation) =>
        _allocationsByValueId.TryGetValue(valueId, out allocation);

    /// <summary>Gets the arena allocation for an SSA value ID.</summary>
    public ArenaAllocation GetAllocation(int valueId) => _allocationsByValueId[valueId];

    /// <summary>
    /// Verifies that no two simultaneously live allocations share overlapping byte ranges.
    /// </summary>
    public bool VerifyNoAliasing()
    {
        for (int i = 0; i < Allocations.Count; i++)
        {
            ArenaAllocation a = Allocations[i];
            for (int j = i + 1; j < Allocations.Count; j++)
            {
                ArenaAllocation b = Allocations[j];
                if (a.OverlapsTime(b) && a.OverlapsMemory(b))
                {
                    return false;
                }
            }
        }

        return true;
    }

    /// <summary>
    /// Allocates the static arena buffer from the specified <see cref="DeviceMemoryPool"/>.
    /// </summary>
    public DevicePointer AllocateArena(DeviceMemoryPool pool)
    {
        ArgumentNullException.ThrowIfNull(pool);
        ulong allocBytes = Math.Max(PeakArenaBytes, AlignmentBytes);
        return pool.Allocate(allocBytes);
    }

    /// <summary>
    /// Allocates and binds a scoped <see cref="ArenaLease"/> from the specified <see cref="DeviceMemoryPool"/>.
    /// </summary>
    public ArenaLease BindArena(DeviceMemoryPool pool)
    {
        DevicePointer basePtr = AllocateArena(pool);
        return new ArenaLease(pool, this, basePtr);
    }

    /// <summary>
    /// Resolves a sub-allocated <see cref="DevicePointer"/> inside <paramref name="arenaBase"/> for <paramref name="valueId"/>.
    /// </summary>
    public DevicePointer ResolvePointer(DevicePointer arenaBase, int valueId)
    {
        if (arenaBase.IsNull)
        {
            throw new ArgumentException("Arena base pointer cannot be null.", nameof(arenaBase));
        }

        ArenaAllocation alloc = _allocationsByValueId[valueId];
        if (alloc.EndOffsetBytes > arenaBase.SizeInBytes)
        {
            throw new InvalidOperationException(
                $"Allocation for %{valueId} ({alloc.OffsetBytes}..{alloc.EndOffsetBytes}) exceeds arena capacity ({arenaBase.SizeInBytes}).");
        }

        return new DevicePointer(arenaBase.Address + (nint)alloc.OffsetBytes, alloc.SizeBytes);
    }
}

/// <summary>
/// Performs static liveness-interval analysis and non-aliasing greedy arena offset packing
/// for SSA <see cref="IrGraph"/> intermediate and output tensors.
/// </summary>
public sealed class StaticMemoryPlanner
{
    /// <summary>Default hardware buffer alignment in bytes (256 bytes).</summary>
    public const ulong DefaultAlignmentBytes = 256;

    /// <summary>Gets the buffer offset alignment in bytes.</summary>
    public ulong AlignmentBytes { get; }

    /// <summary>
    /// Initializes a new instance of the <see cref="StaticMemoryPlanner"/> class.
    /// </summary>
    /// <param name="alignmentBytes">Power-of-two byte alignment for arena offsets (default 256).</param>
    public StaticMemoryPlanner(ulong alignmentBytes = DefaultAlignmentBytes)
    {
        if (alignmentBytes == 0 || (alignmentBytes & (alignmentBytes - 1)) != 0)
        {
            throw new ArgumentOutOfRangeException(nameof(alignmentBytes), "Alignment must be a positive power of two.");
        }

        AlignmentBytes = alignmentBytes;
    }

    /// <summary>
    /// Computes exact liveness intervals <c>[FirstDefStep, LastUseStep]</c> and assigns non-aliasing
    /// static arena offsets for all computed tensors in <paramref name="graph"/>.
    /// </summary>
    /// <param name="graph">The SSA IR graph to plan.</param>
    /// <param name="includeConstants">Whether to include materialized <see cref="IrOpCode.Constant"/> tensors in the arena.</param>
    public StaticMemoryPlan Plan(IrGraph graph, bool includeConstants = false)
    {
        ArgumentNullException.ThrowIfNull(graph);

        var nodes = graph.Nodes;
        int n = nodes.Count;

        var defStep = new Dictionary<int, int>(n);
        var lastUse = new Dictionary<int, int>(n);
        var candidates = new List<IrValue>(n);

        for (int step = 0; step < n; step++)
        {
            IrNode node = nodes[step];
            for (int j = 0; j < node.Inputs.Count; j++)
            {
                int inId = node.Inputs[j].Id;
                if (lastUse.TryGetValue(inId, out int existingEnd))
                {
                    if (step > existingEnd)
                    {
                        lastUse[inId] = step;
                    }
                }
            }

            if (node.OpCode == IrOpCode.Input)
            {
                continue;
            }

            if (node.OpCode == IrOpCode.Constant && !includeConstants)
            {
                continue;
            }

            for (int o = 0; o < node.Outputs.Count; o++)
            {
                IrValue val = node.Outputs[o];
                defStep[val.Id] = step;
                lastUse[val.Id] = step;
                candidates.Add(val);
            }
        }

        // Graph outputs remain live through the end of execution so they never alias any intermediate or each other
        for (int i = 0; i < graph.Outputs.Count; i++)
        {
            int outId = graph.Outputs[i].Id;
            if (lastUse.ContainsKey(outId))
            {
                lastUse[outId] = n;
            }
        }

        // Sort largest-first (greedy-by-size) for tightest packing, breaking ties deterministically
        candidates.Sort((a, b) =>
        {
            int cmp = b.ByteSize.CompareTo(a.ByteSize);
            if (cmp != 0) return cmp;
            cmp = defStep[a.Id].CompareTo(defStep[b.Id]);
            return cmp != 0 ? cmp : a.Id.CompareTo(b.Id);
        });

        var placed = new List<ArenaAllocation>(candidates.Count);
        ulong peakBytes = 0;
        ulong naiveTotal = 0;

        for (int i = 0; i < candidates.Count; i++)
        {
            IrValue val = candidates[i];
            ulong rawSize = Math.Max(1UL, val.ByteSize);
            ulong alignedSize = AlignUp(rawSize, AlignmentBytes);
            naiveTotal += alignedSize;

            int start = defStep[val.Id];
            int end = lastUse[val.Id];

            // Collect conflicting byte intervals among already-placed allocations overlapping in time
            var conflicts = new List<(ulong Start, ulong End)>();
            for (int p = 0; p < placed.Count; p++)
            {
                ArenaAllocation other = placed[p];
                if (start <= other.LastUseStep && other.FirstDefStep <= end)
                {
                    conflicts.Add((other.OffsetBytes, other.EndOffsetBytes));
                }
            }

            conflicts.Sort((x, y) => x.Start.CompareTo(y.Start));

            ulong chosenOffset = 0;
            for (int c = 0; c < conflicts.Count; c++)
            {
                (ulong cStart, ulong cEnd) = conflicts[c];
                if (chosenOffset + alignedSize <= cStart)
                {
                    break;
                }

                if (chosenOffset < cEnd)
                {
                    chosenOffset = AlignUp(cEnd, AlignmentBytes);
                }
            }

            var alloc = new ArenaAllocation(
                val.Id,
                val.Name,
                chosenOffset,
                val.ByteSize,
                alignedSize,
                start,
                end);
            placed.Add(alloc);

            if (alloc.EndOffsetBytes > peakBytes)
            {
                peakBytes = alloc.EndOffsetBytes;
            }
        }

        // Return allocations sorted deterministically by FirstDefStep then ValueId
        placed.Sort((a, b) =>
        {
            int cmp = a.FirstDefStep.CompareTo(b.FirstDefStep);
            return cmp != 0 ? cmp : a.ValueId.CompareTo(b.ValueId);
        });

        var plan = new StaticMemoryPlan(peakBytes, naiveTotal, AlignmentBytes, placed);
        if (!plan.VerifyNoAliasing())
        {
            throw new InvalidOperationException("Internal error: StaticMemoryPlanner generated overlapping live allocations.");
        }

        return plan;
    }

    private static ulong AlignUp(ulong value, ulong alignment) => (value + (alignment - 1)) & ~(alignment - 1);
}
