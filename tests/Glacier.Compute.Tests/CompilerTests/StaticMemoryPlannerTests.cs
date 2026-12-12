// <copyright file="StaticMemoryPlannerTests.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Compute.Tests.CompilerTests;

using System;
using System.Collections.Generic;
using Glacier.Compute.Compiler;
using Glacier.Compute.Ir;
using Glacier.Compute.Memory;
using Xunit;

public class StaticMemoryPlannerTests
{
    [Fact]
    public void StaticMemoryPlanner_ReusesNonOverlappingBuffers_AndGuaranteesZeroAliasing()
    {
        // Sequential chain of 6 ops producing 4 KB tensors each (naive = 24 KB, optimal reuse = 8 KB!)
        var b = new IrGraphBuilder("chain_reuse");
        IrValue x = b.Input("x", IrShape.Vector(1024)); // 4096 bytes
        IrValue t1 = b.Relu(x, "t1");
        IrValue t2 = b.Tanh(t1, "t2");
        IrValue t3 = b.Sigmoid(t2, "t3");
        IrValue t4 = b.Silu(t3, "t4");
        IrValue t5 = b.Neg(t4, "t5");
        IrValue t6 = b.Abs(t5, "t6");
        IrGraph graph = b.Build(t6);

        var planner = new StaticMemoryPlanner(alignmentBytes: 256);
        StaticMemoryPlan plan = planner.Plan(graph);

        Assert.True(plan.VerifyNoAliasing());
        Assert.Equal(6 * 4096UL, plan.NaiveTotalBytes);
        // Because inputs & outputs of each op are simultaneously live, peak = 2 * 4096 = 8192 bytes!
        Assert.Equal(2 * 4096UL, plan.PeakArenaBytes);
        Assert.True(plan.MemorySavingsBytes >= 16384UL);
        Assert.True(plan.PeakToNaiveRatio < 0.4);

        // Verify t1 and t3 reuse offset 0 since their liveness intervals do not overlap
        ArenaAllocation a1 = plan.GetAllocation(t1.Id);
        ArenaAllocation a2 = plan.GetAllocation(t2.Id);
        ArenaAllocation a3 = plan.GetAllocation(t3.Id);
        Assert.NotEqual(a1.OffsetBytes, a2.OffsetBytes);
        Assert.Equal(a1.OffsetBytes, a3.OffsetBytes);

        // Every offset must be 256-byte aligned
        foreach (ArenaAllocation alloc in plan.Allocations)
        {
            Assert.Equal(0UL, alloc.OffsetBytes % 256UL);
        }
    }

    [Fact]
    public void StaticMemoryPlanner_SimultaneouslyLiveBranchesAndMultipleOutputs_NeverAlias()
    {
        var b = new IrGraphBuilder("parallel_branches");
        IrValue x = b.Input("x", IrShape.Vector(512)); // 2048 bytes
        IrValue left = b.Relu(x, "left");
        IrValue right = b.Tanh(x, "right");
        IrValue merged = b.Add(left, right, "merged");
        IrGraph graph = b.Build(left, merged); // Both 'left' and 'merged' are outputs!

        var planner = new StaticMemoryPlanner(alignmentBytes: 256);
        StaticMemoryPlan plan = planner.Plan(graph);

        Assert.True(plan.VerifyNoAliasing());
        ArenaAllocation aLeft = plan.GetAllocation(left.Id);
        ArenaAllocation aRight = plan.GetAllocation(right.Id);
        ArenaAllocation aMerged = plan.GetAllocation(merged.Id);

        // 'left' (output) and 'right' overlap in time -> must not overlap in memory
        Assert.False(aLeft.OverlapsMemory(aRight));
        // 'left' (output) and 'merged' (output) -> both live through end -> must not overlap
        Assert.False(aLeft.OverlapsMemory(aMerged));
        // 'right' is dead after 'merged', wait: 'merged' reads 'right', so 'right' and 'merged' overlap at step 'merged'!
        Assert.False(aRight.OverlapsMemory(aMerged));
        Assert.Equal(6144UL, plan.PeakArenaBytes);
    }

    [Fact]
    public void StaticMemoryPlanner_BindsIntoDeviceMemoryPool_WithoutCpuDereference()
    {
        var b = new IrGraphBuilder("vram_arena_bind");
        IrValue x = b.Input("x", IrShape.Matrix(16, 16)); // 1024 bytes
        IrValue w = b.Input("w", IrShape.Matrix(16, 16));
        IrValue mm = b.MatMul(x, w);
        IrValue outVal = b.Gelu(mm);
        IrGraph graph = b.Build(outVal);

        StaticMemoryPlan plan = new StaticMemoryPlanner().Plan(graph);
        Assert.True(plan.VerifyNoAliasing());

        // Bind into an external synthetic GPU VRAM arena to prove zero CPU dereference & valid sub-allocation
        IntPtr syntheticVram = new IntPtr(0x0000_6000_0000_0000L);
        using var pool = new DeviceMemoryPool(syntheticVram, 2UL * 1024 * 1024);
        using ArenaLease lease = plan.BindArena(pool);

        Assert.False(lease.BasePointer.IsNull);
        Assert.InRange((long)lease.BasePointer.Address, (long)syntheticVram, (long)syntheticVram + (2L * 1024 * 1024) - 1);

        DevicePointer pMm = lease.GetValuePointer(mm);
        DevicePointer pOut = lease.GetValuePointer(outVal);
        Assert.NotEqual(pMm.Address, pOut.Address);
        Assert.Equal(1024UL, pMm.SizeInBytes);
        Assert.Equal(1024UL, pOut.SizeInBytes);
    }
}
