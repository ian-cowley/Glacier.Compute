// <copyright file="CompilerAndIrBenchmarks.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Compute.Benchmarks;

using System;
using BenchmarkDotNet.Attributes;
using Glacier.Compute.Assembler.Hip;
using Glacier.Compute.Assembler.Metal;
using Glacier.Compute.Compiler;
using Glacier.Compute.Ir;
using Glacier.Compute.Pipeline;

[MemoryDiagnoser]
public class CompilerAndIrBenchmarks
{
    private IrGraph _transformerGraph = null!;
    private IrGraph _foldedGraph = null!;
    private IrGraph _fusedGraph = null!;
    private IrNode _gemmNode = null!;
    private IrNode _resLnNode = null!;
    private OperatorFusionPass _fusionPass = null!;
    private StaticMemoryPlanner _memoryPlanner = null!;
    private GraphCompileOptions _compileOptions = null!;

    [GlobalSetup]
    public void Setup()
    {
        var b = new IrGraphBuilder("transformer_ffn_bench");
        IrValue x = b.Input("x", IrShape.Matrix(16, 64));
        IrValue w1 = b.Input("w1", IrShape.Matrix(64, 128));
        IrValue b1 = b.Input("b1", IrShape.Vector(128));
        IrValue w2 = b.Input("w2", IrShape.Matrix(128, 64));
        IrValue b2 = b.Input("b2", IrShape.Vector(64));
        IrValue gamma = b.Input("gamma", IrShape.Vector(64));
        IrValue beta = b.Input("beta", IrShape.Vector(64));

        // Dead branch pruned by DCE
        _ = b.Tanh(b.Mul(x, b.Constant(2.0f, "dead_scale")));

        // MatMul + Bias + GELU -> FusedGemmEpilogue(Gelu)
        IrValue hidden = b.Gelu(b.Add(b.MatMul(x, w1), b1));
        // MatMul + Bias -> FusedGemmEpilogue(None)
        IrValue proj = b.Add(b.MatMul(hidden, w2), b2);
        // LayerNorm + ResidualAdd -> FusedResidualLayerNorm
        IrValue resLn = b.Add(b.LayerNorm(proj, gamma, beta, axis: -1, epsilon: 1e-5f), x);
        // Elementwise tail -> FusedElementwiseChain
        IrValue scaled = b.Mul(resLn, b.Constant(0.5f, "half"));
        IrValue shifted = b.Add(scaled, b.Constant(0.1f, "shift"));
        IrValue output = b.Silu(shifted);

        _transformerGraph = b.Build(output);
        _foldedGraph = new ConstantFoldingPass().Run(new DeadCodeEliminationPass().Run(_transformerGraph));
        _fusionPass = new OperatorFusionPass();
        _fusedGraph = _fusionPass.Run(_foldedGraph);
        _memoryPlanner = new StaticMemoryPlanner();
        _compileOptions = new GraphCompileOptions();

        foreach (IrNode node in _fusedGraph.Nodes)
        {
            if (node.OpCode == IrOpCode.FusedGemmEpilogue && node.Epilogue == FusedEpilogueKind.Gelu)
            {
                _gemmNode = node;
            }
            else if (node.OpCode == IrOpCode.FusedResidualLayerNorm)
            {
                _resLnNode = node;
            }
        }
    }

    [Benchmark]
    public IrGraph OperatorFusion_TransformerBlock()
    {
        return _fusionPass.Run(_foldedGraph);
    }

    [Benchmark]
    public StaticMemoryPlan StaticMemoryPlanner_PlanFused()
    {
        return _memoryPlanner.Plan(_fusedGraph);
    }

    [Benchmark]
    public CompiledGraphPlan GraphCompiler_FullEndToEnd_PtxSpirvMsl()
    {
        return GraphCompiler.Compile(_transformerGraph, _compileOptions);
    }

    [Benchmark]
    public string MslEmitter_FusedGemmEpilogue()
    {
        return MslEmitter.EmitFusedGemmEpilogue("gemm_gelu", FusedEpilogueKind.Gelu, hasBias: true);
    }

    [Benchmark]
    public string MslEmitter_FusedResidualLayerNorm()
    {
        return MslEmitter.EmitFusedResidualLayerNorm("res_ln", ResidualLayerNormMode.PostNormAdd);
    }

    [Benchmark]
    public string HipEmitter_FusedGemmEpilogue()
    {
        return HipEmitter.EmitFusedGemmEpilogue("hip_gemm_gelu", FusedEpilogueKind.Gelu, hasBias: true);
    }

    [Benchmark]
    public string HipEmitter_FusedResidualLayerNorm()
    {
        return HipEmitter.EmitFusedResidualLayerNorm("hip_res_ln", ResidualLayerNormMode.PostNormAdd);
    }

    [Benchmark]
    public ComputeKernel LowerFusedGemm_PtxSpirvMslHip()
    {
        return IrBackendLowering.LowerKernel(_gemmNode);
    }

    [Benchmark]
    public ComputeKernel LowerFusedResLayerNorm_PtxSpirvMslHip()
    {
        return IrBackendLowering.LowerKernel(_resLnNode);
    }
}
