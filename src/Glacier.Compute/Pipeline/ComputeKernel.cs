// <copyright file="ComputeKernel.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Compute.Pipeline;

using System;
using Glacier.Compute.Assembler;

/// <summary>
/// Compiled compute kernel container containing cross-backend bytecode representations.
/// </summary>
public sealed class ComputeKernel
{
    /// <summary>Gets the unique name of this kernel.</summary>
    public string Name { get; }

    /// <summary>Gets the target shader stage.</summary>
    public ShaderStage Stage { get; }

    /// <summary>Gets the NVIDIA PTX 8.0 assembly text, if built.</summary>
    public string? PtxAssembly { get; }

    /// <summary>Gets the SPIR-V 1.6 binary bytecode, if built.</summary>
    public ReadOnlyMemory<byte>? SpirvBytecode { get; }

    /// <summary>Gets the DirectX Container (DXBC) containing DXIL bitcode, if built.</summary>
    public ReadOnlyMemory<byte>? DxilContainer { get; }

    /// <summary>Gets the Apple Metal Shading Language (MSL 3.1) source, if built.</summary>
    public string? MslSource { get; }

    /// <summary>Gets the AMD HIP C++ source, if built.</summary>
    public string? HipSource { get; }

    /// <summary>
    /// Initializes a new instance of the <see cref="ComputeKernel"/> class.
    /// </summary>
    public ComputeKernel(
        string name,
        ShaderStage stage,
        string? ptxAssembly,
        ReadOnlyMemory<byte>? spirvBytecode,
        ReadOnlyMemory<byte>? dxilContainer)
        : this(name, stage, ptxAssembly, spirvBytecode, dxilContainer, mslSource: null, hipSource: null)
    {
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="ComputeKernel"/> class including optional Metal 3.1 source.
    /// </summary>
    public ComputeKernel(
        string name,
        ShaderStage stage,
        string? ptxAssembly,
        ReadOnlyMemory<byte>? spirvBytecode,
        ReadOnlyMemory<byte>? dxilContainer,
        string? mslSource)
        : this(name, stage, ptxAssembly, spirvBytecode, dxilContainer, mslSource, hipSource: null)
    {
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="ComputeKernel"/> class including optional Metal 3.1 MSL and AMD HIP C++ sources.
    /// </summary>
    public ComputeKernel(
        string name,
        ShaderStage stage,
        string? ptxAssembly,
        ReadOnlyMemory<byte>? spirvBytecode,
        ReadOnlyMemory<byte>? dxilContainer,
        string? mslSource,
        string? hipSource)
    {
        Name = name;
        Stage = stage;
        PtxAssembly = ptxAssembly;
        SpirvBytecode = spirvBytecode;
        DxilContainer = dxilContainer;
        MslSource = mslSource;
        HipSource = hipSource;
    }
}
