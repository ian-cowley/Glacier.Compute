// <copyright file="DxbcContainerBuilder.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Compute.Assembler.Dxbc;

using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Security.Cryptography;

/// <summary>
/// Pure C# DirectX Container (DXBC) packager for precompiled shader chunks and container inspection.
/// Note: Retail D3D12 execution of SM 6.0+ DXIL requires external <c>dxil.dll</c> validator signing unless
/// D3D12 experimental shader models Developer Mode is active; this builder writes an unsigned MD5 digest
/// over container payload bytes (<c>offset 20..end</c>) for structural integrity checks.
/// </summary>
public sealed class DxbcContainerBuilder
{
    /// <summary>DXBC container magic number ('DXBC' = 0x43425844).</summary>
    public const uint MagicFourCc = 0x43425844;

    private readonly List<DxbcChunk> _chunks = new();

    /// <summary>
    /// Adds a chunk to the container.
    /// </summary>
    public DxbcContainerBuilder AddChunk(DxbcChunk chunk)
    {
        ArgumentNullException.ThrowIfNull(chunk);
        _chunks.Add(chunk);
        return this;
    }

    /// <summary>
    /// Builds the complete DXBC container byte array.
    /// </summary>
    public byte[] Build()
    {
        if (_chunks.Count == 0)
        {
            throw new InvalidOperationException("Cannot build DXBC container with zero chunks.");
        }

        int headerSize = 32 + (_chunks.Count * 4);

        int totalSize = headerSize;
        for (int i = 0; i < _chunks.Count; i++)
        {
            totalSize += 8 + _chunks[i].Data.Length;
        }

        byte[] buffer = new byte[totalSize];
        Span<byte> span = buffer;

        // 1-5. Magic 'DXBC', zero-initialized 16-byte digest placeholder, Version (1), Total Size, Chunk Count
        BinaryPrimitives.WriteUInt32LittleEndian(span[0..4], MagicFourCc);
        BinaryPrimitives.WriteUInt32LittleEndian(span[20..24], 1u);
        BinaryPrimitives.WriteUInt32LittleEndian(span[24..28], (uint)totalSize);
        BinaryPrimitives.WriteUInt32LittleEndian(span[28..32], (uint)_chunks.Count);

        // 6-7. Chunk offset table and chunk payloads
        int currentChunkOffset = headerSize;
        for (int i = 0; i < _chunks.Count; i++)
        {
            var chunk = _chunks[i];
            BinaryPrimitives.WriteUInt32LittleEndian(span.Slice(32 + (i * 4), 4), (uint)currentChunkOffset);
            BinaryPrimitives.WriteUInt32LittleEndian(span.Slice(currentChunkOffset, 4), chunk.FourCc);
            BinaryPrimitives.WriteUInt32LittleEndian(span.Slice(currentChunkOffset + 4, 4), (uint)chunk.Data.Length);
            chunk.Data.CopyTo(span.Slice(currentChunkOffset + 8));
            currentChunkOffset += 8 + chunk.Data.Length;
        }

        // 8. Compute unsigned integrity digest over container body (byte 20 onwards)
        MD5.HashData(span[20..], span.Slice(4, 16));

        return buffer;
    }

    /// <summary>
    /// Quarantined entry point: throws <see cref="NotSupportedException"/> because direct LLVM 3.7 DXIL synthesis
    /// from <see cref="Instruction"/> streams requires external DXC compilation and <c>dxil.dll</c> signing.
    /// Use <see cref="PackagePrecompiledShader"/> to package precompiled LLVM bitcode blobs.
    /// </summary>
    /// <exception cref="NotSupportedException">Always thrown.</exception>
    public static ReadOnlyMemory<byte> BuildComputeShader(ShaderStage stage, ReadOnlySpan<Instruction> instructions)
    {
        var dxilChunk = DxilChunkEmitter.CreateDxilChunk(stage, instructions);
        var psv0Chunk = DxilChunkEmitter.CreatePsv0Chunk(stage, threadsX: 64, threadsY: 1, threadsZ: 1);

        var builder = new DxbcContainerBuilder();
        builder.AddChunk(dxilChunk);
        builder.AddChunk(psv0Chunk);
        return builder.Build();
    }

    /// <summary>
    /// Packages a precompiled LLVM 3.7 DXIL bitcode blob and PSV0 metadata chunk into a DXBC container.
    /// </summary>
    public static ReadOnlyMemory<byte> PackagePrecompiledShader(
        ShaderStage stage,
        ReadOnlySpan<byte> precompiledBitcode,
        uint threadsX = 64,
        uint threadsY = 1,
        uint threadsZ = 1)
    {
        DxilChunkEmitter.ValidateBitcodeHeader(precompiledBitcode);

        const int headerSize = 32 + (2 * 4); // 40 bytes
        int alignedBitcodeLen = (precompiledBitcode.Length + 3) & ~3;
        int dxilPayloadLen = 16 + alignedBitcodeLen;
        const int psvPayloadLen = 32;

        int dxilChunkOffset = headerSize;
        int psvChunkOffset = dxilChunkOffset + 8 + dxilPayloadLen;
        int totalSize = psvChunkOffset + 8 + psvPayloadLen;

        byte[] buffer = new byte[totalSize];
        Span<byte> span = buffer;

        BinaryPrimitives.WriteUInt32LittleEndian(span[0..4], MagicFourCc);
        BinaryPrimitives.WriteUInt32LittleEndian(span[20..24], 1u);
        BinaryPrimitives.WriteUInt32LittleEndian(span[24..28], (uint)totalSize);
        BinaryPrimitives.WriteUInt32LittleEndian(span[28..32], 2u);
        BinaryPrimitives.WriteUInt32LittleEndian(span[32..36], (uint)dxilChunkOffset);
        BinaryPrimitives.WriteUInt32LittleEndian(span[36..40], (uint)psvChunkOffset);

        BinaryPrimitives.WriteUInt32LittleEndian(span.Slice(dxilChunkOffset, 4), DxbcChunk.FourCcDxil);
        BinaryPrimitives.WriteUInt32LittleEndian(span.Slice(dxilChunkOffset + 4, 4), (uint)dxilPayloadLen);
        DxilChunkEmitter.WriteDxilPayload(span.Slice(dxilChunkOffset + 8, dxilPayloadLen), stage, precompiledBitcode, 6, 0);

        BinaryPrimitives.WriteUInt32LittleEndian(span.Slice(psvChunkOffset, 4), DxbcChunk.FourCcPsv0);
        BinaryPrimitives.WriteUInt32LittleEndian(span.Slice(psvChunkOffset + 4, 4), (uint)psvPayloadLen);
        DxilChunkEmitter.WritePsv0Payload(span.Slice(psvChunkOffset + 8, psvPayloadLen), stage, threadsX, threadsY, threadsZ);

        MD5.HashData(span[20..], span.Slice(4, 16));
        return buffer;
    }
}
