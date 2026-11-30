// <copyright file="InMemoryRingTransport.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Compute.Distrib;

using System;
using System.Buffers;
using System.Threading;
using System.Threading.Channels;
using System.Threading.Tasks;

/// <summary>
/// In-memory zero-copy ring transport for local multi-rank simulation and microbenchmarks.
/// </summary>
public sealed class InMemoryRingTransport : IRingTransport
{
    private readonly record struct PooledSlice(float[] Buffer, int Length);

    private readonly int _rank;
    private readonly int _worldSize;
    private readonly Channel<float[]>? _sendChannel;
    private readonly Channel<float[]>? _recvChannel;
    private readonly Channel<PooledSlice>? _pooledSendChannel;
    private readonly Channel<PooledSlice>? _pooledRecvChannel;
    private bool _disposed;

    /// <inheritdoc/>
    public int Rank => _rank;

    /// <inheritdoc/>
    public int WorldSize => _worldSize;

    /// <summary>
    /// Initializes a new instance of the <see cref="InMemoryRingTransport"/> class.
    /// </summary>
    public InMemoryRingTransport(
        int rank,
        int worldSize,
        Channel<float[]> sendToSuccessor,
        Channel<float[]> recvFromPredecessor)
    {
        _rank = rank;
        _worldSize = worldSize;
        _sendChannel = sendToSuccessor;
        _recvChannel = recvFromPredecessor;
    }

    private InMemoryRingTransport(
        int rank,
        int worldSize,
        Channel<PooledSlice> sendToSuccessor,
        Channel<PooledSlice> recvFromPredecessor)
    {
        _rank = rank;
        _worldSize = worldSize;
        _pooledSendChannel = sendToSuccessor;
        _pooledRecvChannel = recvFromPredecessor;
    }

    /// <summary>
    /// Creates an in-memory cluster mesh of <paramref name="worldSize"/> interconnected ring transports.
    /// </summary>
    public static InMemoryRingTransport[] CreateCluster(int worldSize)
    {
        if (worldSize <= 1)
        {
            throw new ArgumentOutOfRangeException(nameof(worldSize), "World size must be at least 2.");
        }

        // Channel from rank i to rank (i + 1) % worldSize
        var channels = new Channel<PooledSlice>[worldSize];
        for (int i = 0; i < worldSize; i++)
        {
            channels[i] = Channel.CreateBounded<PooledSlice>(new BoundedChannelOptions(16)
            {
                FullMode = BoundedChannelFullMode.Wait,
                SingleReader = true,
                SingleWriter = true
            });
        }

        var cluster = new InMemoryRingTransport[worldSize];
        for (int r = 0; r < worldSize; r++)
        {
            int succ = r;
            int pred = (r - 1 + worldSize) % worldSize;
            cluster[r] = new InMemoryRingTransport(r, worldSize, channels[succ], channels[pred]);
        }

        return cluster;
    }

    /// <inheritdoc/>
    public async ValueTask SendToSuccessorAsync(ReadOnlyMemory<float> data, CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_pooledSendChannel is not null)
        {
            int len = data.Length;
            float[] rented = ArrayPool<float>.Shared.Rent(len);
            data.Span.CopyTo(rented.AsSpan(0, len));
            try
            {
                await _pooledSendChannel.Writer.WriteAsync(new PooledSlice(rented, len), ct).ConfigureAwait(false);
            }
            catch
            {
                ArrayPool<float>.Shared.Return(rented);
                throw;
            }

            return;
        }

        float[] copy = data.ToArray();
        await _sendChannel!.Writer.WriteAsync(copy, ct).ConfigureAwait(false);
    }

    /// <inheritdoc/>
    public async ValueTask ReceiveFromPredecessorAsync(Memory<float> buffer, CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_pooledRecvChannel is not null)
        {
            PooledSlice slice = await _pooledRecvChannel.Reader.ReadAsync(ct).ConfigureAwait(false);
            try
            {
                slice.Buffer.AsSpan(0, Math.Min(slice.Length, buffer.Length)).CopyTo(buffer.Span);
            }
            finally
            {
                ArrayPool<float>.Shared.Return(slice.Buffer);
            }

            return;
        }

        float[] item = await _recvChannel!.Reader.ReadAsync(ct).ConfigureAwait(false);
        item.AsSpan(0, Math.Min(item.Length, buffer.Length)).CopyTo(buffer.Span);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            _sendChannel?.Writer.TryComplete();
            _pooledSendChannel?.Writer.TryComplete();
            if (_pooledRecvChannel is not null)
            {
                while (_pooledRecvChannel.Reader.TryRead(out var leftover))
                {
                    ArrayPool<float>.Shared.Return(leftover.Buffer);
                }
            }
        }
    }
}
