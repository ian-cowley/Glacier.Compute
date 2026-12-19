// <copyright file="DistributedContext.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Compute.Distrib;

using System;
using System.Buffers;
using System.Threading;
using System.Threading.Tasks;

/// <summary>
/// High-performance pure C# implementation of <see cref="IDistributedContext"/> executing
/// Ring AllReduce with SIMD vector accumulation across cluster nodes.
/// </summary>
public sealed class DistributedContext : IDistributedContext
{
    private readonly IRingTransport _transport;
    private bool _disposed;

    /// <inheritdoc/>
    public int Rank => _transport.Rank;

    /// <inheritdoc/>
    public int WorldSize => _transport.WorldSize;

    /// <summary>
    /// Initializes a new instance of the <see cref="DistributedContext"/> class.
    /// </summary>
    public DistributedContext(IRingTransport transport)
    {
        _transport = transport ?? throw new ArgumentNullException(nameof(transport));
    }

    /// <inheritdoc/>
    public async ValueTask AllReduceAsync(Memory<float> buffer, ReductionOp op, CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (buffer.Length == 0 || WorldSize <= 1)
        {
            return;
        }

        int n = WorldSize;
        int totalElements = buffer.Length;

        // Partition tensor buffer into N chunks without allocating offset/length tables
        int baseChunk = totalElements / n;
        int rem = totalElements % n;
        int maxChunkLength = baseChunk + (rem > 0 ? 1 : 0);
        float[] recvScratch = ArrayPool<float>.Shared.Rent(maxChunkLength);

        try
        {
            // -------------------------------------------------------------------
            // Phase 1: Scatter-Reduce (N - 1 steps)
            // -------------------------------------------------------------------
            for (int step = 0; step < n - 1; step++)
            {
                int sendIdx = (Rank - step + n) % n;
                int recvIdx = (Rank - step - 1 + n) % n;

                int sendOff = sendIdx * baseChunk + Math.Min(sendIdx, rem);
                int sendLen = baseChunk + (sendIdx < rem ? 1 : 0);
                int recvOff = recvIdx * baseChunk + Math.Min(recvIdx, rem);
                int recvLen = baseChunk + (recvIdx < rem ? 1 : 0);

                var sendMem = buffer.Slice(sendOff, sendLen);
                var recvMem = recvScratch.AsMemory(0, recvLen);

                // Transmit to successor and receive from predecessor concurrently
                using var stepCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
                var sendTask = _transport.SendToSuccessorAsync(sendMem, stepCts.Token);
                var recvTask = _transport.ReceiveFromPredecessorAsync(recvMem, stepCts.Token);
                Exception? firstError = null;
                try { await sendTask.ConfigureAwait(false); }
                catch (Exception ex) { firstError = ex; stepCts.Cancel(); }
                try { await recvTask.ConfigureAwait(false); }
                catch (Exception ex) { firstError ??= ex; }
                if (firstError != null) System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(firstError).Throw();

                // In-place vector accumulation with SIMD
                var localSlice = buffer.Span.Slice(recvOff, recvLen);
                SimdAccumulator.Accumulate(localSlice, recvMem.Span, op);
            }

            // -------------------------------------------------------------------
            // Phase 2: AllGather (N - 1 steps)
            // -------------------------------------------------------------------
            for (int step = 0; step < n - 1; step++)
            {
                int sendIdx = (Rank - step + 1 + n) % n;
                int recvIdx = (Rank - step + n) % n;

                int sendOff = sendIdx * baseChunk + Math.Min(sendIdx, rem);
                int sendLen = baseChunk + (sendIdx < rem ? 1 : 0);
                int recvOff = recvIdx * baseChunk + Math.Min(recvIdx, rem);
                int recvLen = baseChunk + (recvIdx < rem ? 1 : 0);

                var sendMem = buffer.Slice(sendOff, sendLen);
                var recvMem = buffer.Slice(recvOff, recvLen);

                using var stepCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
                var sendTask = _transport.SendToSuccessorAsync(sendMem, stepCts.Token);
                var recvTask = _transport.ReceiveFromPredecessorAsync(recvMem, stepCts.Token);
                Exception? firstError = null;
                try { await sendTask.ConfigureAwait(false); }
                catch (Exception ex) { firstError = ex; stepCts.Cancel(); }
                try { await recvTask.ConfigureAwait(false); }
                catch (Exception ex) { firstError ??= ex; }
                if (firstError != null) System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(firstError).Throw();
            }

            // If Average operation, scale the reduced sum by 1 / WorldSize
            if (op == ReductionOp.Average)
            {
                SimdAccumulator.Scale(buffer.Span, 1.0f / n);
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(recvScratch);
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            _transport.Dispose();
        }
    }
}
