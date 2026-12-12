// <copyright file="IrShape.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Compute.Ir;

using System;
using System.Collections.Immutable;
using System.Text;

/// <summary>
/// Immutable tensor shape descriptor for Glacier SSA IR values.
/// </summary>
public readonly struct IrShape : IEquatable<IrShape>
{
    private readonly int[]? _dims;

    /// <summary>Gets a scalar (0-D) shape.</summary>
    public static IrShape Scalar { get; } = new(Array.Empty<int>(), validate: false);

    /// <summary>
    /// Initializes a new instance of the <see cref="IrShape"/> struct.
    /// </summary>
    /// <param name="dimensions">Non-negative dimension sizes.</param>
    public IrShape(params int[] dimensions)
        : this(dimensions, validate: true)
    {
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="IrShape"/> struct from a span.
    /// </summary>
    public IrShape(ReadOnlySpan<int> dimensions)
    {
        for (int i = 0; i < dimensions.Length; i++)
        {
            if (dimensions[i] < 0)
            {
                throw new ArgumentOutOfRangeException(nameof(dimensions), $"Dimension {i} cannot be negative ({dimensions[i]}).");
            }
        }

        _dims = dimensions.Length == 0 ? Array.Empty<int>() : dimensions.ToArray();
    }

    private IrShape(int[] dimensions, bool validate)
    {
        ArgumentNullException.ThrowIfNull(dimensions);
        if (validate)
        {
            for (int i = 0; i < dimensions.Length; i++)
            {
                if (dimensions[i] < 0)
                {
                    throw new ArgumentOutOfRangeException(nameof(dimensions), $"Dimension {i} cannot be negative ({dimensions[i]}).");
                }
            }

            _dims = dimensions.Length == 0 ? Array.Empty<int>() : (int[])dimensions.Clone();
        }
        else
        {
            _dims = dimensions;
        }
    }

    /// <summary>Gets the number of dimensions (0 for scalar).</summary>
    public int Rank => _dims?.Length ?? 0;

    /// <summary>Gets a value indicating whether this shape is a 0-D scalar.</summary>
    public bool IsScalar => Rank == 0;

    /// <summary>Gets the dimension sizes as a read-only span.</summary>
    public ReadOnlySpan<int> Dimensions => _dims ?? Array.Empty<int>();

    /// <summary>Gets the dimension size at the specified axis.</summary>
    public int this[int index] => (_dims ?? Array.Empty<int>())[index];

    /// <summary>Gets the total number of elements represented by this shape.</summary>
    public long ElementCount
    {
        get
        {
            if (_dims is null || _dims.Length == 0)
            {
                return 1;
            }

            long count = 1;
            for (int i = 0; i < _dims.Length; i++)
            {
                count *= _dims[i];
            }

            return count;
        }
    }

    /// <summary>Creates a 1-D vector shape.</summary>
    public static IrShape Vector(int length) => new(length);

    /// <summary>Creates a 2-D matrix shape.</summary>
    public static IrShape Matrix(int rows, int cols) => new(rows, cols);

    /// <summary>Creates an N-D shape.</summary>
    public static IrShape Of(params int[] dims) => new(dims);

    /// <summary>Returns the dimensions as an immutable array.</summary>
    public ImmutableArray<int> ToImmutableArray() =>
        _dims is null || _dims.Length == 0 ? ImmutableArray<int>.Empty : ImmutableArray.Create(_dims);

    /// <summary>Returns a newly allocated array copy of the dimensions.</summary>
    public int[] ToArray() => _dims is null || _dims.Length == 0 ? Array.Empty<int>() : (int[])_dims.Clone();

    /// <summary>Computes the total byte size for this shape and element data type.</summary>
    public ulong ByteSize(IrDataType dataType) => (ulong)ElementCount * (ulong)dataType.GetByteSize();

    /// <summary>Normalizes a potentially negative axis index against <see cref="Rank"/>.</summary>
    public int NormalizeAxis(int axis)
    {
        if (Rank == 0)
        {
            throw new ArgumentOutOfRangeException(nameof(axis), "Cannot normalize an axis on a scalar shape.");
        }

        int normalized = axis < 0 ? Rank + axis : axis;
        if (normalized < 0 || normalized >= Rank)
        {
            throw new ArgumentOutOfRangeException(nameof(axis), $"Axis {axis} is out of bounds for rank {Rank}.");
        }

        return normalized;
    }

    /// <summary>
    /// Computes NumPy-style right-aligned broadcasted shape of two shapes.
    /// </summary>
    public static IrShape Broadcast(IrShape a, IrShape b)
    {
        if (!TryBroadcast(a, b, out var result))
        {
            throw new InvalidOperationException($"Shapes {a} and {b} are not broadcast-compatible.");
        }

        return result;
    }

    /// <summary>
    /// Attempts NumPy-style right-aligned shape broadcasting.
    /// </summary>
    public static bool TryBroadcast(IrShape a, IrShape b, out IrShape result)
    {
        int maxRank = Math.Max(a.Rank, b.Rank);
        if (maxRank == 0)
        {
            result = Scalar;
            return true;
        }

        int[] dims = new int[maxRank];
        for (int i = 0; i < maxRank; i++)
        {
            int da = i < maxRank - a.Rank ? 1 : a[i - (maxRank - a.Rank)];
            int db = i < maxRank - b.Rank ? 1 : b[i - (maxRank - b.Rank)];

            if (da == db)
            {
                dims[i] = da;
            }
            else if (da == 1)
            {
                dims[i] = db;
            }
            else if (db == 1)
            {
                dims[i] = da;
            }
            else
            {
                result = default;
                return false;
            }
        }

        result = new IrShape(dims, validate: false);
        return true;
    }

    /// <summary>Computes the row-major element strides for this shape.</summary>
    public int[] GetStrides()
    {
        int r = Rank;
        if (r == 0)
        {
            return Array.Empty<int>();
        }

        var strides = new int[r];
        int stride = 1;
        for (int i = r - 1; i >= 0; i--)
        {
            strides[i] = stride;
            stride *= _dims![i];
        }

        return strides;
    }

    /// <inheritdoc/>
    public bool Equals(IrShape other)
    {
        if (Rank != other.Rank)
        {
            return false;
        }

        return Dimensions.SequenceEqual(other.Dimensions);
    }

    /// <inheritdoc/>
    public override bool Equals(object? obj) => obj is IrShape other && Equals(other);

    /// <inheritdoc/>
    public override int GetHashCode()
    {
        var hc = new HashCode();
        hc.Add(Rank);
        ReadOnlySpan<int> dims = Dimensions;
        for (int i = 0; i < dims.Length; i++)
        {
            hc.Add(dims[i]);
        }

        return hc.ToHashCode();
    }

    /// <summary>Equality operator.</summary>
    public static bool operator ==(IrShape left, IrShape right) => left.Equals(right);

    /// <summary>Inequality operator.</summary>
    public static bool operator !=(IrShape left, IrShape right) => !left.Equals(right);

    /// <inheritdoc/>
    public override string ToString()
    {
        if (Rank == 0)
        {
            return "[]";
        }

        var sb = new StringBuilder();
        sb.Append('[');
        ReadOnlySpan<int> dims = Dimensions;
        for (int i = 0; i < dims.Length; i++)
        {
            if (i > 0)
            {
                sb.Append(", ");
            }

            sb.Append(dims[i]);
        }

        sb.Append(']');
        return sb.ToString();
    }
}
