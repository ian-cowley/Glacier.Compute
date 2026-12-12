// <copyright file="IrValue.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Compute.Ir;

using System;

/// <summary>
/// Represents an immutable SSA value produced by an <see cref="IrNode"/> in an <see cref="IrGraph"/>.
/// </summary>
public sealed class IrValue
{
    /// <summary>Gets the unique SSA value identifier within the owning <see cref="IrGraph"/>.</summary>
    public int Id { get; }

    /// <summary>Gets the symbolic SSA register name.</summary>
    public string Name { get; }

    /// <summary>Gets the element data type of this tensor or scalar.</summary>
    public IrDataType DataType { get; }

    /// <summary>Gets the static tensor shape of this value.</summary>
    public IrShape Shape { get; }

    /// <summary>Gets the ID of the defining <see cref="IrNode"/>.</summary>
    public int ProducerNodeId { get; }

    /// <summary>Gets the output slot index on the defining <see cref="IrNode"/>.</summary>
    public int ProducerOutputIndex { get; }

    /// <summary>Gets the total size of this value in bytes.</summary>
    public ulong ByteSize => Shape.ByteSize(DataType);

    internal IrValue(
        int id,
        string name,
        IrDataType dataType,
        IrShape shape,
        int producerNodeId,
        int producerOutputIndex = 0)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        Id = id;
        Name = name;
        DataType = dataType;
        Shape = shape;
        ProducerNodeId = producerNodeId;
        ProducerOutputIndex = producerOutputIndex;
    }

    /// <inheritdoc/>
    public override string ToString() => $"%{Id}({Name}: {DataType}{Shape})";
}
