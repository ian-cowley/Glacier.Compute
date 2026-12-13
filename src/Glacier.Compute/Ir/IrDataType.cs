// <copyright file="IrDataType.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Compute.Ir;

using System;

/// <summary>
/// Element data types supported by the Glacier SSA Graph IR.
/// </summary>
public enum IrDataType : byte
{
    /// <summary>32-bit IEEE 754 single-precision floating point.</summary>
    Float32 = 0,

    /// <summary>16-bit IEEE 754 half-precision floating point.</summary>
    Float16 = 1,

    /// <summary>16-bit brain floating point (bfloat16).</summary>
    BFloat16 = 2,

    /// <summary>64-bit IEEE 754 double-precision floating point.</summary>
    Float64 = 3,

    /// <summary>32-bit signed integer.</summary>
    Int32 = 4,

    /// <summary>64-bit signed integer.</summary>
    Int64 = 5,

    /// <summary>32-bit unsigned integer.</summary>
    UInt32 = 6,

    /// <summary>8-bit boolean.</summary>
    Bool = 7
}

/// <summary>
/// Extension helpers for <see cref="IrDataType"/>.
/// </summary>
public static class IrDataTypeExtensions
{
    /// <summary>
    /// Returns the storage size of a single element in bytes.
    /// </summary>
    public static int GetByteSize(this IrDataType dataType) => dataType switch
    {
        IrDataType.Float32 => 4,
        IrDataType.Float16 => 2,
        IrDataType.BFloat16 => 2,
        IrDataType.Float64 => 8,
        IrDataType.Int32 => 4,
        IrDataType.Int64 => 8,
        IrDataType.UInt32 => 4,
        IrDataType.Bool => 1,
        _ => throw new ArgumentOutOfRangeException(nameof(dataType), dataType, "Unsupported IR data type.")
    };

    /// <summary>
    /// Returns whether the data type represents a floating-point scalar.
    /// </summary>
    public static bool IsFloatingPoint(this IrDataType dataType) =>
        dataType is IrDataType.Float32 or IrDataType.Float16 or IrDataType.BFloat16 or IrDataType.Float64;

    /// <summary>
    /// Returns the Metal Shading Language (MSL 3.1) scalar type identifier.
    /// </summary>
    public static string ToMslTypeName(this IrDataType dataType) => dataType switch
    {
        IrDataType.Float32 => "float",
        IrDataType.Float16 => "half",
        IrDataType.BFloat16 => "bfloat",
        IrDataType.Float64 => "double",
        IrDataType.Int32 => "int",
        IrDataType.Int64 => "long",
        IrDataType.UInt32 => "uint",
        IrDataType.Bool => "bool",
        _ => throw new ArgumentOutOfRangeException(nameof(dataType), dataType, "Unsupported IR data type.")
    };

    /// <summary>
    /// Returns the AMD HIP C++ scalar type identifier.
    /// </summary>
    public static string ToHipTypeName(this IrDataType dataType) => dataType switch
    {
        IrDataType.Float32 => "float",
        IrDataType.Float16 => "__half",
        IrDataType.BFloat16 => "__hip_bfloat16",
        IrDataType.Float64 => "double",
        IrDataType.Int32 => "int",
        IrDataType.Int64 => "long long",
        IrDataType.UInt32 => "unsigned int",
        IrDataType.Bool => "bool",
        _ => throw new ArgumentOutOfRangeException(nameof(dataType), dataType, "Unsupported IR data type.")
    };
}
