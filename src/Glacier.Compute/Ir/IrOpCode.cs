// <copyright file="IrOpCode.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Compute.Ir;

/// <summary>
/// SSA operation codes for the Glacier Compute intermediate representation.
/// </summary>
public enum IrOpCode : int
{
    /// <summary>External graph input or parameter tensor.</summary>
    Input = 0,

    /// <summary>Inline compile-time constant tensor or scalar.</summary>
    Constant = 1,

    /// <summary>Identity / pass-through node.</summary>
    Identity = 2,

    /// <summary>Elementwise data type cast.</summary>
    Cast = 3,

    // --- Unary elementwise ---
    /// <summary>Unary negation (-x).</summary>
    Neg = 10,

    /// <summary>Elementwise absolute value |x|.</summary>
    Abs = 11,

    /// <summary>Elementwise natural exponential e^x.</summary>
    Exp = 12,

    /// <summary>Elementwise natural logarithm ln(x).</summary>
    Log = 13,

    /// <summary>Elementwise square root sqrt(x).</summary>
    Sqrt = 14,

    /// <summary>Elementwise reciprocal square root 1 / sqrt(x).</summary>
    Rsqrt = 15,

    /// <summary>Elementwise hyperbolic tangent tanh(x).</summary>
    Tanh = 16,

    /// <summary>Elementwise logistic sigmoid 1 / (1 + exp(-x)).</summary>
    Sigmoid = 17,

    /// <summary>Elementwise Rectified Linear Unit max(0, x).</summary>
    Relu = 18,

    /// <summary>Elementwise Gaussian Error Linear Unit (tanh approximation).</summary>
    Gelu = 19,

    /// <summary>Elementwise Sigmoid Linear Unit x * sigmoid(x).</summary>
    Silu = 20,

    /// <summary>Elementwise Heaviside step function (x &gt; 0 ? 1 : 0), used in ReLU autodiff.</summary>
    Step = 21,

    /// <summary>Elementwise sign function (x &gt; 0 ? 1 : (x &lt; 0 ? -1 : 0)), used in Abs autodiff.</summary>
    Sign = 22,

    // --- Binary elementwise ---
    /// <summary>Elementwise addition (with NumPy broadcasting).</summary>
    Add = 30,

    /// <summary>Elementwise subtraction (with NumPy broadcasting).</summary>
    Sub = 31,

    /// <summary>Elementwise multiplication (with NumPy broadcasting).</summary>
    Mul = 32,

    /// <summary>Elementwise division (with NumPy broadcasting).</summary>
    Div = 33,

    /// <summary>Elementwise maximum (with NumPy broadcasting).</summary>
    Max = 34,

    /// <summary>Elementwise minimum (with NumPy broadcasting).</summary>
    Min = 35,

    /// <summary>Elementwise power a^b (with NumPy broadcasting).</summary>
    Pow = 36,

    // --- Reductions, shape & normalization ---
    /// <summary>Axis sum reduction.</summary>
    Sum = 50,

    /// <summary>Axis mean reduction.</summary>
    Mean = 51,

    /// <summary>Axis variance reduction.</summary>
    Variance = 52,

    /// <summary>Softmax normalization along an axis.</summary>
    Softmax = 53,

    /// <summary>Layer normalization along the normalized axis.</summary>
    LayerNorm = 54,

    /// <summary>Reshape tensor to a compatible element count.</summary>
    Reshape = 55,

    /// <summary>Permute tensor dimensions.</summary>
    Transpose = 56,

    /// <summary>Broadcast tensor explicitly to target shape.</summary>
    Broadcast = 57,

    // --- Linear algebra ---
    /// <summary>Matrix multiplication (2D or batched).</summary>
    MatMul = 70,

    // --- Fused Compiler Super-Ops ---
    /// <summary>Fused GEMM + optional Bias + optional GELU/ReLU/SiLU epilogue.</summary>
    FusedGemmEpilogue = 100,

    /// <summary>Fused LayerNorm + ResidualAdd super-operator.</summary>
    FusedResidualLayerNorm = 101,

    /// <summary>Fused DAG/chain of elementwise operations compiled into a single kernel.</summary>
    FusedElementwiseChain = 102
}

/// <summary>
/// Epilogue activation fused into <see cref="IrOpCode.FusedGemmEpilogue"/>.
/// </summary>
public enum FusedEpilogueKind : byte
{
    /// <summary>No activation after bias/matmul.</summary>
    None = 0,

    /// <summary>Fused ReLU activation.</summary>
    Relu = 1,

    /// <summary>Fused GELU activation.</summary>
    Gelu = 2,

    /// <summary>Fused SiLU (Swish) activation.</summary>
    Silu = 3
}

/// <summary>
/// Ordering of residual addition relative to LayerNorm in <see cref="IrOpCode.FusedResidualLayerNorm"/>.
/// </summary>
public enum ResidualLayerNormMode : byte
{
    /// <summary>Computes LayerNorm(x, gamma, beta) + residual.</summary>
    PostNormAdd = 0,

    /// <summary>Computes LayerNorm(x + residual, gamma, beta).</summary>
    PreNormAdd = 1
}

/// <summary>
/// Represents a single elementwise micro-operation inside a <see cref="IrOpCode.FusedElementwiseChain"/> node.
/// Negative slot indices reference external node inputs (<c>-1 - inputIndex</c>);
/// non-negative slot indices reference earlier step outputs in the chain.
/// </summary>
/// <param name="OpCode">The elementwise <see cref="IrOpCode"/> to execute.</param>
/// <param name="LeftSlot">First operand slot (negative = external input, non-negative = prior step index).</param>
/// <param name="RightSlot">Second operand slot for binary ops, or -1 if unused / scalar.</param>
/// <param name="ScalarConstant">Optional inline scalar constant if <see cref="UsesScalarConstant"/> is true.</param>
/// <param name="UsesScalarConstant">True when the right operand (or unary operand) is <see cref="ScalarConstant"/>.</param>
public readonly record struct FusedElementwiseStep(
    IrOpCode OpCode,
    int LeftSlot,
    int RightSlot = -1,
    float ScalarConstant = 0.0f,
    bool UsesScalarConstant = false);
