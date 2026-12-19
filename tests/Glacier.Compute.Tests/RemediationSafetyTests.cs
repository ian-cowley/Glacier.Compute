using System;
using System.Buffers.Binary;
using Glacier.Compute.Assembler;
using Glacier.Compute.Assembler.Dxbc;
using Glacier.Compute.Assembler.Hip;
using Glacier.Compute.Assembler.Metal;
using Glacier.Compute.Assembler.Ptx;
using Glacier.Compute.Assembler.SpirV;
using Glacier.Compute.Ir;
using Xunit;

namespace Glacier.Compute.Tests;

public sealed class RemediationSafetyTests
{
    [Fact]
    public void SpirvOpcodes_MatchKhronosSpecLiteralValues()
    {
        Assert.Equal((ushort)174, SpirvOpcode.OpUGreaterThanEqual);
        Assert.Equal((ushort)234, SpirvOpcode.OpAtomicIAdd);
    }

    [Fact]
    public void DxbcContainerReader_RejectsUint32OverflowHeaders()
    {
        byte[] bad = new byte[32];
        BinaryPrimitives.WriteUInt32LittleEndian(bad.AsSpan(0, 4), DxbcContainerBuilder.MagicFourCc);
        BinaryPrimitives.WriteUInt32LittleEndian(bad.AsSpan(20, 4), 1);
        BinaryPrimitives.WriteUInt32LittleEndian(bad.AsSpan(24, 4), (uint)bad.Length);
        BinaryPrimitives.WriteUInt32LittleEndian(bad.AsSpan(28, 4), 0x4000_0000u);
        Assert.Throws<FormatException>(() => DxbcContainerReader.Parse(bad));
    }

    private static Instruction I(ComputeOpcode op, int a, int b, int d) => new((int)op, a, b, d);

    [Fact]
    public void Emitters_DoNotEarlyExitBeforeCollectiveOps()
    {
        Instruction[] inst =
        [
            I(ComputeOpcode.GlobalId, 0, 0, 1),
            I(ComputeOpcode.LoadGlobal, 0, 1, 0),
            I(ComputeOpcode.ShflSyncBfly, 0, 0, 1),
            I(ComputeOpcode.BarrierSync, 0, 0, 0),
            I(ComputeOpcode.StoreGlobal, 1, 1, 0),
            I(ComputeOpcode.Return, 0, 0, 0)
        ];

        string ptx = PtxEmitter.Emit(inst, "k_coll");
        Assert.DoesNotContain("@%p0 bra KERNEL_EXIT;", ptx);

        string hip = HipEmitter.Emit(inst, "k_coll");
        Assert.DoesNotContain("if (gid >= param_n) { return; }", hip);

        string msl = MslEmitter.Emit(inst, "k_coll");
        Assert.DoesNotContain("if (gid >= param_n) { return; }", msl);

        // Non-collective kernels keep the cheap early-exit guard.
        Instruction[] simple =
        [
            I(ComputeOpcode.GlobalId, 0, 0, 1),
            I(ComputeOpcode.LoadGlobal, 0, 1, 0),
            I(ComputeOpcode.StoreGlobal, 0, 1, 0),
            I(ComputeOpcode.Return, 0, 0, 0)
        ];
        Assert.Contains("if (gid >= param_n) { return; }", HipEmitter.Emit(simple, "k_simple"));
        Assert.Contains("if (gid >= param_n) { return; }", MslEmitter.Emit(simple, "k_simple"));
        Assert.Contains("@%p0 bra KERNEL_EXIT;", PtxEmitter.Emit(simple, "k_simple"));
    }

    [Fact]
    public void MslEmitter_RejectsBFloat16AndUnsupportedGenericOps()
    {
        Assert.Throws<NotSupportedException>(() =>
            MslEmitter.EmitFusedGemmEpilogue("k_bf16", FusedEpilogueKind.None, dataType: IrDataType.BFloat16));
        Assert.Throws<NotSupportedException>(() =>
            MslEmitter.EmitFusedResidualLayerNorm("k_bf16_ln", ResidualLayerNormMode.PreNormAdd, dataType: IrDataType.BFloat16));
    }
}
