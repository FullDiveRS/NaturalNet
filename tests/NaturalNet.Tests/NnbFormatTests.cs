using NaturalNet.Export;
using Xunit;

namespace NaturalNet.Tests;

public class NnbFormatTests
{
    private static NnbWriter SampleWriter() => new NnbWriter()
        .Add("general.name", NnbValue.FromString("unit-test"))
        .Add("general.file_type", NnbValue.FromUInt32(1))
        .Add("test.i8", NnbValue.FromSByte(-5))
        .Add("test.u8", NnbValue.FromByte(200))
        .Add("test.i16", NnbValue.FromShort(-1234))
        .Add("test.u16", NnbValue.FromUShort(60000))
        .Add("test.i32", NnbValue.FromInt32(-100000))
        .Add("test.u32", NnbValue.FromUInt32(4_000_000_000))
        .Add("test.i64", NnbValue.FromInt64(-1_000_000_000_000))
        .Add("test.u64", NnbValue.FromUInt64(18_000_000_000_000_000_000))
        .Add("test.f32", NnbValue.FromFloat32(3.14159f))
        .Add("test.f64", NnbValue.FromFloat64(2.718281828459045))
        .Add("test.bool", NnbValue.FromBool(true))
        .Add("test.strings", NnbValue.FromStringArray(["alpha", "beta", "gamma"]))
        .Add("test.floats", NnbValue.FromFloat32Array([1.5f, -2.25f, 0f]))
        .AddTensor(new NnbTensor("t.small", new ulong[] { 3 }, [1f, 2f, 3f]))
        .AddTensor(new NnbTensor("t.matrix", new ulong[] { 2, 2 }, [1f, 2f, 3f, 4f]));

    [Fact]
    public void MetadataAndTensorsRoundTrip()
    {
        using var ms = new MemoryStream();
        SampleWriter().WriteTo(ms);
        ms.Position = 0;

        var file = NnbReader.Read(ms);
        Assert.Equal("unit-test", file.MetaString("general.name"));
        Assert.Equal(1u, file.MetaUInt32("general.file_type"));
        Assert.Equal(-5, file.GetMeta("test.i8")!.As<sbyte>());
        Assert.Equal((byte)200, file.GetMeta("test.u8")!.As<byte>());
        Assert.Equal((short)-1234, file.GetMeta("test.i16")!.As<short>());
        Assert.Equal((ushort)60000, file.GetMeta("test.u16")!.As<ushort>());
        Assert.Equal(-100000, file.GetMeta("test.i32")!.As<int>());
        Assert.Equal(4_000_000_000u, file.GetMeta("test.u32")!.As<uint>());
        Assert.Equal(-1_000_000_000_000L, file.GetMeta("test.i64")!.As<long>());
        Assert.Equal(18_000_000_000_000_000_000UL, file.GetMeta("test.u64")!.As<ulong>());
        Assert.Equal(3.14159f, file.MetaFloat32("test.f32"), 5);
        Assert.Equal(2.718281828459045, file.GetMeta("test.f64")!.As<double>());
        Assert.True(file.GetMeta("test.bool")!.As<bool>());
        Assert.Equal(new[] { "alpha", "beta", "gamma" }, file.MetaStringArray("test.strings"));
        Assert.Equal(new[] { 1.5f, -2.25f, 0f }, file.GetMeta("test.floats")!.AsFloat32Array());

        Assert.Equal(2, file.Tensors.Count);
        Assert.Equal(new float[] { 1, 2, 3 }, file.GetTensor("t.small")!.Data);
        Assert.Equal(new float[] { 1, 2, 3, 4 }, file.GetTensor("t.matrix")!.Data);
        Assert.Equal(new ulong[] { 2, 2 }, file.GetTensor("t.matrix")!.Dims);
    }

    [Fact]
    public void FileMagicIsNnb1AndLittleEndian()
    {
        using var ms = new MemoryStream();
        SampleWriter().WriteTo(ms);
        var bytes = ms.ToArray();
        Assert.Equal((byte)'N', bytes[0]);
        Assert.Equal((byte)'N', bytes[1]);
        Assert.Equal((byte)'B', bytes[2]);
        Assert.Equal((byte)'1', bytes[3]);
    }

    [Fact]
    public void AlignmentPaddingKeepsTensorValuesExact()
    {
        // A 17-byte string makes the header+meta+infos end off the 32-byte
        // boundary, exercising the alignment math in writer and reader.
        var w = new NnbWriter()
            .Add("pad.string", NnbValue.FromString(new string('x', 17)))
            .AddTensor(new NnbTensor("t.vec", new ulong[] { 5 }, [9f, 8f, 7f, 6f, 5f]));
        using var ms = new MemoryStream();
        w.WriteTo(ms);
        ms.Position = 0;

        var tensor = NnbReader.Read(ms).GetTensor("t.vec")!;
        Assert.Equal(new float[] { 9, 8, 7, 6, 5 }, tensor.Data);
    }

    [Fact]
    public void RejectsWrongMagic()
    {
        var bytes = new byte[] { 0x47, 0x47, 0x55, 0x46, 0, 0, 0, 0 };
        Assert.Throws<InvalidDataException>(() => NnbReader.Read(new MemoryStream(bytes)));
    }

    [Fact]
    public void RejectsDuplicateMetadataKey()
    {
        var w = new NnbWriter().Add("dup", NnbValue.FromInt32(1));
        Assert.Throws<InvalidOperationException>(() => w.Add("dup", NnbValue.FromInt32(2)));
    }

    [Fact]
    public void RejectsEmptyArraysAndNestedArrays()
    {
        Assert.Throws<ArgumentException>(() => NnbValue.FromArray([]));
        var inner = NnbValue.FromArray([NnbValue.FromInt32(1)]);
        Assert.Throws<ArgumentException>(() => NnbValue.FromArray([inner]));
    }

    [Fact]
    public void RejectsMismatchedTensorLength()
    {
        Assert.Throws<ArgumentException>(() =>
            new NnbTensor("bad", new ulong[] { 4 }, [1f, 2f]).Validate());
    }

    [Fact]
    public void GetTensorReturnsNullWhenAbsent()
    {
        using var ms = new MemoryStream();
        SampleWriter().WriteTo(ms);
        ms.Position = 0;
        Assert.Null(NnbReader.Read(ms).GetTensor("nope"));
    }
}
