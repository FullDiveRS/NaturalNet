using System.Text;

namespace NaturalNet.Export;

/// <summary>
/// The parsed contents of a <c>.nnb</c> file: ordered metadata key-value pairs
/// and Float32 tensors. <see cref="NnbReader.Read(Stream)"/> produces one.
/// </summary>
public sealed class NnbFile
{
    /// <summary>Metadata in file order (duplicate keys cannot occur; the writer forbids them).</summary>
    public IReadOnlyList<(string Key, NnbValue Value)> Metadata => _metadata;

    /// <summary>All tensors in file order.</summary>
    public IReadOnlyList<NnbTensor> Tensors => _tensors;

    private readonly List<(string Key, NnbValue Value)> _metadata = new();
    private readonly List<NnbTensor> _tensors = new();

    internal void AddMeta(string key, NnbValue value) => _metadata.Add((key, value));
    internal void AddTensor(NnbTensor tensor) => _tensors.Add(tensor);

    /// <summary>Looks up a metadata value by key. Returns <c>null</c> when absent.</summary>
    public NnbValue? GetMeta(string key) =>
        _metadata.FirstOrDefault(kv => kv.Key == key).Value;

    /// <summary>Looks up a tensor by name. Returns <c>null</c> when absent.</summary>
    public NnbTensor? GetTensor(string name) =>
        _tensors.FirstOrDefault(t => t.Name == name);

    /// <summary>Reads a required string metadata entry.</summary>
    public string MetaString(string key) =>
        GetMeta(key)?.AsString() ?? throw new KeyNotFoundException($"Metadata key '{key}' not found.");

    /// <summary>Reads a required UInt32 metadata entry.</summary>
    public uint MetaUInt32(string key) =>
        GetMeta(key)?.As<uint>() ?? throw new KeyNotFoundException($"Metadata key '{key}' not found.");

    /// <summary>Reads a required Float32 metadata entry.</summary>
    public float MetaFloat32(string key) =>
        GetMeta(key)?.As<float>() ?? throw new KeyNotFoundException($"Metadata key '{key}' not found.");

    /// <summary>Reads a required string-array metadata entry.</summary>
    public string[] MetaStringArray(string key) =>
        GetMeta(key)?.AsStringArray() ?? throw new KeyNotFoundException($"Metadata key '{key}' not found.");
}

/// <summary>
/// Parses <c>.nnb</c> files produced by <see cref="NnbWriter"/>, validating the
/// magic, version and data-section alignment along the way.
/// </summary>
public static class NnbReader
{
    /// <summary>Parses a <c>.nnb</c> file from disk.</summary>
    public static NnbFile Read(string path)
    {
        using var fs = File.OpenRead(path);
        return Read(fs);
    }

    /// <summary>Parses a <c>.nnb</c> file from a stream.</summary>
    public static NnbFile Read(Stream input)
    {
        var file = new NnbFile();
        using var r = new BinaryReader(input, Encoding.UTF8, leaveOpen: true);

        var magic = Encoding.ASCII.GetString(r.ReadBytes(4));
        if (magic != NnbSpec.Magic)
            throw new InvalidDataException($"Not an .nnb file: expected magic '{NnbSpec.Magic}', found '{magic}'.");
        var version = r.ReadUInt32();
        if (version != NnbSpec.Version)
            throw new InvalidDataException($"Unsupported .nnb version {version} (expected {NnbSpec.Version}).");

        var tensorCount = r.ReadUInt64();
        var kvCount = r.ReadUInt64();

        for (ulong i = 0; i < kvCount; i++)
        {
            var key = ReadString(r);
            var type = (NnbValueType)r.ReadUInt32();
            var value = ReadValue(r, type, allowNested: false);
            file.AddMeta(key, value);
        }

        var infos = new (string Name, ulong[] Dims, ulong Offset)[tensorCount];
        for (ulong i = 0; i < tensorCount; i++)
        {
            var name = ReadString(r);
            var nDims = r.ReadUInt32();
            if (nDims == 0) throw new InvalidDataException($"Tensor '{name}' has zero dimensions.");
            var dims = new ulong[nDims];
            for (uint d = 0; d < nDims; d++) dims[d] = r.ReadUInt64();
            var ttype = (NnbTensorType)r.ReadUInt32();
            if (ttype != NnbTensorType.Float32)
                throw new InvalidDataException($"Tensor '{name}' uses unsupported encoding {ttype}.");
            var offset = r.ReadUInt64();
            infos[i] = (name, dims, offset);
        }

        // The data section begins at the next Alignment boundary.
        var dataStart = AlignUp((ulong)r.BaseStream.Position);
        r.BaseStream.Seek((long)dataStart, SeekOrigin.Begin);

        foreach (var (name, dims, offset) in infos)
        {
            r.BaseStream.Seek((long)(dataStart + offset), SeekOrigin.Begin);
            var count = dims.Aggregate(1UL, (a, d) => a * d);
            var data = new float[count];
            for (ulong i = 0; i < count; i++) data[i] = r.ReadSingle();
            file.AddTensor(new NnbTensor(name, dims, data));
        }

        return file;
    }

    private static NnbValue ReadValue(BinaryReader r, NnbValueType type, bool allowNested)
    {
        if (!allowNested && type == NnbValueType.Array)
        {
            var elemType = (NnbValueType)r.ReadUInt32();
            var count = r.ReadUInt64();
            var elems = new NnbValue[count];
            for (ulong i = 0; i < count; i++) elems[i] = ReadValue(r, elemType, allowNested: true);
            return NnbValue.FromArray(elems);
        }
        return type switch
        {
            NnbValueType.UInt8 => NnbValue.FromByte(r.ReadByte()),
            NnbValueType.Int8 => NnbValue.FromSByte(r.ReadSByte()),
            NnbValueType.UInt16 => NnbValue.FromUShort(r.ReadUInt16()),
            NnbValueType.Int16 => NnbValue.FromShort(r.ReadInt16()),
            NnbValueType.UInt32 => NnbValue.FromUInt32(r.ReadUInt32()),
            NnbValueType.Int32 => NnbValue.FromInt32(r.ReadInt32()),
            NnbValueType.UInt64 => NnbValue.FromUInt64(r.ReadUInt64()),
            NnbValueType.Int64 => NnbValue.FromInt64(r.ReadInt64()),
            NnbValueType.Float32 => NnbValue.FromFloat32(r.ReadSingle()),
            NnbValueType.Float64 => NnbValue.FromFloat64(r.ReadDouble()),
            NnbValueType.Bool => NnbValue.FromBool(r.ReadByte() != 0),
            NnbValueType.String => NnbValue.FromString(ReadString(r)),
            _ => throw new InvalidDataException($"Unsupported value type {type}."),
        };
    }

    private static string ReadString(BinaryReader r)
    {
        var len = r.ReadUInt64();
        if (len > (ulong)r.BaseStream.Length)
            throw new InvalidDataException($"String length {len} exceeds file size.");
        return Encoding.UTF8.GetString(r.ReadBytes((int)len));
    }

    private static ulong AlignUp(ulong v) =>
        (v + (ulong)NnbSpec.Alignment - 1) / (ulong)NnbSpec.Alignment * (ulong)NnbSpec.Alignment;
}
