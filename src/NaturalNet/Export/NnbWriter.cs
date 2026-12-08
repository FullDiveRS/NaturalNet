using System.Buffers.Binary;
using System.Text;

namespace NaturalNet.Export;

/// <summary>
/// Writes models to the GGUF-style <c>.nnb</c> (NaturalNet Binary) container:
/// a magic header, typed key-value metadata, a tensor info table, and an
/// aligned tensor data section. Everything is little-endian.
/// </summary>
public sealed class NnbWriter
{
    private readonly List<(string Key, NnbValue Value)> _metadata = new();
    private readonly List<NnbTensor> _tensors = new();

    /// <summary>Number of metadata entries collected so far.</summary>
    public int MetadataCount => _metadata.Count;

    /// <summary>Number of tensors collected so far.</summary>
    public int TensorCount => _tensors.Count;

    /// <summary>Adds a metadata key-value pair. Duplicate keys are rejected.</summary>
    public NnbWriter Add(string key, NnbValue value)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(key);
        ArgumentNullException.ThrowIfNull(value);
        if (_metadata.Any(kv => kv.Key == key))
            throw new InvalidOperationException($"Metadata key '{key}' was added twice.");
        _metadata.Add((key, value));
        return this;
    }

    /// <summary>Adds a Float32 tensor. Names must be unique.</summary>
    public NnbWriter AddTensor(NnbTensor tensor)
    {
        ArgumentNullException.ThrowIfNull(tensor);
        tensor.Validate();
        if (_tensors.Any(t => t.Name == tensor.Name))
            throw new InvalidOperationException($"Tensor '{tensor.Name}' was added twice.");
        _tensors.Add(tensor);
        return this;
    }

    /// <summary>Serializes the collected metadata and tensors to a file.</summary>
    public void WriteTo(string path)
    {
        using var fs = File.Create(path);
        WriteTo(fs);
    }

    /// <summary>Serializes the collected metadata and tensors to a stream.</summary>
    public void WriteTo(Stream output)
    {
        var body = new MemoryStream();
        using (var w = new BinaryWriter(body, Encoding.UTF8, leaveOpen: true))
        {
            w.Write(Encoding.ASCII.GetBytes(NnbSpec.Magic));
            w.Write(NnbSpec.Version);
            w.Write((ulong)_tensors.Count);
            w.Write((ulong)_metadata.Count);

            foreach (var (key, value) in _metadata)
            {
                WriteString(w, key);
                w.Write((uint)value.Type);
                WriteValue(w, value);
            }

            // Tensor info table. Offsets are relative to the data section start
            // and each tensor begins on an Alignment-byte boundary (GGUF-style).
            ulong dataOffset = 0;
            foreach (var t in _tensors)
            {
                dataOffset = AlignUp(dataOffset);
                WriteString(w, t.Name);
                w.Write((uint)t.Dims.Length);
                foreach (var d in t.Dims) w.Write(d);
                w.Write((uint)NnbTensorType.Float32);
                w.Write(dataOffset);
                dataOffset += (ulong)((long)t.ElementCount * sizeof(float));
            }
        }

        // Data section starts on an aligned boundary; copy header+meta+infos then data.
        var headerLen = (ulong)body.Length;
        var dataStart = AlignUp(headerLen);
        body.Position = 0;
        body.CopyTo(output);

        var pad = (int)(dataStart - headerLen);
        for (var i = 0; i < pad; i++) output.WriteByte(0);

        var scratch = new byte[sizeof(float)];
        foreach (var t in _tensors)
        {
            foreach (var f in t.Data)
            {
                BinaryPrimitives.WriteSingleLittleEndian(scratch, f);
                output.Write(scratch);
            }
            var used = (ulong)((long)t.Data.Length * sizeof(float));
            var padding = (int)(AlignUp(used) - used);
            for (var i = 0; i < padding; i++) output.WriteByte(0);
        }
        output.Flush();
    }

    private static void WriteValue(BinaryWriter w, NnbValue value)
    {
        switch (value.Type)
        {
            case NnbValueType.UInt8: w.Write(value.As<byte>()); break;
            case NnbValueType.Int8: w.Write(value.As<sbyte>()); break;
            case NnbValueType.UInt16: w.Write(value.As<ushort>()); break;
            case NnbValueType.Int16: w.Write(value.As<short>()); break;
            case NnbValueType.UInt32: w.Write(value.As<uint>()); break;
            case NnbValueType.Int32: w.Write(value.As<int>()); break;
            case NnbValueType.UInt64: w.Write(value.As<ulong>()); break;
            case NnbValueType.Int64: w.Write(value.As<long>()); break;
            case NnbValueType.Float32: w.Write(value.As<float>()); break;
            case NnbValueType.Float64: w.Write(value.As<double>()); break;
            case NnbValueType.Bool: w.Write(value.As<bool>()); break;
            case NnbValueType.String: WriteString(w, value.AsString()); break;
            case NnbValueType.Array:
                var elems = value.AsArray();
                w.Write((uint)elems[0].Type);
                w.Write((ulong)elems.Length);
                foreach (var e in elems) WriteValue(w, e);
                break;
            default:
                throw new InvalidOperationException($"Unsupported value type {value.Type}.");
        }
    }

    private static void WriteString(BinaryWriter w, string s)
    {
        var bytes = Encoding.UTF8.GetBytes(s);
        w.Write((ulong)bytes.Length);
        w.Write(bytes);
    }

    private static ulong AlignUp(ulong v) =>
        (v + (ulong)NnbSpec.Alignment - 1) / (ulong)NnbSpec.Alignment * (ulong)NnbSpec.Alignment;
}
