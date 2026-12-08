namespace NaturalNet.Export;

/// <summary>
/// A typed metadata value inside a <c>.nnb</c> file. Create instances with the
/// static factories (<see cref="FromString"/>, <see cref="FromUInt32"/>, ...) and
/// read them back with the typed getters.
/// </summary>
public sealed class NnbValue : IEquatable<NnbValue>
{
    /// <summary>Type tag carried in the file.</summary>
    public NnbValueType Type { get; }

    private readonly object _raw;

    private NnbValue(NnbValueType type, object raw)
    {
        Type = type;
        _raw = raw;
    }

    /// <summary>Creates a UInt8 value.</summary>
    public static NnbValue FromByte(byte v) => new(NnbValueType.UInt8, v);
    /// <summary>Creates an Int8 value.</summary>
    public static NnbValue FromSByte(sbyte v) => new(NnbValueType.Int8, v);
    /// <summary>Creates a UInt16 value.</summary>
    public static NnbValue FromUShort(ushort v) => new(NnbValueType.UInt16, v);
    /// <summary>Creates an Int16 value.</summary>
    public static NnbValue FromShort(short v) => new(NnbValueType.Int16, v);
    /// <summary>Creates a UInt32 value.</summary>
    public static NnbValue FromUInt32(uint v) => new(NnbValueType.UInt32, v);
    /// <summary>Creates an Int32 value.</summary>
    public static NnbValue FromInt32(int v) => new(NnbValueType.Int32, v);
    /// <summary>Creates a UInt64 value.</summary>
    public static NnbValue FromUInt64(ulong v) => new(NnbValueType.UInt64, v);
    /// <summary>Creates an Int64 value.</summary>
    public static NnbValue FromInt64(long v) => new(NnbValueType.Int64, v);
    /// <summary>Creates a Float32 value.</summary>
    public static NnbValue FromFloat32(float v) => new(NnbValueType.Float32, v);
    /// <summary>Creates a Float64 value.</summary>
    public static NnbValue FromFloat64(double v) => new(NnbValueType.Float64, v);
    /// <summary>Creates a Bool value.</summary>
    public static NnbValue FromBool(bool v) => new(NnbValueType.Bool, v);
    /// <summary>Creates a String value.</summary>
    public static NnbValue FromString(string v) => new(NnbValueType.String, v);

    /// <summary>Creates a homogeneous array value. All elements must share the same scalar type.</summary>
    public static NnbValue FromArray(NnbValue[] elements)
    {
        if (elements.Length == 0)
            throw new ArgumentException("Cannot infer the element type of an empty array; arrays must be non-empty.", nameof(elements));
        var elemType = elements[0].Type;
        if (elements.Any(e => e.Type != elemType))
            throw new ArgumentException("All array elements must have the same type.", nameof(elements));
        if (elemType == NnbValueType.Array)
            throw new ArgumentException("Nested arrays are not supported.", nameof(elements));
        return new NnbValue(NnbValueType.Array, (NnbValue[])elements.Clone());
    }

    /// <summary>Convenience factory for a string array.</summary>
    public static NnbValue FromStringArray(IReadOnlyList<string> values) =>
        FromArray(values.Select(FromString).ToArray());

    /// <summary>Convenience factory for a float array.</summary>
    public static NnbValue FromFloat32Array(IReadOnlyList<float> values) =>
        FromArray(values.Select(FromFloat32).ToArray());

    /// <summary>Reads a scalar payload. Throws if the type differs from <typeparamref name="T"/>.</summary>
    public T As<T>() => (T)_raw;

    /// <summary>Reads a string payload.</summary>
    public string AsString() => Type == NnbValueType.String
        ? (string)_raw
        : throw new InvalidCastException($"Value is {Type}, not String.");

    /// <summary>Reads an array payload.</summary>
    public NnbValue[] AsArray() => Type == NnbValueType.Array
        ? (NnbValue[])_raw
        : throw new InvalidCastException($"Value is {Type}, not Array.");

    /// <summary>Reads an array payload as strings.</summary>
    public string[] AsStringArray() => AsArray().Select(e => e.AsString()).ToArray();

    /// <summary>Reads an array payload as floats.</summary>
    public float[] AsFloat32Array() => AsArray().Select(e => e.As<float>()).ToArray();

    /// <inheritdoc />
    public override bool Equals(object? obj) => Equals(obj as NnbValue);

    /// <inheritdoc />
    public bool Equals(NnbValue? other)
    {
        if (other is null || other.Type != Type) return false;
        return Type == NnbValueType.Array
            ? ((NnbValue[])_raw).SequenceEqual((NnbValue[])other._raw)
            : Equals(_raw, other._raw);
    }

    /// <inheritdoc />
    public override int GetHashCode()
    {
        var h = Type.GetHashCode();
        if (Type == NnbValueType.Array)
        {
            foreach (var e in (NnbValue[])_raw) h = h * 31 + e.GetHashCode();
        }
        else
        {
            h = h * 31 + (_raw?.GetHashCode() ?? 0);
        }
        return h;
    }

    /// <inheritdoc />
    public override string ToString() => Type == NnbValueType.Array
        ? $"[{string.Join(", ", AsArray().Select(a => a.ToString()))}]"
        : _raw?.ToString() ?? "null";
}
