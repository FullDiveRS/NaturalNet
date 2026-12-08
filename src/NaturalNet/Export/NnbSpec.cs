namespace NaturalNet.Export;

/// <summary>
/// Data types supported by key-value metadata entries in a <c>.nnb</c> file.
/// The layout mirrors the GGUF metadata model (type tag followed by a raw
/// little-endian payload) so tooling written against GGUF-style files feels familiar.
/// </summary>
public enum NnbValueType : uint
{
    /// <summary>8-bit unsigned integer.</summary>
    UInt8 = 0,
    /// <summary>8-bit signed integer.</summary>
    Int8 = 1,
    /// <summary>16-bit unsigned integer.</summary>
    UInt16 = 2,
    /// <summary>16-bit signed integer.</summary>
    Int16 = 3,
    /// <summary>32-bit unsigned integer.</summary>
    UInt32 = 4,
    /// <summary>32-bit signed integer.</summary>
    Int32 = 5,
    /// <summary>32-bit IEEE-754 float.</summary>
    Float32 = 6,
    /// <summary>Boolean, stored as one byte (0 or 1).</summary>
    Bool = 7,
    /// <summary>UTF-8 string, length-prefixed with a UInt64.</summary>
    String = 8,
    /// <summary>Homogeneous array: element type (UInt32), count (UInt64), then elements.</summary>
    Array = 9,
    /// <summary>64-bit unsigned integer.</summary>
    UInt64 = 10,
    /// <summary>64-bit signed integer.</summary>
    Int64 = 11,
    /// <summary>64-bit IEEE-754 float.</summary>
    Float64 = 12,
}

/// <summary>Tensor encodings supported by the <c>.nnb</c> data section.</summary>
public enum NnbTensorType : uint
{
    /// <summary>Row-major little-endian 32-bit IEEE-754 floats.</summary>
    Float32 = 0,
}

/// <summary>GGUF-style magic + version written at the start of every <c>.nnb</c> file.</summary>
public static class NnbSpec
{
    /// <summary>ASCII file magic ("NNB1").</summary>
    public const string Magic = "NNB1";

    /// <summary>Current format version.</summary>
    public const uint Version = 1;

    /// <summary>Alignment (in bytes) of the tensor data section, matching GGUF's 32-byte default.</summary>
    public const int Alignment = 32;
}
