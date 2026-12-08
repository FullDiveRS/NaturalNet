namespace NaturalNet.Export;

/// <summary>
/// A named tensor stored in the <c>.nnb</c> data section. Data is row-major
/// with dimensions listed outermost-first, matching GGUF conventions.
/// </summary>
/// <param name="Name">Tensor name, e.g. <c>merge.w1</c>.</param>
/// <param name="Dims">Shape, e.g. <c>[54, 24]</c>.</param>
/// <param name="Data">Row-major float payload; length must equal the product of <paramref name="Dims"/>.</param>
public sealed record NnbTensor(string Name, ulong[] Dims, float[] Data)
{
    /// <summary>Number of elements implied by <see cref="Dims"/>.</summary>
    public ulong ElementCount => Dims.Aggregate(1UL, (a, d) => a * d);

    internal void Validate()
    {
        if (string.IsNullOrWhiteSpace(Name))
            throw new ArgumentException("Tensor name must not be empty.", nameof(Name));
        if (Dims.Length == 0)
            throw new ArgumentException($"Tensor '{Name}' must have at least one dimension.", nameof(Dims));
        if ((ulong)Data.LongLength != ElementCount)
            throw new ArgumentException(
                $"Tensor '{Name}' declares {ElementCount} elements but carries {Data.LongLength}.", nameof(Data));
    }
}
