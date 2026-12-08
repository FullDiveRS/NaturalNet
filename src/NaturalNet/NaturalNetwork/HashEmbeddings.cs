using System.Text;

namespace NaturalNet.NaturalNetwork;

/// <summary>
/// Fixed-size hashed embedding table: every string is mapped to a bucket via
/// deterministic FNV-1a 64-bit hashing and reads a seeded random vector.
/// The table is created once (deterministically) and is exported as a tensor
/// so a saved model reproduces identical features after reload.
/// </summary>
public sealed class HashEmbeddings
{
    private readonly float[,] _table;

    /// <summary>Number of hash buckets (rows).</summary>
    public int Buckets { get; }

    /// <summary>Embedding dimension per bucket.</summary>
    public int Dim { get; }

    /// <summary>Creates the table with a deterministic seeded init.</summary>
    public HashEmbeddings(int buckets, int dim, int seed = 42)
    {
        if (buckets < 64) throw new ArgumentOutOfRangeException(nameof(buckets), "Need at least 64 buckets.");
        if (dim < 4) throw new ArgumentOutOfRangeException(nameof(dim), "Need at least 4 dimensions.");
        Buckets = buckets;
        Dim = dim;
        _table = new float[buckets, dim];
        var rng = new Random(seed);
        var scale = 0.5 / Math.Sqrt(dim);
        for (var b = 0; b < buckets; b++)
            for (var d = 0; d < dim; d++)
                _table[b, d] = (float)((rng.NextDouble() * 2.0 - 1.0) * scale);
    }

    /// <summary>Deterministic FNV-1a 64-bit hash of a UTF-8 string.</summary>
    public static ulong Hash(string text)
    {
        ulong h = 14695981039346656037UL;
        var bytes = Encoding.UTF8.GetBytes(text);
        foreach (var b in bytes)
        {
            h ^= b;
            h *= 1099511628211UL;
        }
        return h;
    }

    /// <summary>Bucket index for a string.</summary>
    public int BucketOf(string text) => (int)(Hash(text) % (ulong)Buckets);

    /// <summary>Copies the embedding row of <paramref name="text"/> into <paramref name="dest"/> (length <see cref="Dim"/>).</summary>
    public void GetRow(string text, Span<float> dest)
    {
        var b = BucketOf(text);
        for (var d = 0; d < Dim; d++) dest[d] = _table[b, d];
    }

    /// <summary>Returns a copy of the whole table for export.</summary>
    public float[,] Table => _table;
}
