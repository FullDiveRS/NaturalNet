namespace NaturalNet.NaturalNetwork;

/// <summary>
/// Builds the feature vector the <see cref="MergeNet"/> scores for one adjacent
/// token pair: hashed embeddings of the left token, the right token and the
/// joined pair, plus six scalar shape features (lengths, capitalization,
/// trailing punctuation, and whether the pair is a known subphrase).
/// </summary>
public sealed class MergeFeatureBuilder
{
    /// <summary>Number of scalar (non-embedding) features.</summary>
    public const int ScalarCount = 6;

    private readonly HashEmbeddings _embeddings;
    private readonly SubphraseIndex _subphrases;

    /// <summary>Creates a builder over an embedding table and subphrase index.</summary>
    public MergeFeatureBuilder(HashEmbeddings embeddings, SubphraseIndex subphrases)
    {
        _embeddings = embeddings ?? throw new ArgumentNullException(nameof(embeddings));
        _subphrases = subphrases ?? throw new ArgumentNullException(nameof(subphrases));
    }

    /// <summary>Total input dimension: 3 × embedding dim + scalars.</summary>
    public int InputDim => _embeddings.Dim * 3 + ScalarCount;

    /// <summary>Builds the feature vector for the adjacent pair (<paramref name="left"/>, <paramref name="right"/>).</summary>
    public float[] Build(string left, string right)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(left);
        ArgumentException.ThrowIfNullOrWhiteSpace(right);

        var dim = _embeddings.Dim;
        var x = new float[InputDim];

        _embeddings.GetRow(left, x.AsSpan(0, dim));
        _embeddings.GetRow(right, x.AsSpan(dim, dim));
        _embeddings.GetRow(left + " " + right, x.AsSpan(dim * 2, dim));

        var scalarBase = dim * 3;
        x[scalarBase + 0] = Math.Min(left.Length / 20f, 1f);
        x[scalarBase + 1] = Math.Min(right.Length / 20f, 1f);
        x[scalarBase + 2] = char.IsUpper(left[0]) ? 1f : 0f;
        x[scalarBase + 3] = char.IsUpper(right[0]) ? 1f : 0f;
        x[scalarBase + 4] = char.IsPunctuation(left[^1]) ? 1f : 0f;
        x[scalarBase + 5] = _subphrases.Contains(left + " " + right) ? 1f : 0f;
        return x;
    }
}
