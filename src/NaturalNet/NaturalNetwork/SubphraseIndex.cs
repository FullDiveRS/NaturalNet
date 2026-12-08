namespace NaturalNet.NaturalNetwork;

/// <summary>
/// Index of every contiguous word-sequence (subphrase) contained in known
/// vocabulary phrases. Used as a merge feature: when the pair of adjacent
/// tokens joined by a space is a subphrase of a learned phrase, merging is
/// almost always correct — this is the main "seen it before" signal that
/// lets the neural merger collapse trained sentences into single tokens.
/// </summary>
public sealed class SubphraseIndex
{
    private readonly HashSet<string> _set = new(StringComparer.Ordinal);

    /// <summary>Longest subphrase (in words) that gets indexed; keeps memory bounded for very long phrases.</summary>
    public int MaxSubphraseWords { get; }

    /// <summary>Number of distinct subphrases indexed.</summary>
    public int Count => _set.Count;

    /// <param name="maxSubphraseWords">Cap on indexed subphrase length in words (default 16).</param>
    public SubphraseIndex(int maxSubphraseWords = 16) => MaxSubphraseWords = maxSubphraseWords;

    /// <summary>Adds all contiguous subphrases of <paramref name="phrase"/> up to <see cref="MaxSubphraseWords"/> words.</summary>
    public void AddPhrase(string phrase)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(phrase);
        var words = phrase.Split(' ', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        for (var start = 0; start < words.Length; start++)
        {
            var max = Math.Min(words.Length, start + MaxSubphraseWords);
            for (var end = start + 1; end <= max; end++)
                _set.Add(string.Join(' ', words[start..end]));
        }
    }

    /// <summary>True when <paramref name="text"/> (space-joined words) is an indexed subphrase.</summary>
    public bool Contains(string text) => _set.Contains(text);
}
