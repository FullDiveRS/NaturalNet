namespace NaturalNet.NaturalNetwork;

/// <summary>
/// Ordered phrase vocabulary: each phrase (usually a multi-word chunk such as
/// <c>im just walking down the street in the city</c>) maps to a stable integer id.
/// Ids are assigned in insertion order and survive export/import.
/// </summary>
public sealed class PhraseVocabulary
{
    private readonly List<string> _phrases = new();
    private readonly Dictionary<string, int> _index = new(StringComparer.Ordinal);

    /// <summary>Number of phrases in the vocabulary.</summary>
    public int Count => _phrases.Count;

    /// <summary>All phrases in id order (read-only view).</summary>
    public IReadOnlyList<string> Phrases => _phrases;

    /// <summary>
    /// Adds a phrase if new and returns its id (existing id when already present).
    /// Empty/whitespace-only phrases are ignored and return <c>-1</c>.
    /// </summary>
    public int Add(string phrase)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(phrase);
        var normalized = Normalize(phrase);
        if (_index.TryGetValue(normalized, out var existing)) return existing;
        var id = _phrases.Count;
        _phrases.Add(normalized);
        _index[normalized] = id;
        return id;
    }

    /// <summary>Returns the id of <paramref name="phrase"/>, or <c>-1</c> when unknown.</summary>
    public int IdOf(string phrase) =>
        _index.TryGetValue(Normalize(phrase), out var id) ? id : -1;

    /// <summary>Returns the phrase for an id in range, or throws.</summary>
    public string PhraseOf(int id) =>
        (uint)id < (uint)_phrases.Count
            ? _phrases[id]
            : throw new ArgumentOutOfRangeException(nameof(id), $"No phrase with id {id}.");

    /// <summary>True when the exact phrase is present.</summary>
    public bool Contains(string phrase) => IdOf(phrase) >= 0;

    private static string Normalize(string phrase) => phrase.Trim();
}
