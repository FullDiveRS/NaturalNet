namespace NaturalNet.NaturalNetwork;

/// <summary>
/// Learned phrase → reply mappings. After the Natural Network collapses a
/// sentence into one phrase token, answering a chat message becomes a single
/// dictionary lookup here — that is what makes chatting "easy".
/// </summary>
public sealed class ResponseMemory
{
    private readonly Dictionary<string, List<string>> _map = new(StringComparer.Ordinal);

    /// <summary>Number of phrases with at least one learned reply.</summary>
    public int Count => _map.Count;

    /// <summary>Phrase keys with learned replies (in insertion order).</summary>
    public IReadOnlyList<string> Keys => _map.Keys.ToList();

    /// <summary>Registers a reply for a phrase. Duplicates of the exact same pair are ignored.</summary>
    public void Add(string phrase, string reply)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(phrase);
        ArgumentException.ThrowIfNullOrWhiteSpace(reply);
        if (!_map.TryGetValue(phrase.Trim(), out var list))
        {
            list = new List<string>();
            _map[phrase.Trim()] = list;
        }
        if (!list.Contains(reply, StringComparer.Ordinal)) list.Add(reply);
    }

    /// <summary>All replies learned for a phrase, or <c>null</c> when none.</summary>
    public IReadOnlyList<string>? RepliesFor(string phrase) =>
        _map.TryGetValue(phrase.Trim(), out var list) ? list : null;

    /// <summary>First reply for a phrase, or <c>null</c> when none.</summary>
    public string? ReplyFor(string phrase) => RepliesFor(phrase)?.FirstOrDefault();

    /// <summary>Enumerates (phrase, replies) pairs for export.</summary>
    public IEnumerable<KeyValuePair<string, IReadOnlyList<string>>> Entries() =>
        _map.Select(kv => new KeyValuePair<string, IReadOnlyList<string>>(kv.Key, kv.Value));
}

/// <summary>Result of encoding a raw text through the Natural Network pipeline.</summary>
/// <param name="RawTokens">Tokens straight from the tokenizer.</param>
/// <param name="MergedTokens">Phrase tokens after merging.</param>
/// <param name="PhraseIds">Vocabulary id per merged token (<c>-1</c> when unknown).</param>
public sealed record EncodedText(
    IReadOnlyList<string> RawTokens,
    IReadOnlyList<string> MergedTokens,
    IReadOnlyList<int> PhraseIds);
