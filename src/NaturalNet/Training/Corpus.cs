using System.Text.Json;

namespace NaturalNet.Training;

/// <summary>One labeled corpus entry: raw text, optional phrase spans (token index ranges, inclusive), optional replies.</summary>
/// <param name="Text">Raw sentence text.</param>
/// <param name="Phrases">Inclusive token-index spans <c>[start, end]</c> marking ground-truth phrase tokens; when null the whole sentence is one phrase.</param>
/// <param name="Replies">Replies the chat mind may answer with.</param>
public sealed record CorpusSentence(string Text, int[][]? Phrases = null, string[]? Replies = null)
{
    /// <summary>Effective spans: the provided ones, or the whole sentence as a single span.</summary>
    public (int Start, int End)[] EffectiveSpans(int tokenCount) =>
        Phrases is { Length: > 0 }
            ? Phrases.Select(s => (s[0], s[1])).ToArray()
            : [(0, tokenCount - 1)];
}

/// <summary>A training corpus: named collection of labeled sentences.</summary>
/// <param name="Name">Corpus name.</param>
/// <param name="Sentences">Labeled sentences.</param>
public sealed record Corpus(string Name, IReadOnlyList<CorpusSentence> Sentences)
{
    /// <summary>Deserializes a corpus from JSON: <c>{"name": "...", "sentences": [{"text": "...", "phrases": [[0,1],[2,4]], "replies": ["..."]}]}</c>.</summary>
    public static Corpus Load(string path) => Parse(File.ReadAllText(path));

    /// <summary>Deserializes a corpus from a JSON string.</summary>
    public static Corpus Parse(string json)
    {
        var options = new JsonSerializerOptions { PropertyNameCaseInsensitive = true, ReadCommentHandling = JsonCommentHandling.Skip };
        var dto = JsonSerializer.Deserialize<CorpusDto>(json, options)
                  ?? throw new InvalidDataException("Corpus JSON parsed to null.");
        if (dto.Sentences is null || dto.Sentences.Count == 0)
            throw new InvalidDataException("Corpus must contain at least one sentence.");
        return new Corpus(dto.Name ?? "corpus", dto.Sentences.ToList());
    }

    private sealed record CorpusDto(string? Name, List<CorpusSentence>? Sentences);
}
