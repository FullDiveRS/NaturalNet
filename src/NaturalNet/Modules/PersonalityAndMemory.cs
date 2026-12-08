using NaturalNet.Mind;

namespace NaturalNet.Modules;

/// <summary>Installs the mind's personality into the context at the start of every cycle.</summary>
public sealed class PersonalityModule(PersonalityTraits traits) : ICognitiveModule
{
    /// <inheritdoc />
    public string Name => "personality";

    /// <inheritdoc />
    public int Order => 10;

    /// <summary>The traits this module installs.</summary>
    public PersonalityTraits Traits { get; } = traits;

    /// <inheritdoc />
    public void Process(CognitiveContext ctx)
    {
        ctx.Personality = Traits;
        ctx.Note(Name, $"personality '{Traits.Label}' applied (openness {Traits.Openness:0.00}, agreeableness {Traits.Agreeableness:0.00})");
    }
}

/// <summary>
/// Episodic memory: recalls past stimuli whose words overlap the current one,
/// then encodes the current stimulus for future cycles.
/// </summary>
public sealed partial class MemoryModule : ICognitiveModule
{
    private readonly List<EpisodicMemory> _memories = new();

    /// <inheritdoc />
    public string Name => "memory";

    /// <inheritdoc />
    public int Order => 20;

    /// <summary>Memories stored so far.</summary>
    public int Count => _memories.Count;

    /// <summary>Maximum number of memories recalled per cycle.</summary>
    public int MaxRecalled { get; set; } = 3;

    /// <summary>Minimum Jaccard word-overlap to count as a recall.</summary>
    public double RecallThreshold { get; set; } = 0.34;

    /// <inheritdoc />
    public void Process(CognitiveContext ctx)
    {
        var words = WordSet(ctx.Input.Text);
        var recalled = _memories
            .Select(m => (Memory: m, Score: Jaccard(words, m.WordSet)))
            .Where(p => p.Score >= RecallThreshold)
            .OrderByDescending(p => p.Score)
            .ThenByDescending(p => p.Memory.Timestamp)
            .ThenBy(p => p.Memory.Text, StringComparer.Ordinal)
            .Take(MaxRecalled)
            .Select(p => p.Memory)
            .ToList();
        ctx.RecalledMemories.AddRange(recalled);
        ctx.Note(Name, recalled.Count > 0
            ? $"recalled {recalled.Count} similar memor{'y' + (recalled.Count == 1 ? "" : "ies")} of {Count} stored"
            : $"no similar memories among {Count} stored");

        _memories.Add(new EpisodicMemory(ctx.Input.Text, ctx.Input.Text, ctx.Emotion.Valence, ctx.Input.ReceivedAt));
    }

    private static double Jaccard(HashSet<string> a, HashSet<string> b)
    {
        if (a.Count == 0 || b.Count == 0) return 0;
        var inter = 0;
        foreach (var w in a) if (b.Contains(w)) inter++;
        return (double)inter / (a.Count + b.Count - inter);
    }

    private static HashSet<string> WordSet(string text) =>
        new(WordRegex().Matches(text.ToLowerInvariant()).Select(m => m.Value), StringComparer.Ordinal);

    [System.Text.RegularExpressions.GeneratedRegex(@"[\p{L}\p{N}]+")]
    private static partial System.Text.RegularExpressions.Regex WordRegex();
}
