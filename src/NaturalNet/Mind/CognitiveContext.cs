namespace NaturalNet.Mind;

/// <summary>One trace entry: which module wrote it and what it observed.</summary>
/// <param name="Module">Module name.</param>
/// <param name="Note">Human-readable note.</param>
public sealed record TraceEntry(string Module, string Note)
{
    /// <inheritdoc />
    public override string ToString() => $"[{Module}] {Note}";
}

/// <summary>
/// The shared workspace one cognitive cycle operates on. Modules run in a
/// fixed order and each reads what earlier modules wrote and writes what
/// later modules need — mirroring Cognify's CognitiveContext pattern.
/// </summary>
public sealed class CognitiveContext
{
    /// <summary>The incoming stimulus.</summary>
    public Stimulus Input { get; }

    /// <summary>Creates a context for a stimulus.</summary>
    public CognitiveContext(Stimulus input) => Input = input;

    /// <summary>Personality applied by the personality module.</summary>
    public PersonalityTraits Personality { get; set; } = PersonalityTraits.Neutral;

    /// <summary>Raw tokens produced by the tokenizer.</summary>
    public IReadOnlyList<string> RawTokens { get; set; } = Array.Empty<string>();

    /// <summary>Phrase tokens produced by the Natural Network merger.</summary>
    public IReadOnlyList<string> MergedTokens { get; set; } = Array.Empty<string>();

    /// <summary>Vocabulary ids of the merged tokens (<c>-1</c> = unknown).</summary>
    public IReadOnlyList<int> PhraseIds { get; set; } = Array.Empty<int>();

    /// <summary>Merge probability of the last merge round (0 when nothing merged).</summary>
    public double LastMergeProbability { get; set; }

    /// <summary>Emotion appraised by the emotion module.</summary>
    public EmotionState Emotion { get; set; } = EmotionState.Neutral;

    /// <summary>Facts derived during this cycle (QA answers, rule conclusions).</summary>
    public List<Fact> DerivedFacts { get; } = new();

    /// <summary>Similar memories recalled by the memory module.</summary>
    public List<EpisodicMemory> RecalledMemories { get; } = new();

    /// <summary>Goal chosen as the current focus.</summary>
    public Goal? FocusGoal { get; set; }

    /// <summary>True when the learning module added a new phrase token this cycle.</summary>
    public bool LearnedNewPhrase { get; set; }

    /// <summary>Final response text (set by the response module).</summary>
    public string? Response { get; set; }

    /// <summary>Confidence of the response, 0..1.</summary>
    public double Confidence { get; set; } = 0.5;

    /// <summary>Chain of thought accumulated during the cycle.</summary>
    public ChainOfThought Thoughts { get; } = new();

    /// <summary>Full trace of the cycle.</summary>
    public List<TraceEntry> Trace { get; } = new();

    /// <summary>Free-form scratch space for custom modules.</summary>
    public Dictionary<string, object> Scratch { get; } = new();

    /// <summary>Convenience: records a trace entry and a matching thought.</summary>
    public void Note(string module, string note, bool asThought = false)
    {
        Trace.Add(new TraceEntry(module, note));
        if (asThought) Thoughts.Add(note);
    }
}

/// <summary>Everything a <see cref="Mind"/> wants to tell the caller about one cycle.</summary>
/// <param name="Text">Response text.</param>
/// <param name="Confidence">Response confidence 0..1.</param>
/// <param name="MergedTokens">Phrase tokens the Natural Network produced.</param>
/// <param name="RawTokens">Tokens before merging.</param>
/// <param name="Emotion">Appraised emotion.</param>
/// <param name="Thoughts">Chain of thought.</param>
/// <param name="Trace">Module trace.</param>
public sealed record MindResponse(
    string Text,
    double Confidence,
    IReadOnlyList<string> MergedTokens,
    IReadOnlyList<string> RawTokens,
    EmotionState Emotion,
    IReadOnlyList<string> Thoughts,
    IReadOnlyList<TraceEntry> Trace);

/// <summary>A pluggable cognitive module that runs at a fixed point in the cycle.</summary>
public interface ICognitiveModule
{
    /// <summary>Module name (also used in trace entries).</summary>
    string Name { get; }

    /// <summary>Position in the cognitive cycle; modules run in ascending order.</summary>
    int Order { get; }

    /// <summary>Processes the shared context in place.</summary>
    void Process(CognitiveContext context);
}
