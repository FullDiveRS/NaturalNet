namespace NaturalNet.Mind;

/// <summary>Input modality of a stimulus (text is the one fully supported today).</summary>
public enum StimulusModality
{
    /// <summary>Plain text (chat message, sentence).</summary>
    Text,
    /// <summary>Reserved for future vision modules.</summary>
    Image,
    /// <summary>Reserved for future audio modules.</summary>
    Audio,
    /// <summary>Reserved for future video modules.</summary>
    Video,
}

/// <summary>One incoming stimulus to a <see cref="Mind"/>.</summary>
/// <param name="Text">Raw content (for text stimuli).</param>
/// <param name="Modality">Modality of the stimulus.</param>
/// <param name="Speaker">Who sent it, when known.</param>
/// <param name="ReceivedAt">When the stimulus arrived.</param>
public sealed record Stimulus(
    string Text,
    StimulusModality Modality = StimulusModality.Text,
    string Speaker = "user",
    DateTimeOffset ReceivedAt = default)
{
    /// <summary>Creates a text stimulus stamped with the current time.</summary>
    public static Stimulus FromText(string text, string speaker = "user") =>
        new(text, StimulusModality.Text, speaker, DateTimeOffset.UtcNow);
}

/// <summary>Big Five personality traits, each clamped to [0, 1]. They colour how modules think and respond.</summary>
/// <param name="Openness">Curiosity / willingness to explore.</param>
/// <param name="Conscientiousness">Care and thoroughness.</param>
/// <param name="Extraversion">Social energy.</param>
/// <param name="Agreeableness">Warmth and friendliness.</param>
/// <param name="Neuroticism">Sensitivity to negative emotion.</param>
/// <param name="Label">A short human-readable personality name.</param>
public sealed record PersonalityTraits(
    double Openness,
    double Conscientiousness,
    double Extraversion,
    double Agreeableness,
    double Neuroticism,
    string Label = "adaptive")
{
    /// <summary>Balanced middle-of-the-scale traits.</summary>
    public static PersonalityTraits Neutral { get; } = new(0.5, 0.5, 0.5, 0.5, 0.5);

    /// <summary>High openness / extraversion / agreeableness — a curious, chatty character.</summary>
    public static PersonalityTraits Curious { get; } = new(0.9, 0.5, 0.8, 0.8, 0.3, "curious");

    private static double Clamp(double v) => Math.Clamp(v, 0.0, 1.0);

    /// <summary>Returns a copy with a new openness value.</summary>
    public PersonalityTraits WithOpenness(double v) => this with { Openness = Clamp(v) };
    /// <summary>Returns a copy with a new conscientiousness value.</summary>
    public PersonalityTraits WithConscientiousness(double v) => this with { Conscientiousness = Clamp(v) };
    /// <summary>Returns a copy with a new extraversion value.</summary>
    public PersonalityTraits WithExtraversion(double v) => this with { Extraversion = Clamp(v) };
    /// <summary>Returns a copy with a new agreeableness value.</summary>
    public PersonalityTraits WithAgreeableness(double v) => this with { Agreeableness = Clamp(v) };
    /// <summary>Returns a copy with a new neuroticism value.</summary>
    public PersonalityTraits WithNeuroticism(double v) => this with { Neuroticism = Clamp(v) };
}

/// <summary>Lightweight OCC-style emotion snapshot produced by the emotion module.</summary>
/// <param name="Primary">Dominant emotion label (e.g. joy, fear, neutral).</param>
/// <param name="Valence">Pleasantness from −1 (unpleasant) to +1 (pleasant).</param>
/// <param name="Arousal">Activation level from 0 (calm) to 1 (agitated).</param>
public sealed record EmotionState(string Primary, double Valence, double Arousal)
{
    /// <summary>Calm, emotionally neutral state.</summary>
    public static EmotionState Neutral { get; } = new("neutral", 0.0, 0.1);
}

/// <summary>Growable chain-of-thought collected during a cognitive cycle.</summary>
public sealed class ChainOfThought
{
    private readonly List<string> _steps = new();

    /// <summary>Thought steps in order.</summary>
    public IReadOnlyList<string> Steps => _steps;

    /// <summary>Appends a thought step.</summary>
    public void Add(string thought) => _steps.Add(thought);

    /// <inheritdoc />
    public override string ToString() => string.Join("\n", _steps);
}

/// <summary>A symbolic fact: <c>Subject Predicate Value</c>, e.g. <c>the sky is blue</c>.</summary>
/// <param name="Subject">What the fact is about.</param>
/// <param name="Predicate">The relation (usually <c>is</c> or <c>answer</c>).</param>
/// <param name="Value">The value of the relation.</param>
public sealed record Fact(string Subject, string Predicate, string Value)
{
    /// <inheritdoc />
    public override string ToString() => $"{Subject} {Predicate} {Value}";
}

/// <summary>
/// A symbolic inference rule: when all antecedent facts match the knowledge
/// base, the consequent fact is derived. Terms starting with <c>$</c> are
/// variables (bound consistently across the rule); <c>*</c> is a wildcard.
/// </summary>
/// <param name="When">Antecedent fact patterns.</param>
/// <param name="Then">Consequent fact pattern.</param>
public sealed record LogicRule(IReadOnlyList<Fact> When, Fact Then)
{
    /// <summary>Creates a rule from <paramref name="when"/> patterns to one consequent.</summary>
    public static LogicRule Of(Fact[] when, Fact then) => new(when, then);
}

/// <summary>A motivational goal the mind can pursue during cycles.</summary>
public sealed class Goal
{
    /// <summary>Creates a goal with a name and priority (higher = more urgent).</summary>
    public Goal(string name, double priority = 1.0)
    {
        Name = name;
        Priority = priority;
    }

    /// <summary>Goal name, e.g. <c>make the user smile</c>.</summary>
    public string Name { get; }

    /// <summary>Priority used to pick the focus goal.</summary>
    public double Priority { get; set; }

    /// <summary>Completion progress from 0 to 1.</summary>
    public double Progress { get; set; }

    /// <summary>True when progress reached 1.</summary>
    public bool IsComplete => Progress >= 1.0;
}

/// <summary>An episodic memory of a past stimulus, kept by the memory module.</summary>
/// <param name="Text">Original text.</param>
/// <param name="MergedPhrase">The merged phrase token(s) the Natural Network produced.</param>
/// <param name="Valence">Emotional valence at encoding time.</param>
/// <param name="Timestamp">When it was encoded.</param>
public sealed record EpisodicMemory(string Text, string MergedPhrase, double Valence, DateTimeOffset Timestamp)
{
    /// <summary>Distinct lowercase words of the text, for overlap-based recall.</summary>
    public HashSet<string> WordSet { get; } =
        new(Text.ToLowerInvariant().Split(' ', StringSplitOptions.RemoveEmptyEntries), StringComparer.Ordinal);
}
