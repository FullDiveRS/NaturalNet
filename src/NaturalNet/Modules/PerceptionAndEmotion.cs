using NaturalNet.Mind;
using NaturalNet.NaturalNetwork;

namespace NaturalNet.Modules;

/// <summary>
/// Perception module: runs the Natural Network pipeline (tokenize → neural
/// merge → phrase ids) and publishes the result on the shared context.
/// </summary>
public sealed class NaturalNetworkModule(NaturalNetworkModel model) : ICognitiveModule
{
    /// <inheritdoc />
    public string Name => "natural-network";

    /// <inheritdoc />
    public int Order => 30;

    /// <summary>The model backing perception.</summary>
    public NaturalNetworkModel Model { get; } = model;

    /// <inheritdoc />
    public void Process(CognitiveContext ctx)
    {
        ctx.RawTokens = Model.Tokenize(ctx.Input.Text);
        var result = Model.MergeTokens(ctx.RawTokens);
        ctx.MergedTokens = result.FinalTokens;
        ctx.PhraseIds = result.FinalTokens.Select(Model.Vocab.IdOf).ToList();
        ctx.LastMergeProbability = result.Steps.Count > 0 ? result.Steps[^1].Probability : 0.0;
        ctx.Scratch["merge_result"] = result;

        ctx.Note(Name,
            result.Steps.Count > 0
                ? $"merged {ctx.RawTokens.Count} raw tokens into {result.FinalTokens.Count} phrase token(s) via {result.Steps.Count} merge(s), last p={ctx.LastMergeProbability:0.000}"
                : $"kept {ctx.RawTokens.Count} raw token(s) unchanged (no merge above {Model.MergeThreshold:0.00})",
            asThought: true);
    }
}

/// <summary>
/// OCC-style keyword appraisal: matches emotion words in the stimulus and
/// produces a valence/arousal snapshot. Neuroticism amplifies negative valence.
/// </summary>
public sealed class EmotionModule : ICognitiveModule
{
    private static readonly Dictionary<string, string[]> Lexicon = new(StringComparer.Ordinal)
    {
        ["joy"] = ["love", "happy", "great", "awesome", "glad", "nice", "thanks", "wonderful", "fun", "yay"],
        ["surprise"] = ["wow", "whoa", "surprised", "unbelievable"],
        ["sadness"] = ["sad", "sorry", "miss", "lonely", "upset", "tired"],
        ["fear"] = ["scared", "afraid", "worried", "nervous", "anxious"],
        ["anger"] = ["angry", "hate", "mad", "furious", "annoyed"],
    };

    private static readonly (string Name, double Valence, double Arousal)[] Profile =
    [
        ("joy", 0.8, 0.6),
        ("surprise", 0.3, 0.7),
        ("sadness", -0.6, 0.3),
        ("fear", -0.5, 0.8),
        ("anger", -0.8, 0.9),
    ];

    /// <inheritdoc />
    public string Name => "emotion";

    /// <inheritdoc />
    public int Order => 40;

    /// <inheritdoc />
    public void Process(CognitiveContext ctx)
    {
        var tokens = ctx.RawTokens.Count > 0
            ? ctx.RawTokens
            : ctx.Input.Text.ToLowerInvariant().Split(' ', StringSplitOptions.RemoveEmptyEntries);

        (string Name, double Valence, double Arousal) best = ("neutral", 0.0, 0.1);
        var bestHits = 0;
        foreach (var (emotion, valence, arousal) in Profile)
        {
            var hits = Lexicon[emotion].Count(w => tokens.Contains(w));
            if (hits > bestHits)
            {
                bestHits = hits;
                best = (emotion, valence, arousal);
            }
        }

        var v = best.Valence;
        if (v < 0) v *= 1.0 + 0.5 * ctx.Personality.Neuroticism; // sensitive minds feel negativity harder
        v = Math.Clamp(v, -1.0, 1.0);

        ctx.Emotion = new EmotionState(best.Name, v, best.Arousal);
        ctx.Note(Name, bestHits > 0
                ? $"appraised '{best.Name}' from {bestHits} cue(s): valence {v:+0.00;-0.00}, arousal {best.Arousal:0.00}"
                : "no emotion cues found, staying neutral",
            asThought: true);
    }
}
