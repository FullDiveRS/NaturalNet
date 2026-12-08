using NaturalNet.Mind;

namespace NaturalNet.Modules;

/// <summary>Picks the highest-priority incomplete goal as the cycle's focus and nudges its progress when the stimulus mentions it.</summary>
public sealed class GoalsModule(IEnumerable<Goal> goals) : ICognitiveModule
{
    private readonly List<Goal> _goals = goals.ToList();

    /// <inheritdoc />
    public string Name => "goals";

    /// <inheritdoc />
    public int Order => 60;

    /// <summary>Goals managed by this module.</summary>
    public IReadOnlyList<Goal> Goals => _goals;

    /// <summary>Progress increment applied when the stimulus mentions a goal (0..1).</summary>
    public double MentionBoost { get; set; } = 0.1;

    /// <inheritdoc />
    public void Process(CognitiveContext ctx)
    {
        var focus = _goals
            .Where(g => !g.IsComplete)
            .OrderByDescending(g => g.Priority)
            .ThenBy(g => g.Name, StringComparer.Ordinal)
            .FirstOrDefault();
        ctx.FocusGoal = focus;
        if (focus is null)
        {
            ctx.Note(Name, "no open goals");
            return;
        }

        var tokens = ctx.RawTokens.Count > 0
            ? ctx.RawTokens
            : ctx.Input.Text.ToLowerInvariant().Split(' ', StringSplitOptions.RemoveEmptyEntries);
        var goalWords = focus.Name.ToLowerInvariant().Split(' ', StringSplitOptions.RemoveEmptyEntries);
        if (tokens.Any(t => goalWords.Contains(t)))
        {
            focus.Progress = Math.Min(1.0, focus.Progress + MentionBoost);
            ctx.Note(Name, $"goal '{focus.Name}' mentioned — progress → {focus.Progress:0.0}", asThought: true);
        }
        else
        {
            ctx.Note(Name, $"focus goal '{focus.Name}' (priority {focus.Priority:0.0}, progress {focus.Progress:0.0})");
        }
    }
}

/// <summary>Builds the chain of thought: a short deterministic deliberation over what earlier modules observed.</summary>
public sealed class ThinkingModule : ICognitiveModule
{
    /// <inheritdoc />
    public string Name => "thinking";

    /// <inheritdoc />
    public int Order => 70;

    /// <inheritdoc />
    public void Process(CognitiveContext ctx)
    {
        var t = ctx.Thoughts;
        t.Add($"i perceived {ctx.MergedTokens.Count} phrase token(s) from {ctx.RawTokens.Count} word(s)");
        if (ctx.RecalledMemories.Count > 0)
            t.Add($"this reminds me of: \"{ctx.RecalledMemories[0].Text}\"");
        if (ctx.DerivedFacts.Count > 0)
            t.Add($"i worked out: {string.Join("; ", ctx.DerivedFacts.Select(f => f.ToString()))}");
        if (ctx.Emotion.Primary != "neutral")
            t.Add($"i feel {ctx.Emotion.Primary} (valence {ctx.Emotion.Valence:+0.00;-0.00})");
        if (ctx.Personality.Openness >= 0.7)
            t.Add("my curiosity is high, so i will explore this openly");
        if (ctx.Personality.Conscientiousness >= 0.7)
            t.Add("i am thorough by nature, so i double-checked the details");
        if (ctx.FocusGoal is not null)
            t.Add($"my focus goal is '{ctx.FocusGoal.Name}'");
        ctx.Note(Name, $"deliberated {t.Steps.Count} thought step(s)");
    }
}

/// <summary>
/// Self-learning: when perception produced phrase tokens the vocabulary has
/// never seen, they are added as new phrase tokens so future messages match
/// them instantly (exactly like Cognify's learning module, but for the
/// Natural Network's phrase vocabulary).
/// </summary>
public sealed class LearningModule(NaturalNet.NaturalNetwork.NaturalNetworkModel model) : ICognitiveModule
{
    /// <inheritdoc />
    public string Name => "learning";

    /// <inheritdoc />
    public int Order => 80;

    /// <summary>The model new phrases are written into.</summary>
    public NaturalNet.NaturalNetwork.NaturalNetworkModel Model { get; } = model;

    /// <inheritdoc />
    public void Process(CognitiveContext ctx)
    {
        if (!Model.LearningEnabled)
        {
            ctx.Note(Name, "learning disabled");
            return;
        }

        var learned = new List<string>();
        foreach (var token in ctx.MergedTokens)
        {
            if (Model.Vocab.IdOf(token) < 0 && Model.LearnPhrase(token))
                learned.Add(token);
        }
        ctx.LearnedNewPhrase = learned.Count > 0;
        ctx.Note(Name, learned.Count > 0
                ? $"learned {learned.Count} new phrase token(s): {string.Join(" | ", learned)} (vocab size {Model.Vocab.Count})"
                : "everything was already known",
            asThought: true);
    }
}

/// <summary>
/// Assembles the cycle's answer, in priority order: a learned reply for a
/// merged phrase token (instant dictionary hit), a symbolic answer derived by
/// reasoning, or a personality-flavored fallback.
/// </summary>
public sealed class ResponseModule(NaturalNet.NaturalNetwork.NaturalNetworkModel? model) : ICognitiveModule
{
    /// <inheritdoc />
    public string Name => "response";

    /// <inheritdoc />
    public int Order => 90;

    /// <summary>Model used for learned-reply lookups (may be null for reasoning-only minds).</summary>
    public NaturalNet.NaturalNetwork.NaturalNetworkModel? Model { get; } = model;

    /// <inheritdoc />
    public void Process(CognitiveContext ctx)
    {
        if (Model is not null)
        {
            foreach (var token in ctx.MergedTokens)
            {
                var reply = Model.Respond(token);
                if (reply is null) continue;
                ctx.Response = reply;
                ctx.Confidence = 0.95;
                ctx.Note(Name, $"phrase token '{token}' matched a learned reply", asThought: true);
                return;
            }
        }

        var answer = ctx.DerivedFacts.FirstOrDefault(f => f.Predicate == "answer");
        if (answer is not null)
        {
            ctx.Response = answer.Value;
            ctx.Confidence = 0.85;
            ctx.Note(Name, $"answered from knowledge base: {answer.Value}", asThought: true);
            return;
        }

        if (ctx.Personality.Agreeableness >= 0.6)
        {
            ctx.Response = "i hear you — tell me more!";
        }
        else if (ctx.Personality.Openness >= 0.6)
        {
            ctx.Response = "that's new to me; i just learned it. what should i say back?";
        }
        else
        {
            ctx.Response = "noted.";
        }
        ctx.Confidence = 0.4;
        ctx.Note(Name, "no learned phrase matched; using personality fallback", asThought: true);
    }
}
