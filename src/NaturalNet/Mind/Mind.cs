namespace NaturalNet.Mind;

/// <summary>
/// The cognitive kernel: a fixed set of modules runs one after another over a
/// shared <see cref="CognitiveContext"/> — stimulus → personality → memory →
/// perception (Natural Network) → emotion → reasoning → goals → thinking →
/// learning → response — and the cycle ends in a fully traced
/// <see cref="MindResponse"/>. Build minds with <see cref="MindBuilder"/>.
/// </summary>
public sealed class Mind
{
    /// <summary>Mind name.</summary>
    public string Name { get; }

    /// <summary>Modules in execution order.</summary>
    public IReadOnlyList<ICognitiveModule> Modules { get; }

    /// <summary>The Natural Network model wired into perception, or <c>null</c> when absent.</summary>
    public NaturalNet.NaturalNetwork.NaturalNetworkModel? NaturalNetwork { get; }

    internal Mind(string name, IReadOnlyList<ICognitiveModule> modules, NaturalNet.NaturalNetwork.NaturalNetworkModel? model)
    {
        Name = name;
        Modules = modules;
        NaturalNetwork = model;
    }

    /// <summary>Starts a builder for a new mind.</summary>
    public static MindBuilder CreateBuilder() => new();

    /// <summary>
    /// Runs one full cognitive cycle over a raw text stimulus and returns the
    /// assembled response with emotion, thoughts and trace.
    /// </summary>
    public MindResponse Run(string text)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        return Run(Stimulus.FromText(text));
    }

    /// <summary>Runs one full cognitive cycle over a stimulus.</summary>
    public MindResponse Run(Stimulus stimulus)
    {
        ArgumentNullException.ThrowIfNull(stimulus);
        var ctx = new CognitiveContext(stimulus);
        foreach (var module in Modules)
        {
            module.Process(ctx);
            ctx.Note(module.Name, $"{module.Name} done", asThought: false);
        }
        return Assemble(ctx);
    }

    private MindResponse Assemble(CognitiveContext ctx)
    {
        var text = ctx.Response ?? "(no response module registered)";
        return new MindResponse(
            text,
            ctx.Confidence,
            ctx.MergedTokens,
            ctx.RawTokens,
            ctx.Emotion,
            ctx.Thoughts.Steps,
            ctx.Trace);
    }
}
