using NaturalNet.Modules;

namespace NaturalNet.Mind;

/// <summary>
/// Fluent builder for <see cref="Mind"/> instances.
/// <code>
/// var mind = Mind.CreateBuilder()
///     .WithName("nova")
///     .WithNaturalNetwork(model)
///     .WithPersonality(PersonalityTraits.Curious)
///     .Knows(new Fact("the capital of france", "is", "paris"))
///     .WithGoal(new Goal("make the user smile", 2.0))
///     .Build();
/// </code>
/// </summary>
public sealed class MindBuilder
{
    private string _name = "mind";
    private PersonalityTraits _personality = PersonalityTraits.Neutral;
    private NaturalNet.NaturalNetwork.NaturalNetworkModel? _model;
    private readonly List<Fact> _facts = new();
    private readonly List<LogicRule> _rules = new();
    private readonly List<Goal> _goals = new();
    private bool _memory = true;
    private bool _emotions = true;
    private bool _thinking = true;
    private bool _learning = true;
    private bool _responses = true;
    private readonly List<ICognitiveModule> _customModules = new();

    /// <summary>Sets the mind's name.</summary>
    public MindBuilder WithName(string name) { _name = name; return this; }

    /// <summary>Wires a Natural Network model into perception and (optionally) learning.</summary>
    public MindBuilder WithNaturalNetwork(NaturalNet.NaturalNetwork.NaturalNetworkModel model) { _model = model; return this; }

    /// <summary>Sets the personality traits used by every cycle.</summary>
    public MindBuilder WithPersonality(PersonalityTraits traits) { _personality = traits; return this; }

    /// <summary>Seeds the knowledge base with facts (repeatable).</summary>
    public MindBuilder Knows(params Fact[] facts) { _facts.AddRange(facts); return this; }

    /// <summary>Adds inference rules to the knowledge base (repeatable).</summary>
    public MindBuilder WithRule(LogicRule rule) { _rules.Add(rule); return this; }

    /// <summary>Adds goals the mind pursues (repeatable).</summary>
    public MindBuilder WithGoal(Goal goal) { _goals.Add(goal); return this; }

    /// <summary>Toggles the episodic memory module (default on).</summary>
    public MindBuilder WithMemory(bool enabled = true) { _memory = enabled; return this; }

    /// <summary>Toggles the emotion module (default on).</summary>
    public MindBuilder WithEmotions(bool enabled = true) { _emotions = enabled; return this; }

    /// <summary>Toggles the thinking module (default on).</summary>
    public MindBuilder WithThinking(bool enabled = true) { _thinking = enabled; return this; }

    /// <summary>Toggles online phrase learning from unknown inputs (default on).</summary>
    public MindBuilder WithLearning(bool enabled = true) { _learning = enabled; return this; }

    /// <summary>Toggles the response module (default on).</summary>
    public MindBuilder WithResponses(bool enabled = true) { _responses = enabled; return this; }

    /// <summary>Appends a fully custom module to the cycle.</summary>
    public MindBuilder AddModule(ICognitiveModule module) { _customModules.Add(module); return this; }

    /// <summary>Assembles the mind with modules sorted into cycle order.</summary>
    public Mind Build()
    {
        var modules = new List<ICognitiveModule>();

        modules.Add(new PersonalityModule(_personality));
        if (_memory) modules.Add(new MemoryModule());
        if (_model is not null) modules.Add(new NaturalNetworkModule(_model));
        if (_emotions) modules.Add(new EmotionModule());
        if (_facts.Count > 0 || _rules.Count > 0) modules.Add(new ReasoningModule(_facts, _rules));
        if (_goals.Count > 0) modules.Add(new GoalsModule(_goals));
        if (_thinking) modules.Add(new ThinkingModule());
        if (_model is not null && _learning) modules.Add(new LearningModule(_model));
        if (_responses) modules.Add(new ResponseModule(_model));
        modules.AddRange(_customModules);

        var ordered = modules.OrderBy(m => m.Order).ThenBy(m => m.Name).ToList();
        return new Mind(_name, ordered, _model);
    }
}
