using NaturalNet.Mind;

namespace NaturalNet.Modules;

/// <summary>
/// Symbolic reasoning over a knowledge base of <see cref="Fact"/>s and
/// <see cref="LogicRule"/>s: answers "what is X" / "who is X" questions by
/// lookup, then forward-chains rules with $variable binding until closure.
/// </summary>
public sealed class ReasoningModule(IEnumerable<Fact>? facts = null, IEnumerable<LogicRule>? rules = null) : ICognitiveModule
{
    private readonly List<Fact> _kb = facts?.ToList() ?? [];
    private readonly List<LogicRule> _rules = rules?.ToList() ?? [];

    /// <inheritdoc />
    public string Name => "reasoning";

    /// <inheritdoc />
    public int Order => 50;

    /// <summary>Read-only view of the knowledge base.</summary>
    public IReadOnlyList<Fact> KnowledgeBase => _kb;

    /// <inheritdoc />
    public void Process(CognitiveContext ctx)
    {
        AnswerQuestion(ctx);
        ForwardChain(ctx);
    }

    private void AnswerQuestion(CognitiveContext ctx)
    {
        var text = ctx.Input.Text.Trim();
        if (!text.EndsWith('?')) return;

        var question = text.TrimEnd('?').Trim().ToLowerInvariant();
        var subject = question.StartsWith("what is ") ? question["what is ".Length..]
                    : question.StartsWith("who is ") ? question["who is ".Length..]
                    : question.StartsWith("whats ") ? question["whats ".Length..]
                    : null;
        if (subject is null || subject.Length == 0) return;

        var hit = _kb.FirstOrDefault(f => f.Predicate == "is" &&
            string.Equals(f.Subject, subject, StringComparison.OrdinalIgnoreCase));
        if (hit is null) return;

        var answer = new Fact(hit.Subject, "answer", hit.Value);
        ctx.DerivedFacts.Add(answer);
        ctx.Note(Name, $"answered '{hit.Subject}' → {hit.Value}", asThought: true);
    }

    private void ForwardChain(CognitiveContext ctx)
    {
        var derived = 0;
        for (var pass = 0; pass < 10; pass++)
        {
            var addedThisPass = 0;
            foreach (var rule in _rules)
            {
                var bindings = new Dictionary<string, string>(StringComparer.Ordinal);
                var allMatched = true;
                foreach (var pattern in rule.When)
                {
                    var target = MatchPattern(pattern, bindings);
                    if (target is null) { allMatched = false; break; }
                }
                if (!allMatched) continue;

                var conclusion = Instantiate(rule.Then, bindings);
                if (_kb.Any(f => SameFact(f, conclusion))) continue;
                _kb.Add(conclusion);
                ctx.DerivedFacts.Add(conclusion);
                derived++;
                addedThisPass++;
            }
            if (addedThisPass == 0) break;
        }
        if (derived > 0)
            ctx.Note(Name, $"forward-chained {derived} new fact(s); KB now holds {_kb.Count}", asThought: true);
    }

    private Fact? MatchPattern(Fact pattern, Dictionary<string, string> bindings)
    {
        foreach (var f in _kb)
        {
            var trial = new Dictionary<string, string>(bindings);
            if (FieldMatches(pattern.Subject, f.Subject, trial) &&
                FieldMatches(pattern.Predicate, f.Predicate, trial) &&
                FieldMatches(pattern.Value, f.Value, trial))
            {
                foreach (var kv in trial) bindings[kv.Key] = kv.Value;
                return f;
            }
        }
        return null;
    }

    private static bool FieldMatches(string patternTerm, string factTerm, Dictionary<string, string> trial)
    {
        if (patternTerm == "*") return true;
        if (patternTerm.StartsWith('$'))
        {
            if (trial.TryGetValue(patternTerm, out var bound))
                return string.Equals(bound, factTerm, StringComparison.OrdinalIgnoreCase);
            trial[patternTerm] = factTerm;
            return true;
        }
        return string.Equals(patternTerm, factTerm, StringComparison.OrdinalIgnoreCase);
    }

    private static Fact Instantiate(Fact template, Dictionary<string, string> bindings) =>
        new(Resolve(template.Subject, bindings), Resolve(template.Predicate, bindings), Resolve(template.Value, bindings));

    private static string Resolve(string term, Dictionary<string, string> bindings) =>
        bindings.TryGetValue(term, out var v) ? v : term;

    private static bool SameFact(Fact a, Fact b) =>
        string.Equals(a.Subject, b.Subject, StringComparison.OrdinalIgnoreCase) &&
        string.Equals(a.Predicate, b.Predicate, StringComparison.OrdinalIgnoreCase) &&
        string.Equals(a.Value, b.Value, StringComparison.OrdinalIgnoreCase);
}
