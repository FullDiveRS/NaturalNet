using System.Text.RegularExpressions;

namespace NaturalNet.NaturalNetwork;

/// <summary>
/// Simple regex word tokenizer. Letters/digits runs (with internal apostrophes)
/// become tokens and standalone punctuation becomes its own token.
/// By default everything is lowercased so phrase matching is case-insensitive.
/// </summary>
public sealed partial class Tokenizer
{
    private static readonly Regex WordRegex = WordPattern();

    /// <summary>When true (default) tokens are lowercased before matching/export.</summary>
    public bool Lowercase { get; init; } = true;

    /// <summary>Splits <paramref name="text"/> into word and punctuation tokens.</summary>
    public IReadOnlyList<string> Tokenize(string text)
    {
        System.ArgumentNullException.ThrowIfNull(text);
        if (text.Length == 0) return Array.Empty<string>();

        var tokens = new List<string>();
        foreach (Match m in WordRegex.Matches(text))
        {
            var t = m.Value;
            tokens.Add(Lowercase ? t.ToLowerInvariant() : t);
        }
        return tokens;
    }

    /// <summary>Joins tokens with single spaces (canonical phrase form).</summary>
    public static string Join(IEnumerable<string> tokens) => string.Join(" ", tokens);

    [GeneratedRegex(@"[\p{L}\p{N}]+(?:['\u2019][\p{L}\p{N}]+)*|[.,!?;:]")]
    private static partial Regex WordPattern();
}
