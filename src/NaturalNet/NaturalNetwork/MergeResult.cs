namespace NaturalNet.NaturalNetwork;

/// <summary>One recorded merge decision inside a <see cref="MergeResult"/>.</summary>
/// <param name="StepIndex">Zero-based order of this merge in the run.</param>
/// <param name="LeftIndex">Index (in <see cref="SequenceBefore"/>) of the left token of the merged pair.</param>
/// <param name="Left">Left token text.</param>
/// <param name="Right">Right token text.</param>
/// <param name="Probability">Predicted merge probability for the pair.</param>
/// <param name="SequenceBefore">Token sequence before this merge.</param>
/// <param name="SequenceAfter">Token sequence after this merge.</param>
public sealed record MergeStep(
    int StepIndex,
    int LeftIndex,
    string Left,
    string Right,
    double Probability,
    IReadOnlyList<string> SequenceBefore,
    IReadOnlyList<string> SequenceAfter);

/// <summary>Outcome of running the Natural Network merger over a token sequence.</summary>
/// <param name="FinalTokens">Tokens after all merges above threshold were applied.</param>
/// <param name="Steps">The trace of every merge performed, in order.</param>
public sealed record MergeResult(IReadOnlyList<string> FinalTokens, IReadOnlyList<MergeStep> Steps)
{
    /// <summary>Final tokens joined with single spaces.</summary>
    public string Text => string.Join(" ", FinalTokens);

    /// <summary>The token sequence rendered in the library's pipe notation, e.g. <c>| im | just | walking |</c>.</summary>
    public string PipeView => ToPipeView(FinalTokens);

    /// <summary>Renders any token sequence in pipe notation: <c>| a | b |</c>.</summary>
    public static string ToPipeView(IReadOnlyList<string> tokens) =>
        tokens.Count == 0 ? "|" : "|" + string.Join("", tokens.Select(t => $" {t} |"));
}
