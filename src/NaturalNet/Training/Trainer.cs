using NaturalNet.NaturalNetwork;

namespace NaturalNet.Training;

/// <summary>Trainer options (all defaults chosen for the tiny demo models).</summary>
/// <param name="Epochs">SGD epochs over the pair dataset.</param>
/// <param name="LearningRate">Learning rate.</param>
/// <param name="MergeOrdersPerSentence">Trajectory variants per sentence (first leftmost, the rest randomly ordered).</param>
/// <param name="CrossNegativeSamples">Cross-sentence negative pairs sampled per sentence.</param>
/// <param name="Seed">Master seed for all sampling.</param>
/// <param name="Log">Optional progress sink, called once per epoch when non-null.</param>
public sealed record TrainerOptions(
    int Epochs = 300,
    double LearningRate = 0.3,
    int MergeOrdersPerSentence = 2,
    int CrossNegativeSamples = 2,
    int Seed = 42,
    Action<string>? Log = null);

/// <summary>Summary of a training run.</summary>
/// <param name="UniquePairs">Unique (left, right) pairs in the training set.</param>
/// <param name="Positives">Pairs labeled merge.</param>
/// <param name="Negatives">Pairs labeled keep-apart.</param>
/// <param name="ConflictsResolved">Pairs seen with both labels (resolved to merge).</param>
/// <param name="Epochs">Epochs actually run.</param>
/// <param name="FinalLoss">Binary cross-entropy after the last epoch.</param>
/// <param name="Accuracy">Fraction of correctly classified pairs after training.</param>
public sealed record TrainingReport(
    int UniquePairs, int Positives, int Negatives, int ConflictsResolved,
    int Epochs, double FinalLoss, double Accuracy)
{
    /// <inheritdoc />
    public override string ToString() =>
        $"pairs={UniquePairs} (+{Positives}/-{Negatives}, conflicts {ConflictsResolved}) epochs={Epochs} loss={FinalLoss:0.0000} acc={Accuracy:P2}";
}

/// <summary>
/// Trains a <see cref="NaturalNetworkModel"/>'s merge network from a labeled
/// <see cref="Corpus"/>. Ingestion first fills the vocabulary / subphrase index
/// / response memory from the labeled spans, then teacher-forced merge
/// trajectories generate supervised pair examples (same-span pairs are
/// positives; cross-phrase and cross-sentence pairs are negatives), and the
/// <see cref="MergeNet"/> is trained with SGD on binary cross-entropy.
/// </summary>
public sealed class Trainer
{
    /// <summary>Trains (and ingests) a model against a corpus.</summary>
    public TrainingReport Train(NaturalNetworkModel model, Corpus corpus, TrainerOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(corpus);
        var opts = options ?? new TrainerOptions();

        Ingest(model, corpus);

        // 1. Collect unique labeled pairs (feature vectors built once per pair).
        var positives = new HashSet<(string L, string R)>();
        var negatives = new HashSet<(string L, string R)>();

        var tokenized = corpus.Sentences
            .Select(s => (Text: s.Text, Tokens: model.Tokenize(s.Text).ToArray(), Sentence: s))
            .ToList();

        foreach (var (text, tokens, sentence) in tokenized)
        {
            var spans = sentence.EffectiveSpans(tokens.Length);
            ValidateSpans(spans, tokens.Length, text);
            var spanOf = SpanMap(tokens.Length, spans);

            for (var order = 0; order < Math.Max(1, opts.MergeOrdersPerSentence); order++)
                CollectTrajectory(tokens, spanOf, order == 0, opts, positives, negatives, order);
        }

        // 2. Cross-sentence negatives: boundary pairs must never merge.
        var rng = new Random(opts.Seed);
        for (var i = 0; i < tokenized.Count; i++)
        {
            for (var n = 0; n < opts.CrossNegativeSamples; n++)
            {
                var j = rng.Next(tokenized.Count);
                if (j == i) continue;
                var a = tokenized[i].Tokens;
                var b = tokenized[j].Tokens;
                if (a.Length == 0 || b.Length == 0) continue;
                negatives.Add((a[^1], b[0]));
                negatives.Add((string.Join(' ', a), b[0])); // fully-merged left side
            }
        }

        var conflicts = positives.Count(negatives.Contains);
        negatives.ExceptWith(positives); // a pair seen inside a phrase always merges

        // 3. Build feature vectors once per unique pair.
        var features = model.FeatureBuilder;
        var dataset = new List<TrainingExample>(positives.Count + negatives.Count);
        foreach (var (l, r) in positives) dataset.Add(new TrainingExample(features.Build(l, r), 1.0));
        foreach (var (l, r) in negatives) dataset.Add(new TrainingExample(features.Build(l, r), 0.0));

        // 4. SGD epochs.
        double loss = 0;
        for (var epoch = 0; epoch < opts.Epochs; epoch++)
        {
            loss = model.Net.TrainEpoch(dataset, opts.LearningRate, opts.Seed + epoch);
            if (opts.Log is not null && (epoch % 50 == 0 || epoch == opts.Epochs - 1))
                opts.Log($"epoch {epoch + 1}/{opts.Epochs} loss={loss:0.0000}");
        }

        var correct = dataset.Count(ex => (model.Net.Predict(ex.X) >= 0.5 ? 1.0 : 0.0) == ex.Label);
        var accuracy = dataset.Count == 0 ? 1.0 : (double)correct / dataset.Count;
        return new TrainingReport(dataset.Count, positives.Count, negatives.Count, conflicts,
            opts.Epochs, loss, accuracy);
    }

    /// <summary>
    /// Fills the model's vocabulary (one phrase token per labeled span), the
    /// subphrase index and the response memory from a corpus. Safe to call
    /// multiple times; duplicates are ignored by the model.
    /// </summary>
    public void Ingest(NaturalNetworkModel model, Corpus corpus)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(corpus);
        foreach (var sentence in corpus.Sentences)
        {
            var tokens = model.Tokenize(sentence.Text).ToArray();
            foreach (var (start, end) in sentence.EffectiveSpans(tokens.Length))
                model.AddPhraseTokens(tokens, start, end);
            if (sentence.Replies is null) continue;
            foreach (var reply in sentence.Replies)
                foreach (var (start, end) in sentence.EffectiveSpans(tokens.Length))
                    model.Responses.Add(Tokenizer.Join(tokens[start..(end + 1)]), reply);
        }
    }

    private static void CollectTrajectory(
        string[] tokens, int[] spanOf, bool leftmost,
        TrainerOptions opts, HashSet<(string, string)> positives, HashSet<(string, string)> negatives, int orderSeed)
    {
        // Working list of (text, spanId); spanIds merge when two tokens merge.
        var cur = tokens.Select((t, i) => (Text: t, Span: spanOf[i])).ToList();
        var rng = new Random(opts.Seed * 1000 + orderSeed);
        var guard = 0;

        while (guard++ < tokens.Length * 2)
        {
            // Label every adjacent pair at this trajectory state.
            for (var i = 0; i + 1 < cur.Count; i++)
            {
                var pair = (cur[i].Text, cur[i + 1].Text);
                if (cur[i].Span == cur[i + 1].Span) positives.Add(pair);
                else negatives.Add(pair);
            }

            // Pick one positive pair to merge: leftmost or seeded random.
            var candidates = new List<int>();
            for (var i = 0; i + 1 < cur.Count; i++)
                if (cur[i].Span == cur[i + 1].Span) candidates.Add(i);
            if (candidates.Count == 0) break;

            var pick = leftmost ? candidates[0] : candidates[rng.Next(candidates.Count)];
            var merged = cur[pick].Text + " " + cur[pick + 1].Text;
            cur[pick] = (merged, cur[pick].Span);
            cur.RemoveAt(pick + 1);
        }
    }

    private static int[] SpanMap(int tokenCount, (int Start, int End)[] spans)
    {
        var map = new int[tokenCount];
        Array.Fill(map, -1);
        for (var s = 0; s < spans.Length; s++)
            for (var i = spans[s].Start; i <= spans[s].End; i++)
                map[i] = s;
        return map;
    }

    private static void ValidateSpans((int Start, int End)[] spans, int tokenCount, string text)
    {
        foreach (var (start, end) in spans)
        {
            if (start < 0 || end >= tokenCount || start > end)
                throw new InvalidDataException($"Corpus sentence '{text}' has invalid span [{start},{end}] over {tokenCount} tokens.");
            for (var i = start; i <= end; i++)
                if (i > start && spans.Any(other => other.Start == i))
                    throw new InvalidDataException($"Corpus sentence '{text}' has overlapping spans.");
        }
    }
}
