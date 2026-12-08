using NaturalNet.Export;

namespace NaturalNet.NaturalNetwork;

/// <summary>
/// The Natural Network model: a neural token-merger that learns to collapse
/// word sequences into single phrase tokens
/// (<c>| im | just | walking |</c> → <c>im just walking</c>), making downstream
/// chat matching a simple phrase lookup. It bundles the vocabulary, hashed
/// embeddings, the <see cref="MergeNet"/> predictor, the subphrase index and
/// a <see cref="ResponseMemory"/>, and exports/imports everything through the
/// GGUF-style <c>.nnb</c> container.
/// </summary>
public sealed class NaturalNetworkModel
{
    private readonly MergeFeatureBuilder _features;

    /// <summary>Model name stored in exported metadata.</summary>
    public string Name { get; set; } = "naturalnet";

    /// <summary>Phrase vocabulary (id ↔ phrase token).</summary>
    public PhraseVocabulary Vocab { get; }

    /// <summary>Hashed embedding table backing the merge features.</summary>
    public HashEmbeddings Embeddings { get; }

    /// <summary>Index of known contiguous subphrases (main "seen before" merge signal).</summary>
    public SubphraseIndex Subphrases { get; }

    /// <summary>The neural merger that predicts merge probabilities.</summary>
    public MergeNet Net { get; }

    /// <summary>Tokenizer used to split raw text (default: lowercasing word tokenizer).</summary>
    public Tokenizer Tokenizer { get; init; } = new();

    /// <summary>Pairs whose predicted merge probability exceeds this threshold get merged.</summary>
    public double MergeThreshold { get; set; } = 0.5;

    /// <summary>When true, the Mind kit's learning module may add new phrase tokens at runtime.</summary>
    public bool LearningEnabled { get; set; } = true;

    /// <summary>Upper bound on merge rounds per input (safety valve).</summary>
    public int MaxMergeRounds { get; set; } = 256;

    /// <summary>Learned phrase → reply memory used for chat answering.</summary>
    public ResponseMemory Responses { get; } = new();

    /// <summary>The feature builder used for pair scoring (exposed for the trainer).</summary>
    public MergeFeatureBuilder FeatureBuilder => _features;

    private NaturalNetworkModel(PhraseVocabulary vocab, HashEmbeddings embeddings, SubphraseIndex subphrases, MergeNet net)
    {
        Vocab = vocab;
        Embeddings = embeddings;
        Subphrases = subphrases;
        Net = net;
        _features = new MergeFeatureBuilder(embeddings, subphrases);
    }

    /// <summary>Creates a fresh, untrained model with deterministic seeded parameters.</summary>
    public static NaturalNetworkModel Create(
        int hashBuckets = 4096, int hashDim = 16, int hiddenUnits = 24,
        double mergeThreshold = 0.5, int seed = 42)
    {
        var embeddings = new HashEmbeddings(hashBuckets, hashDim, seed);
        var net = new MergeNet(embeddings.Dim * 3 + MergeFeatureBuilder.ScalarCount, hiddenUnits, seed + 1);
        return new NaturalNetworkModel(new PhraseVocabulary(), embeddings, new SubphraseIndex(), net)
        {
            MergeThreshold = mergeThreshold,
        };
    }

    /// <summary>Tokenizes raw text into word tokens.</summary>
    public IReadOnlyList<string> Tokenize(string text) => Tokenizer.Tokenize(text);

    /// <summary>Tokenizes then merges: the full Natural Network perception pass.</summary>
    public MergeResult Merge(string text, double? threshold = null) =>
        MergeTokens(Tokenize(text), threshold);

    /// <summary>
    /// Greedy merge loop: each round scores every adjacent pair with the neural
    /// merger and merges the single best pair above the threshold, then repeats.
    /// Every decision is recorded in the returned <see cref="MergeResult"/>.
    /// </summary>
    public MergeResult MergeTokens(IReadOnlyList<string> tokens, double? threshold = null)
    {
        ArgumentNullException.ThrowIfNull(tokens);
        var thr = threshold ?? MergeThreshold;
        var seq = tokens.ToList();
        var steps = new List<MergeStep>();
        if (seq.Count == 0) return new MergeResult(seq, steps);

        for (var round = 0; round < MaxMergeRounds && seq.Count > 1; round++)
        {
            var bestIdx = -1;
            var bestP = thr;
            for (var i = 0; i + 1 < seq.Count; i++)
            {
                var p = Net.Predict(_features.Build(seq[i], seq[i + 1]));
                if (p > bestP) { bestP = p; bestIdx = i; }
            }
            if (bestIdx < 0) break;

            var before = seq.ToList();
            seq[bestIdx] = before[bestIdx] + " " + before[bestIdx + 1];
            seq.RemoveAt(bestIdx + 1);
            steps.Add(new MergeStep(steps.Count, bestIdx, before[bestIdx], before[bestIdx + 1], bestP, before, seq.ToList()));
        }
        return new MergeResult(seq, steps);
    }

    /// <summary>Full pipeline: tokenize → merge → phrase ids (<c>-1</c> marks unknown tokens).</summary>
    public EncodedText Encode(string text)
    {
        var raw = Tokenize(text);
        var merged = MergeTokens(raw);
        var ids = merged.FinalTokens.Select(Vocab.IdOf).ToList();
        return new EncodedText(raw, merged.FinalTokens, ids);
    }

    /// <summary>Adds the token range <c>[start, endInclusive]</c> as one phrase token; returns its id.</summary>
    public int AddPhraseTokens(IReadOnlyList<string> tokens, int start, int endInclusive)
    {
        ArgumentNullException.ThrowIfNull(tokens);
        if (start < 0 || endInclusive >= tokens.Count || start > endInclusive)
            throw new ArgumentOutOfRangeException(nameof(start), $"Invalid span [{start}, {endInclusive}] over {tokens.Count} tokens.");
        var phrase = Tokenizer.Join(tokens.Skip(start).Take(endInclusive - start + 1));
        LearnPhrase(phrase);
        return Vocab.IdOf(phrase);
    }

    /// <summary>
    /// Adds an exact phrase token to the vocabulary and subphrase index.
    /// Returns <c>true</c> when the phrase is new.
    /// </summary>
    public bool LearnPhrase(string phrase)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(phrase);
        var normalized = string.Join(' ', Tokenize(phrase));
        var isNew = !Vocab.Contains(normalized);
        Vocab.Add(normalized);
        Subphrases.AddPhrase(normalized);
        return isNew;
    }

    /// <summary>
    /// Online learning from raw text: tokenizes, merges with the current model,
    /// and stores every resulting phrase token. Returns <c>true</c> when at
    /// least one new phrase entered the vocabulary.
    /// </summary>
    public bool Learn(string text)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        var merged = Merge(text).FinalTokens;
        var learnedAny = false;
        foreach (var t in merged) learnedAny |= LearnPhrase(t);
        return learnedAny;
    }

    /// <summary>Registers a reply for a text (merged with the current model before storing).</summary>
    public void LearnResponse(string text, string reply)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        var merged = Merge(text).FinalTokens;
        foreach (var t in merged) Responses.Add(t, reply);
    }

    /// <summary>Looks up the reply for an already-merged phrase token, or <c>null</c>.</summary>
    public string? Respond(string mergedPhrase) => Responses.ReplyFor(mergedPhrase);

    /// <summary>Serializes the full model (vocab, responses, config and all weights) to a <c>.nnb</c> file.</summary>
    public void Save(string path)
    {
        using var fs = File.Create(path);
        Save(fs);
    }
    /// <summary>Serializes the full model to a stream.</summary>
    public void Save(Stream stream)
    {
        var (w1, b1, w2, b2) = Net.ExportWeights();
        var emb = new float[Embeddings.Buckets * Embeddings.Dim];
        var table = Embeddings.Table;
        var k = 0;
        for (var b = 0; b < Embeddings.Buckets; b++)
            for (var d = 0; d < Embeddings.Dim; d++)
                emb[k++] = table[b, d];

        var responseKeys = Responses.Keys;
        var responseValues = responseKeys
            .Select(key => string.Join("\u001f", Responses.RepliesFor(key)!))
            .ToArray();

        new NnbWriter()
            .Add("general.architecture", NnbValue.FromString("naturalnet"))
            .Add("general.name", NnbValue.FromString(Name))
            .Add("general.file_type", NnbValue.FromUInt32(1))
            .Add("naturalnet.format_version", NnbValue.FromUInt32(1))
            .Add("naturalnet.merge_threshold", NnbValue.FromFloat32((float)MergeThreshold))
            .Add("naturalnet.learning_enabled", NnbValue.FromBool(LearningEnabled))
            .Add("naturalnet.hash_buckets", NnbValue.FromUInt32((uint)Embeddings.Buckets))
            .Add("naturalnet.hash_dim", NnbValue.FromUInt32((uint)Embeddings.Dim))
            .Add("naturalnet.vocab", NnbValue.FromStringArray(Vocab.Phrases))
            .Add("naturalnet.responses.keys", NnbValue.FromStringArray(responseKeys))
            .Add("naturalnet.responses.values", NnbValue.FromStringArray(responseValues))
            .AddTensor(new NnbTensor("merge.w1", new ulong[] { (ulong)Net.InputDim, (ulong)Net.Hidden }, w1))
            .AddTensor(new NnbTensor("merge.b1", new ulong[] { (ulong)Net.Hidden }, b1))
            .AddTensor(new NnbTensor("merge.w2", new ulong[] { (ulong)Net.Hidden, 1UL }, w2))
            .AddTensor(new NnbTensor("merge.b2", new ulong[] { 1UL }, new[] { b2 }))
            .AddTensor(new NnbTensor("hash.emb", new ulong[] { (ulong)Embeddings.Buckets, (ulong)Embeddings.Dim }, emb))
            .WriteTo(stream);
    }

    /// <summary>Loads a model saved with <see cref="Save(string)"/> from a <c>.nnb</c> file.</summary>
    public static NaturalNetworkModel Load(string path)
    {
        using var fs = File.OpenRead(path);
        return Load(fs);
    }

    /// <summary>Loads a model saved with <see cref="Save(Stream)"/> from a stream.</summary>
    public static NaturalNetworkModel Load(Stream stream)
    {
        var file = NnbReader.Read(stream);
        if (file.MetaString("general.architecture") != "naturalnet")
            throw new InvalidDataException("Not a NaturalNet model file.");

        var buckets = (int)file.MetaUInt32("naturalnet.hash_buckets");
        var dim = (int)file.MetaUInt32("naturalnet.hash_dim");
        var w1t = file.GetTensor("merge.w1") ?? throw new InvalidDataException("Missing tensor merge.w1.");
        var hidden = (int)w1t.Dims[1];

        var model = Create(buckets, dim, hidden);
        model.Name = file.MetaString("general.name");
        model.MergeThreshold = file.MetaFloat32("naturalnet.merge_threshold");
        model.LearningEnabled = file.GetMeta("naturalnet.learning_enabled")?.As<bool>() ?? true;

        // Neural weights (row-major: outer index = input, inner = hidden).
        var w1 = new float[model.Net.InputDim, hidden];
        var k = 0;
        for (var i = 0; i < model.Net.InputDim; i++)
            for (var j = 0; j < hidden; j++)
                w1[i, j] = w1t.Data[k++];
        var b1 = (file.GetTensor("merge.b1") ?? throw new InvalidDataException("Missing tensor merge.b1.")).Data;
        var w2t = file.GetTensor("merge.w2") ?? throw new InvalidDataException("Missing tensor merge.w2.");
        var w2 = w2t.Data;
        var b2 = (file.GetTensor("merge.b2") ?? throw new InvalidDataException("Missing tensor merge.b2.")).Data[0];
        model.Net.SetWeights(w1, b1, w2, b2);

        // Embedding table.
        var emb = file.GetTensor("hash.emb") ?? throw new InvalidDataException("Missing tensor hash.emb.");
        var table = model.Embeddings.Table;
        var idx = 0;
        for (var b = 0; b < buckets; b++)
            for (var d = 0; d < dim; d++)
                table[b, d] = emb.Data[idx++];

        // Vocabulary, subphrase index and responses.
        foreach (var phrase in file.MetaStringArray("naturalnet.vocab")) model.LearnPhrase(phrase);
        var keys = file.MetaStringArray("naturalnet.responses.keys");
        var values = file.MetaStringArray("naturalnet.responses.values");
        if (keys.Length != values.Length)
            throw new InvalidDataException("Response keys/values length mismatch.");
        for (var i = 0; i < keys.Length; i++)
            foreach (var reply in values[i].Split('\u001f'))
                model.Responses.Add(keys[i], reply);

        return model;
    }
}
