using NaturalNet.NaturalNetwork;
using NaturalNet.Training;
using Xunit;

namespace NaturalNet.Tests;

/// <summary>Shared factory: a small deterministic corpus + trained model used across test classes.</summary>
internal static class MiniFactory
{
    public const string WalkingSentence = "im just walking down the street in the city";
    public const string GreetingSentence = "hello there how are you";

    public static Corpus CreateCorpus() => Corpus.Parse("""
        {
          "name": "mini-corpus",
          "sentences": [
            { "text": "hello there how are you", "phrases": [[0, 1], [2, 4]], "replies": ["hey! i am doing great, how about you?"] },
            { "text": "good morning", "replies": ["good morning! ready for the day?"] },
            { "text": "im just walking down the street in the city", "replies": ["sounds like a nice walk! what do you see around?"] },
            { "text": "i love rainy days in the city", "replies": ["rainy city days are the best, cozy and calm."] },
            { "text": "see you later", "replies": ["see you! come back soon."] }
          ]
        }
        """);

    /// <summary>Creates a freshly trained model over the mini corpus (deterministic seed).</summary>
    public static (NaturalNetworkModel Model, TrainingReport Report) TrainTrusted(int epochs = 250)
    {
        var model = NaturalNetworkModel.Create(hashBuckets: 2048, hashDim: 16, hiddenUnits: 24);
        var trainer = new Trainer();
        var report = trainer.Train(model, CreateCorpus(), new TrainerOptions(Epochs: epochs, Seed: 42));
        return (model, report);
    }
}

public class TokenizerTests
{
    [Fact]
    public void SplitsWordsAndPunctuation()
    {
        var t = new Tokenizer();
        Assert.Equal(new[] { "hello", ",", "world", "!" }, t.Tokenize("Hello, World!"));
    }

    [Fact]
    public void KeepsApostrophesInsideWords()
    {
        var t = new Tokenizer();
        Assert.Equal(new[] { "it's", "fine" }, t.Tokenize("It's fine"));
    }

    [Fact]
    public void LowercasesByDefault()
    {
        var t = new Tokenizer();
        Assert.All(t.Tokenize("MiXeD CaSe"), tok => Assert.Equal(tok, tok.ToLowerInvariant()));
    }

    [Fact]
    public void EmptyInputYieldsNoTokens()
    {
        var t = new Tokenizer();
        Assert.Empty(t.Tokenize(""));
    }

    [Fact]
    public void JoinProducesCanonicalPhraseForm()
    {
        Assert.Equal("im just walking", Tokenizer.Join(new[] { "im", "just", "walking" }));
    }
}

public class VocabularyAndIndexTests
{
    [Fact]
    public void VocabularyIdsAreStable()
    {
        var v = new PhraseVocabulary();
        var a = v.Add("good morning");
        var b = v.Add("good night");
        Assert.Equal(a, v.Add("good morning"));
        Assert.Equal(0, Math.Min(a, b));
        Assert.Equal(2, v.Count);
        Assert.Equal("good morning", v.PhraseOf(a));
    }

    [Fact]
    public void UnknownPhrasesReturnMinusOne()
    {
        var v = new PhraseVocabulary();
        Assert.Equal(-1, v.IdOf("not here"));
    }

    [Fact]
    public void SubphraseIndexFindsContiguousRuns()
    {
        var idx = new SubphraseIndex();
        idx.AddPhrase("hello there how are you");
        Assert.True(idx.Contains("hello there"));
        Assert.True(idx.Contains("how are you"));
        Assert.True(idx.Contains("hello there how are you"));
        Assert.False(idx.Contains("hello how"));
        Assert.False(idx.Contains("are there"));
    }
}

public class MergeNetTests
{
    [Fact]
    public void LearnsXor()
    {
        var net = new MergeNet(inputDim: 2, hidden: 8, seed: 3);
        float[][] x = [[0, 0], [0, 1], [1, 0], [1, 1]];
        double[] y = [0, 1, 1, 0];
        var data = new List<TrainingExample>();
        for (var rep = 0; rep < 25; rep++)
            for (var i = 0; i < 4; i++)
                data.Add(new TrainingExample(x[i], y[i]));

        double loss = 1;
        for (var epoch = 0; epoch < 600; epoch++)
            loss = net.TrainEpoch(data, learningRate: 0.8, seed: epoch);

        Assert.True(loss < 0.05, $"XOR training did not converge, final loss {loss:0.0000}");
        Assert.True(net.Predict(x[0]) < 0.5);
        Assert.True(net.Predict(x[3]) < 0.5);
        Assert.True(net.Predict(x[1]) > 0.5);
        Assert.True(net.Predict(x[2]) > 0.5);
    }

    [Fact]
    public void RejectsWrongFeatureLength()
    {
        var net = new MergeNet(inputDim: 4, hidden: 2);
        Assert.Throws<ArgumentException>(() => net.Predict(new float[3]));
    }
}
