using NaturalNet.Export;
using NaturalNet.NaturalNetwork;
using NaturalNet.Training;
using Xunit;

namespace NaturalNet.Tests;

public class NaturalNetworkTests
{
    [Fact]
    public void TrainedModelCollapsesSentenceIntoSingleToken()
    {
        // The library's headline behaviour: the tokenized sequence
        // | im | just | walking | down | the | street | in | the | city |
        // is predicted and merged into ONE phrase token.
        var (model, _) = MiniFactory.TrainTrusted();
        var result = model.Merge(MiniFactory.WalkingSentence);

        Assert.Single(result.FinalTokens);
        Assert.Equal(MiniFactory.WalkingSentence, result.FinalTokens[0]);
        Assert.True(result.Steps.Count >= 8, "expected a full cascade of merges");
        Assert.All(result.Steps, s => Assert.True(s.Probability > 0.5));
        Assert.Equal(MiniFactory.WalkingSentence, result.Text);
        Assert.Equal($"| {MiniFactory.WalkingSentence} |", result.PipeView);
    }

    [Fact]
    public void RespectsLabeledPhraseBoundaries()
    {
        var (model, _) = MiniFactory.TrainTrusted();
        var result = model.Merge(MiniFactory.GreetingSentence);
        Assert.Equal(new[] { "hello there", "how are you" }, result.FinalTokens);
    }

    [Fact]
    public void DoesNotMergeAcrossSentenceBoundary()
    {
        var (model, _) = MiniFactory.TrainTrusted();
        var result = model.Merge("good morning " + MiniFactory.WalkingSentence);
        Assert.Equal(new[] { "good morning", MiniFactory.WalkingSentence }, result.FinalTokens);
    }

    [Fact]
    public void EncodeMapsMergedTokensToVocabularyIds()
    {
        var (model, _) = MiniFactory.TrainTrusted();
        var encoded = model.Encode(MiniFactory.WalkingSentence);
        Assert.Single(encoded.MergedTokens);
        Assert.All(encoded.PhraseIds, id => Assert.True(id >= 0, "trained phrase must be in vocab"));
        Assert.Equal(9, encoded.RawTokens.Count);
    }

    [Fact]
    public void TrainedModelHitsLearnedReplies()
    {
        var (model, _) = MiniFactory.TrainTrusted();
        var reply = model.Respond(model.Merge(MiniFactory.WalkingSentence).Text);
        Assert.NotNull(reply);
        Assert.Contains("nice walk", reply);
    }

    [Fact]
    public void OnlineLearnAddsNewPhraseTokens()
    {
        var (model, _) = MiniFactory.TrainTrusted();
        var before = model.Vocab.Count;
        var novel = "zebras dance wildly under purple umbrellas tonight";
        Assert.True(model.Learn(novel));
        Assert.True(model.Vocab.Count > before);
        // Every phrase token the merger produced must now be in the vocabulary.
        Assert.All(model.Encode(novel).MergedTokens, t => Assert.True(model.Vocab.Contains(t)));
        Assert.False(model.Learn(novel), "learning the same phrase twice must not grow the vocab");
    }

    [Fact]
    public void UntrainedModelKnowsNothing()
    {
        var model = NaturalNetworkModel.Create();
        var encoded = model.Encode(MiniFactory.WalkingSentence);
        Assert.All(encoded.PhraseIds, id => Assert.Equal(-1, id));
    }

    [Fact]
    public void TrainerReachesHighAccuracy()
    {
        var (_, report) = MiniFactory.TrainTrusted();
        Assert.True(report.Accuracy >= 0.95, $"accuracy {report.Accuracy:P2} below 0.95; {report}");
        Assert.True(report.FinalLoss < 0.05, $"loss {report.FinalLoss} not converged; {report}");
        Assert.True(report.Positives > 0 && report.Negatives > 0);
    }

    [Fact]
    public void ThresholdCanBeRaisedToBlockMerging()
    {
        var (model, _) = MiniFactory.TrainTrusted();
        var result = model.MergeTokens(model.Tokenize(MiniFactory.WalkingSentence), threshold: 1.0);
        Assert.Equal(9, result.FinalTokens.Count);
    }
}

public class ExportRoundtripTests
{
    private static string TempPath() =>
        Path.Combine(Path.GetTempPath(), $"naturalnet-test-{Guid.NewGuid():N}.nnb");

    [Fact]
    public void SavedModelReloadsWithIdenticalBehavior()
    {
        var (model, _) = MiniFactory.TrainTrusted();
        var path = TempPath();
        try
        {
            model.Name = "roundtrip-model";
            model.Save(path);
            var loaded = NaturalNetworkModel.Load(path);

            Assert.Equal("roundtrip-model", loaded.Name);
            Assert.Equal(model.MergeThreshold, loaded.MergeThreshold, 6);
            Assert.Equal(model.Vocab.Count, loaded.Vocab.Count);
            Assert.Equal(model.Responses.Count, loaded.Responses.Count);
            Assert.Equal(model.Net.ExportWeights().Item1, loaded.Net.ExportWeights().Item1);
            Assert.Equal(model.Net.ExportWeights().Item2, loaded.Net.ExportWeights().Item2);

            foreach (var sentence in new[] { MiniFactory.WalkingSentence, MiniFactory.GreetingSentence, "good morning", "good night see you later" })
            {
                Assert.Equal(model.Merge(sentence).FinalTokens, loaded.Merge(sentence).FinalTokens);
            }
            Assert.Equal(model.Respond(MiniFactory.WalkingSentence), loaded.Respond(MiniFactory.WalkingSentence));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void SavedModelCarriesVocabAndResponses()
    {
        var (model, _) = MiniFactory.TrainTrusted();
        var path = TempPath();
        try
        {
            model.Save(path);
            var file = NnbReader.Read(path);
            Assert.Equal("naturalnet", file.MetaString("general.architecture"));
            Assert.Equal(model.Vocab.Count, file.MetaStringArray("naturalnet.vocab").Length);
            Assert.NotNull(file.GetTensor("merge.w1"));
            Assert.NotNull(file.GetTensor("merge.b1"));
            Assert.NotNull(file.GetTensor("merge.w2"));
            Assert.NotNull(file.GetTensor("merge.b2"));
            Assert.NotNull(file.GetTensor("hash.emb"));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void GarbageFileFailsCleanly()
    {
        var path = TempPath();
        try
        {
            File.WriteAllBytes(path, [1, 2, 3, 4, 5, 6, 7, 8]);
            Assert.Throws<InvalidDataException>(() => NaturalNetworkModel.Load(path));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void StreamSaveAndLoadRoundTrip()
    {
        var (model, _) = MiniFactory.TrainTrusted();
        using var ms = new MemoryStream();
        model.Save(ms);
        ms.Position = 0;
        var loaded = NaturalNetworkModel.Load(ms);
        Assert.Equal(model.Merge(MiniFactory.WalkingSentence).FinalTokens, loaded.Merge(MiniFactory.WalkingSentence).FinalTokens);
    }
}
