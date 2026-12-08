using NaturalNet.Mind;
using NaturalNet.Modules;
using NaturalNet.NaturalNetwork;
using Xunit;
// Disambiguate the Mind type from the NaturalNet.Mind namespace.
using MindType = NaturalNet.Mind.Mind;

namespace NaturalNet.Tests;

public class MindTests
{
    private static MindType BuildMind(NaturalNetworkModel? model = null)
    {
        var builder = MindType.CreateBuilder()
            .WithName("test-mind")
            .WithPersonality(PersonalityTraits.Curious)
            .Knows(new Fact("the capital of france", "is", "paris"))
            .Knows(new Fact("paris", "is", "a city"))
            .WithRule(LogicRule.Of(
                [new Fact("$x", "is", "paris"), new Fact("paris", "is", "a city")],
                new Fact("$x", "is", "in france")))
            .WithGoal(new Goal("make the user smile", priority: 2.0));
        if (model is not null) builder = builder.WithNaturalNetwork(model);
        return builder.Build();
    }

    [Fact]
    public void FullCycleProducesTracedResponse()
    {
        var (model, _) = MiniFactory.TrainTrusted();
        var mind = BuildMind(model);
        var response = mind.Run(MiniFactory.WalkingSentence);

        Assert.Equal("sounds like a nice walk! what do you see around?", response.Text);
        Assert.True(response.Confidence >= 0.9);
        Assert.Single(response.MergedTokens);
        Assert.Equal(9, response.RawTokens.Count);
        Assert.NotEmpty(response.Trace);
        Assert.Contains(response.Trace, e => e.Module == "natural-network");
        Assert.Contains(response.Thoughts, t => t.Contains("phrase token"));
    }

    [Fact]
    public void AnswersKnowledgeBaseQuestions()
    {
        var mind = BuildMind();
        var response = mind.Run("What is the capital of france?");
        Assert.Equal("paris", response.Text);
        Assert.True(response.Confidence >= 0.8);
    }

    [Fact]
    public void ForwardChainDerivesVariableFacts()
    {
        var mind = BuildMind();
        var response = mind.Run("random input text");

        // Rule: $x is paris && paris is a city ⇒ $x is in france.
        Assert.Contains(response.Thoughts, t => t.Contains("the capital of france is in france"));
    }

    [Fact]
    public void EmotionModuleAppraisesPositiveWords()
    {
        var (model, _) = MiniFactory.TrainTrusted();
        var mind = BuildMind(model);
        var response = mind.Run("i love rainy days in the city");
        Assert.Equal("joy", response.Emotion.Primary);
        Assert.True(response.Emotion.Valence > 0);
    }

    [Fact]
    public void EmotionModuleAppraisesNegativeWords()
    {
        var (model, _) = MiniFactory.TrainTrusted();
        var mind = BuildMind(model);
        var response = mind.Run("im feeling sad right now");
        Assert.Equal("sadness", response.Emotion.Primary);
        Assert.True(response.Emotion.Valence < 0);
    }

    [Fact]
    public void MemoryRecallsSimilarPastStimuli()
    {
        var (model, _) = MiniFactory.TrainTrusted();
        var mind = BuildMind(model);
        mind.Run("good morning");
        var response = mind.Run("good morning dear friend");
        Assert.Contains(response.Trace, e => e.Module == "memory" && e.Note.Contains("recalled 1"));
    }

    [Fact]
    public void LearningModuleAddsUnknownPhrases()
    {
        var (model, _) = MiniFactory.TrainTrusted();
        var mind = BuildMind(model);
        var vocabBefore = model.Vocab.Count;
        var response = mind.Run("we are watching the stars tonight");
        Assert.True(model.Vocab.Count > vocabBefore);
        Assert.Contains(response.Trace, e => e.Module == "learning" && e.Note.Contains("learned"));
    }

    [Fact]
    public void PersonalityShapesFallbackResponse()
    {
        var mind = MindType.CreateBuilder()
            .WithPersonality(PersonalityTraits.Curious.WithAgreeableness(0.4))
            .WithMemory(false)
            .WithEmotions(false)
            .WithThinking(false)
            .Build();
        var response = mind.Run("some brand new thing");
        Assert.Equal("that's new to me; i just learned it. what should i say back?", response.Text);
    }

    [Fact]
    public void GoalsModulePicksFocusGoal()
    {
        var (model, _) = MiniFactory.TrainTrusted();
        var mind = BuildMind(model);
        var response = mind.Run("good morning");
        Assert.Contains(response.Trace, e => e.Module == "goals" && e.Note.Contains("focus goal 'make the user smile'"));
    }

    [Fact]
    public void MindExposesModuleOrder()
    {
        var (model, _) = MiniFactory.TrainTrusted();
        var mind = BuildMind(model);
        var orders = mind.Modules.Select(m => m.Order).ToList();
        Assert.Equal(orders.OrderBy(o => o).ToList(), orders);
        Assert.Equal("personality", mind.Modules[0].Name);
        Assert.Equal("response", mind.Modules[^1].Name);
    }
}
