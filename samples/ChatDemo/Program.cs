using NaturalNet.Mind;
using NaturalNet.NaturalNetwork;
using NaturalNet.Training;
// Disambiguate the Mind type from the NaturalNet.Mind namespace.
using MindType = NaturalNet.Mind.Mind;

namespace ChatDemo;

internal static class Program
{
    private sealed class Options
    {
        public bool Repl;
        public string? Corpus, Out, Load;
    }

    public static int Main(string[] args)
    {
        var opts = new Options();
        for (var i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--repl": opts.Repl = true; break;
                case "--corpus": opts.Corpus = args[++i]; break;
                case "--out": opts.Out = args[++i]; break;
                case "--load": opts.Load = args[++i]; break;
                case "--help" or "-h":
                    PrintUsage();
                    return 0;
                default:
                    Console.Error.WriteLine($"Unknown argument '{args[i]}'.");
                    PrintUsage();
                    return 1;
            }
        }

        Banner();
        var model = LoadOrTrain(opts);
        if (model is null) return 1;

        ExportAndVerify(model, opts);

        var mind = BuildMind(model);

        if (opts.Repl)
        {
            RunRepl(mind, model);
        }
        else
        {
            RunScriptedDemo(mind, model);
            Console.WriteLine();
            Console.WriteLine("tip: run with --repl for an interactive chat session.");
        }
        return 0;
    }

    private static void PrintUsage()
    {
        Console.WriteLine("""
            ChatDemo — NaturalNet cognitive chat sample

            usage:
              dotnet run --project samples/ChatDemo -- [options]

            options:
              --repl             interactive chat session (default is a scripted demo)
              --corpus <path>    training corpus (default: data/sample_corpus.json)
              --out <path>       where to export the .nnb model (default: models/naturalnet.nnb)
              --load <path>      skip training and load an exported model instead
            """);
    }

    private static void Banner()
    {
        Console.WriteLine("=====================================================");
        Console.WriteLine(" NaturalNet chat demo — a mind with a Natural Network");
        Console.WriteLine("=====================================================");
    }

    private static NaturalNetworkModel? LoadOrTrain(Options opts)
    {
        if (opts.Load is not null)
        {
            Console.WriteLine($"[1] loading model from {opts.Load}");
            var loaded = NaturalNetworkModel.Load(opts.Load);
            Console.WriteLine($"    vocab={loaded.Vocab.Count} phrases, responses={loaded.Responses.Count}, threshold={loaded.MergeThreshold:0.00}");
            return loaded;
        }

        var corpusPath = opts.Corpus ?? FindCorpus();
        if (corpusPath is null)
        {
            Console.Error.WriteLine("No corpus found; pass --corpus <path>.");
            return null;
        }

        Console.WriteLine($"[1] training from {corpusPath}");
        var model = NaturalNetworkModel.Create();
        var trainer = new Trainer();
        var report = trainer.Train(model, Corpus.Load(corpusPath), new TrainerOptions(
            Epochs: 300,
            LearningRate: 0.3,
            Log: line => Console.WriteLine($"    {line}")));
        Console.WriteLine($"    done: {report}");
        return model;
    }

    private static string? FindCorpus()
    {
        foreach (var candidate in new[] { "data/sample_corpus.json", "../data/sample_corpus.json", "../../data/sample_corpus.json" })
            if (File.Exists(candidate)) return candidate;
        return null;
    }

    private static void ExportAndVerify(NaturalNetworkModel model, Options opts)
    {
        var outPath = opts.Out ?? "models/naturalnet.nnb";
        var dir = Path.GetDirectoryName(Path.GetFullPath(outPath));
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);

        model.Save(outPath);
        var sizeKb = new FileInfo(outPath).Length / 1024.0;
        Console.WriteLine($"[2] exported GGUF-style model to {outPath} ({sizeKb:0.0} KB)");

        var reloaded = NaturalNetworkModel.Load(outPath);
        const string probe = "im just walking down the street in the city";
        var same = model.Merge(probe).FinalTokens.SequenceEqual(reloaded.Merge(probe).FinalTokens);
        Console.WriteLine(same
            ? "[3] reload check: exported model merges identically — OK"
            : "[3] reload check: MISMATCH — exported model behaves differently!");
    }

    private static MindType BuildMind(NaturalNetworkModel model)
    {
        return MindType.CreateBuilder()
            .WithName("nova")
            .WithPersonality(PersonalityTraits.Curious)
            .WithNaturalNetwork(model)
            .Knows(new Fact("the capital of france", "is", "paris"))
            .Knows(new Fact("paris", "is", "a city"))
            .WithRule(LogicRule.Of(
                [new Fact("$x", "is", "paris"), new Fact("paris", "is", "a city")],
                new Fact("$x", "is", "in france")))
            .WithGoal(new Goal("make the user smile", priority: 2.0))
            .Build();
    }

    private static void RunScriptedDemo(MindType mind, NaturalNetworkModel model)
    {
        Console.WriteLine($"[4] chatting — mind '{mind.Name}', {mind.Modules.Count} modules, vocab={model.Vocab.Count} phrases");
        Console.WriteLine("-----------------------------------------------------");

        Talk(mind, model, "hello there how are you");
        Talk(mind, model, "im just walking down the street in the city");
        Talk(mind, model, "i love rainy days in the city");
        Talk(mind, model, "what is the capital of france?");
        var before = model.Vocab.Count;
        Talk(mind, model, "zebras dance wildly under neon lights tonight");
        Console.WriteLine($"      (vocab grew {before} → {model.Vocab.Count} phrase tokens this cycle)");
        Talk(mind, model, "good morning");
        Talk(mind, model, "im feeling sad right now");
        Talk(mind, model, "good night");
    }

    private static void Talk(MindType mind, NaturalNetworkModel model, string text)
    {
        Console.WriteLine();
        Console.WriteLine($"you > {MergeResult.ToPipeView(model.Tokenize(text))}");

        var response = mind.Run(text);
        Console.WriteLine($"      merged : {MergeResult.ToPipeView(response.MergedTokens)}");
        Console.WriteLine($"      feeling: {response.Emotion.Primary} (valence {response.Emotion.Valence:+0.00;-0.00}, arousal {response.Emotion.Arousal:0.00})");
        Console.WriteLine($"      nova > {response.Text}  [confidence {response.Confidence:0.00}]");
        foreach (var thought in response.Thoughts)
            Console.WriteLine($"      think: {thought}");
    }

    private static void RunRepl(MindType mind, NaturalNetworkModel model)
    {
        Console.WriteLine($"[4] interactive chat — mind '{mind.Name}', vocab={model.Vocab.Count} phrases");
        Console.WriteLine("    commands: /trace /stats /save <path> /quit");
        MindResponse? last = null;

        while (true)
        {
            Console.Write("you > ");
            var line = Console.ReadLine();
            if (line is null || line.Trim() is "/quit" or "/exit") break;

            var trimmed = line.Trim();
            if (trimmed.Length == 0) continue;
            if (trimmed == "/trace")
            {
                if (last is null) { Console.WriteLine("      (no cycle run yet)"); continue; }
                foreach (var entry in last.Trace) Console.WriteLine($"      {entry}");
                continue;
            }
            if (trimmed == "/stats")
            {
                Console.WriteLine($"      vocab: {model.Vocab.Count} phrase tokens");
                Console.WriteLine($"      learned replies: {model.Responses.Count}");
                Console.WriteLine($"      module order: {string.Join(" → ", mind.Modules.Select(m => m.Name))}");
                continue;
            }
            if (trimmed.StartsWith("/save", StringComparison.Ordinal))
            {
                var path = trimmed.Length > 6 ? trimmed[6..].Trim() : "models/naturalnet.nnb";
                if (path.Length == 0) path = "models/naturalnet.nnb";
                model.Save(path);
                Console.WriteLine($"      saved to {path}");
                continue;
            }

            last = mind.Run(trimmed);
            Console.WriteLine($"      merged : {MergeResult.ToPipeView(last.MergedTokens)}");
            Console.WriteLine($"      feeling: {last.Emotion.Primary} (valence {last.Emotion.Valence:+0.00;-0.00})");
            Console.WriteLine($"      nova > {last.Text}  [confidence {last.Confidence:0.00}]");
        }
    }
}
