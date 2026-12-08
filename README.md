## This was made by GLM 5.4, you may study, fork or use it. must retain the MIT license. 

# NaturalNet

**An experimental human-like AI model library for .NET 8** — inspired by [Cognify](https://github.com/fulldivers/cognify), built around one idea of its own: the **Natural Network**, a neural token-merger that learns to collapse word sequences into single phrase tokens, making chatting a simple lookup.

[![CI](https://github.com/fulldivers/naturalnet/actions/workflows/ci.yml/badge.svg)](https://github.com/fulldivers/naturalnet/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![.NET](https://img.shields.io/badge/.NET-8.0-purple.svg)](https://dotnet.microsoft.com/)

---

## The Natural Network

Chat systems usually chew on words one by one. NaturalNet instead learns to **see where a message is really one thing** and folds it into a single phrase token:

```
| im | just | walking | down | the | street | in | the | city |
        │  the merge network predicts and collapses  │
                        ▼
| im just walking down the street in the city |
```

After training, an incoming message flows through a tiny neural network (an MLP trained with backpropagation) that scores every pair of adjacent tokens and greedily merges the best pair above threshold, round after round, until a whole trained sentence has collapsed into **one token**. Downstream, answering that message is a single dictionary lookup against the learned response memory — no embeddings search, no similarity ranking, just `phrase → reply`.

How the merger knows what to merge:

| Signal | Meaning |
| --- | --- |
| hashed embeddings | learned-vector identity of the left token, right token and the joined pair |
| subphrase index | is `left right` a contiguous chunk of some known phrase? (the strongest "seen it before" signal) |
| shape features | word lengths, capitalization, trailing punctuation |

Training data is a plain JSON corpus where each sentence is labeled with its ground-truth phrase spans. The trainer replays *merge trajectories* through each labeled sentence (same-span pairs become positives, cross-phrase and cross-sentence pairs become negatives) and trains the merge network with SGD on binary cross-entropy. On the bundled sample corpus it reaches **100% pair-classification accuracy** (221 unique pairs, 300 epochs, loss → 0.0000), and every trained sentence — including `im just walking down the street in the city` — collapses to exactly one token while boundaries like `hello there | how are you` stay apart.

Honest limitations (it's experimental): hashed embeddings carry no semantic similarity, so *unseen* sentences merge only when their pairs look like trained ones; new sentences are handled by online learning (`mind` learns them as new phrase tokens on the fly) rather than generalization.

## Mind kit

Around the Natural Network sits a Cognify-style cognitive kernel. A **Mind** runs a fixed cycle of pluggable modules over a shared `CognitiveContext`, and every cycle ends in a fully traced `MindResponse`:

```
stimulus → personality → memory → natural-network → emotion
        → reasoning → goals → thinking → learning → response
```

- **Personality** — Big Five traits that color deliberation and fallbacks
- **Memory** — episodic store with word-overlap recall
- **NaturalNetwork** — perception: tokenize → neural merge → phrase ids
- **Emotion** — OCC-style keyword appraisal (valence/arousal; neuroticism amplifies negativity)
- **Reasoning** — symbolic facts + forward-chained rules with `$variable` binding, plus `what is X` lookup
- **Goals** — picks a focus goal, nudges progress when it's mentioned
- **Thinking** — builds a readable chain of thought
- **Learning** — self-supervised: unknown phrase tokens join the vocabulary at runtime
- **Response** — learned reply → symbolic answer → personality-flavored fallback

## Quickstart

```bash
git clone https://github.com/fulldivers/naturalnet
cd naturalnet
dotnet run --project samples/ChatDemo -- --corpus data/sample_corpus.json
```

The demo trains on the sample corpus, exports `models/naturalnet.nnb` (a ~264 KB GGUF-style binary), reloads it to verify identical behavior, and chats:

```
you > | im | just | walking | down | the | street | in | the | city |
      merged : | im just walking down the street in the city |
      feeling: neutral (valence +0.00, arousal 0.10)
      nova > sounds like a nice walk! what do you see around?  [confidence 0.95]
```

Run `--repl` for an interactive session (commands: `/trace`, `/stats`, `/save <path>`, `/quit`).

### Train + export + reload in code

```csharp
using NaturalNet.NaturalNetwork;
using NaturalNet.Training;

var model = NaturalNetworkModel.Create(hashBuckets: 4096, hashDim: 16, hiddenUnits: 24);
var report = new Trainer().Train(model, Corpus.Load("data/sample_corpus.json"));
Console.WriteLine(report);   // pairs=221 (+139/-82, conflicts 0) epochs=300 loss=0.0000 acc=100.00 %

model.Merge("im just walking down the street in the city").FinalTokens
// → [ "im just walking down the street in the city" ]

model.Save("nova.nnb");                       // GGUF-style export
var reloaded = NaturalNetworkModel.Load("nova.nnb");
```

### Build a mind

```csharp
using NaturalNet.Mind;
using Mind = NaturalNet.Mind.Mind;

var mind = Mind.CreateBuilder()
    .WithName("nova")
    .WithPersonality(PersonalityTraits.Curious)
    .WithNaturalNetwork(model)
    .Knows(new Fact("the capital of france", "is", "paris"))
    .WithGoal(new Goal("make the user smile", priority: 2.0))
    .Build();

var r = mind.Run("what is the capital of france?");
Console.WriteLine(r.Text);        // paris
Console.WriteLine(r.Thoughts[2]); // answered 'the capital of france' → paris
```

## Corpus format

`data/sample_corpus.json` — spans are inclusive token indexes; omit `phrases` to treat the whole sentence as one phrase:

```json
{
  "name": "sample-corpus",
  "sentences": [
    { "text": "hello there how are you", "phrases": [[0, 1], [2, 4]],
      "replies": ["hey! i am doing great, how about you?"] },
    { "text": "im just walking down the street in the city",
      "replies": ["sounds like a nice walk! what do you see around?"] }
  ]
}
```

## The `.nnb` export format

`NaturalNet.Export` implements a GGUF-style container: ASCII magic, a typed key-value metadata section, a tensor info table and a 32-byte-aligned tensor data section — all little-endian.

| Offset | Field |
| --- | --- |
| 0 | magic `NNB1` (4 bytes) |
| 4 | version: `uint32` (1) |
| 8 | tensor count: `uint64` |
| 16 | metadata count: `uint64` |
| … | metadata: key (`uint64` length + UTF-8), type (`uint32`), typed payload |
| … | tensor infos: name, `uint32` dim count, `uint64` dims, `uint32` type, `uint64` data offset (relative to data section, 32-byte aligned) |
| … | tensor data (Float32, row-major) |

Value types: `u8, i8, u16, i16, u32, i32, f32, bool, string, array, u64, i64, f64`. A saved model carries `general.name`, the phrase vocabulary and response memory as string arrays, the merge threshold, and five tensors: `merge.w1`, `merge.b1`, `merge.w2`, `merge.b2`, `hash.emb`. You can also use `NnbWriter`/`NnbReader` directly for your own GGUF-flavored files.

## Project layout

```
src/NaturalNet/
  NaturalNetwork/   tokenizer, vocabulary, hashed embeddings, MergeNet, model
  Mind/             Mind kernel, MindBuilder, CognitiveContext, MindResponse
  Modules/          personality, memory, perception, emotion, reasoning,
                    goals, thinking, learning, response
  Training/         corpus loader, trajectory trainer
  Export/           GGUF-style .nnb writer/reader
tests/NaturalNet.Tests/   41 xUnit tests (merger, format, roundtrip, mind cycle)
samples/ChatDemo/         train → export → reload → chat demo
data/sample_corpus.json   20-sentence labeled chat corpus
```

## Build, test, pack

```bash
dotnet build -c Release
dotnet test  -c Release
dotnet pack src/NaturalNet -c Release -o ./artifacts   # NaturalNet.0.1.0.nupkg
```

Requires the .NET 8 SDK. Zero NuGet dependencies in the library itself.

## Roadmap

- [ ] character n-gram embeddings for real generalization to unseen sentences
- [ ] merge-tree (rather than greedy) decoding
- [ ] image / audio stimulus modules
- [ ] ONNX bridging for GPU inference

## License

MIT — see [LICENSE](LICENSE). Contributions welcome, see [CONTRIBUTING.md](CONTRIBUTING.md).
