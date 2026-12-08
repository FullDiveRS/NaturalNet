# Contributing to NaturalNet

Thanks for your interest in making NaturalNet better! It's an experimental
library, so bold ideas are welcome — but keep the core contract intact:
**deterministic behavior for a given seed** and **round-trip-stable exports**.

## Dev setup

1. Install the [.NET 8 SDK](https://dotnet.microsoft.com/download/dotnet/8.0).
2. Fork + clone, then:

   ```bash
   dotnet build
   dotnet test
   dotnet run --project samples/ChatDemo -- --corpus data/sample_corpus.json
   ```

## Before you open a PR

- [ ] `dotnet test` passes locally and your change has test coverage
      (new behavior without a test is a bug magnet).
- [ ] Public APIs have XML doc comments (`<summary>` etc.).
- [ ] `Nullable` stays enabled; no new compiler warnings.
- [ ] If you touched the export format (`src/NaturalNet/Export`), add/extend a
      round-trip test in `NnbFormatTests.cs` / `ExportRoundtripTests.cs`.
- [ ] If you changed the corpus schema, update the sample corpus and the README table.

## Code conventions

- One class per concern; modules live in `src/NaturalNet/Modules` and follow
  the `ICognitiveModule` contract (`Name`, `Order`, `Process`).
- No randomness outside seeded constructors (`MergeNet`, `HashEmbeddings` take
  explicit seeds) — tests rely on deterministic output.
- Lowercase "chat voice" for demo/reply strings; prose casing for docs.

## Reporting issues

Include the corpus/model snippet and the exact merge trace (`mind.Run(...).Trace`)
that reproduces the problem. Merge-behavior bugs are much easier to fix with
the trace attached.
