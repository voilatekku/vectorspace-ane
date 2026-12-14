# Changes relative to the original runtime sources

The Swift package in this directory was prepared for publication from a private repository
(package `VectorSpace`, last private revision `129f7ba`). This file lists every difference.
"Original" line numbers refer to that revision; paths without a prefix are relative to
`runtime/Sources/VectorSpace/`.

Sections:

- A. Behaviour changes (what a caller can observe)
- B. Public API removals
- C. Removed files and dead code
- D. Behaviour-preserving restructuring
- E. Tests
- F. Deliberately **not** changed

---

## A. Behaviour changes

### 1. Top-p and min-p sampling now draw in proportion to probability (bug fix)

*Before.* After filtering the vocabulary, three samplers picked the result **uniformly** among
the surviving tokens, ignoring their probabilities:

| Original location | Function | Original statement |
|---|---|---|
| `SamplingHelper.swift:187` | `sampleTopP(from:p:)` | `Int.random(in: 0..<validIndices.count)` |
| `SamplingHelper.swift:235` | `sampleTemperatureTopKTopP(from:temperature:k:p:)` | same |
| `SamplingHelper.swift:257` | `sampleMinP(from:minP:)` | same |

With survivors of probability 0.6, 0.3 and 0.1, each was returned one time in three.

*After.* The survivors' probabilities are collected next to their indices and the result is
drawn by the new `SamplingHelper.sampleWeighted(weights:)`, which returns index `i` with
probability `weights[i] / sum(weights)`, i.e. from the renormalised truncated distribution
(0.6 / 0.3 / 0.1 in the example).

*Reach.* Of the three functions only `sampleMinP` is called by the dispatcher
`sample(from:strategy:generatedTokens:)`, namely for every strategy that sets `minP`
(including the experimental OuteTTS configuration: temperature 0.4, top-k 40, top-p 0.9,
min-p 0.05). Top-p *without* min-p went, and still goes, through `applyTopPFiltering` followed
by a categorical draw, which was already proportional. `sampleTopP` and
`sampleTemperatureTopKTopP` have no caller inside the package; they were corrected as well.

*Not affected.* Greedy decoding, the default and the setting of every recorded benchmark,
does not pass through any of these functions and is unchanged.

*Reason.* The original contradicts the definition of nucleus and min-p sampling; the fix was
requested for the release.

*Tests.* `Tests/VectorSpaceTests/SamplingTests.swift`, suites "Top-p and min-p sample in
proportion to probability (corrected)" (deterministic tests with a scripted uniform source,
and seeded statistical tests that accept the renormalised distribution and reject the uniform
one by chi-square) and "Greedy decoding is unchanged".

### 2. The random source of `SamplingHelper` is injectable

*Before.* `Float.random(in: 0...1)` and `Int.random(in:)` were called directly.
*After.* All draws go through `SamplingHelper.uniform: () -> Float`, which defaults to
`{ Float.random(in: 0...1) }`. Internal initialiser `init(uniform:)`.
*Effect.* None by default. The corrected samplers consume one `Float` variate where the
original consumed one `Int` draw.
*Reason.* Deterministic and seeded tests.

### 3. No more writes to standard output

*Before.* `VectorSpace.swift:335` printed `currentIndex <n>` for every prefill;
`VectorSpace.swift:649` printed the final buffered text piece at the end of a stream.
*After.* The first is a `logger.debug` message; the second is removed (the piece is still
returned to the consumer).
*Reason.* A library should not write to the host application's stdout.

### 4. `extCache{i}` loads are logged like the other sub-models

*Before.* `loadExtCache` had its own copy of the loading code without the two debug log lines.
*After.* All loaders share `ModelLoaderDefault.loadSubModel(_:computeUnits:compilationError:)`,
so the same debug messages are emitted. Compute units and error mapping are unchanged.

### 5. Package platforms

*Before.* `platforms: [.macOS(.v15), .iOS(.v18), .watchOS(.v9), .tvOS(.v16)]`.
*After.* `platforms: [.macOS(.v15), .iOS(.v18)]`.
*Reason.* The watchOS and tvOS entries were SwiftPM template defaults; every type is
annotated `@available(macOS 15.0, iOS 18.0, *)` and nothing was ever built for those
platforms. (SwiftPM still lets other platforms resolve the package at their default minimum
versions.)

### 6. Bundled data removed

`OuteTts/speakerDict.json` (a voice profile) is no longer a package file; see section C.
The package never loaded it itself (the path is an argument of `OuteTts.init`).

---

## B. Public API removals

Two public declarations were removed; both were unused by the runtime. Nothing public was
renamed. (Everything else removed in section C was module-internal.)

| Removed | Was in | Why |
|---|---|---|
| `public protocol VSDecoder` (and its one conformer `ByteLevelDecoder`) | `Tokenizer.swift` | part of the abandoned hand-written BPE tokenizer; no code path reached it |
| `public extension String` with `ranges(of:)` and `split(by:includeSeparators:)` | `StringAddon.swift` | helper of the same abandoned tokenizer; copied from swift-transformers, which provides it |

Kept public: `VSModel`, `VSLanguageModel`, `TokenStream`, `TokenStreamForChat`,
`TokenStreamForTokenIds`, `VSModelMeta`, `VSResponseConfig`, `VSChatTemplateConfig`,
`VSSamplingStrategy`, `VSSamplingType`, `VSRepetitionPenaltyType`, `SamplingHelper`,
`VSTimer`, `VSMessage`, `VSMessageRole`, `VSSupportedModel`, `VSTokenMeta`, `Tokenizer`,
`VSError`, `VSCompilationError`, `speculativeSampling`. `VSHelperLM` was, and remains,
module-internal.

---

## C. Removed files and dead code

| Removed | Reason |
|---|---|
| `Sources/.swift`, `Sources/VectorSpace/.swift` | stub files (a header only; an abandoned, non-compiling generator class) |
| `ByteEncoder.swift`, `HFConfigStructs.swift`, `StringAddon.swift` | unused copies of swift-transformers code (the package depends on swift-transformers itself) |
| In `Tokenizer.swift`: `TokenizerConfigs`, `Vocab`, `TokenSections`, the byte-level pre-tokeniser, `getPairs`, `BytePair`, `Model`, `ByteLevelDecoder`, `Utils`, `byteDecoder` | the author's own BPE tokenizer path, superseded by swift-transformers' `AutoTokenizer`; unreachable |
| `VSModel.generatePositionId` | no caller |
| `TokenStream.printFirst5OfState`, `printTensorDebugInfo`, `printMaxMin` | debug printers with no caller |
| Empty `compileDecoderSync` extension on `ModelLoader`; commented-out `ModelLoaderSeparateExt`; commented-out initialiser lines | dead |
| Statements after the unconditional `return` in `ModelLoaderDefault.checkRequiredFilesExist()` | unreachable; the function is now an explicit, documented no-op |
| `import CoreData` in the main source file | unused |
| `OuteTts/speakerDict.json`, `Tests/.../python/speakerDict.json` | voice-profile data is not published with the code |
| Original Swift test files, `Tests/.../Article.md`, `MLTensorDoc.md`, `python/exp.ipynb`, `python/processor_data.json`, `python/codes_output.json`, `python/swiftTest.py` | relied on machine-specific absolute paths and private model files, or were notes and intermediate data; replaced by the tests in section E |
| "Created by" file headers | personal identifiers |
| Xcode user data, `.DS_Store` | not source |

---

## D. Behaviour-preserving restructuring

1. **File split.** `VectorSpace.swift` (817 lines) became `VSModel.swift` (model classes),
   `TokenStream.swift` (request streams) and `PipelineHelpers.swift`. `VSError` and
   `VSCompilationError` moved from `Tokenizer.swift` to `Errors.swift`. `Speculative.swift`
   and `OuteTts/` moved under `Experimental/`.
2. **Access level.** Because of the split, seven members went from `fileprivate` to
   module-internal: `VSModel.subModels`, `tokenizer`, `currentDecoderType`, `loadExtModels()`,
   `unloadPrefillModels()`, `reReady()`, `generateExtMask(seqLen:currentPos:)`. Nothing became
   public.
3. **Pure helpers extracted verbatim** into `PipelineHelpers`, each called from its single
   original site: `selectContextWindowIndex` (from `VSModel.shortenPrefillMessages`),
   `paddedSwappedInputIds` (from `TokenStream.pad`), `swappedPositionIds` (from the nested
   `makeSwappedTensor`), `extMaskScalars` (from `VSModel.generateExtMask`).
4. **Loader consolidation.** The nine near-identical load functions of `ModelLoaderDefault`
   call one private `loadSubModel`. Requested compute units are the same as before: `emb`,
   `maskPrefill`, `maskPrefill64` → `.cpuOnly`; `head`, `decoderPrefill{i}`, `decoderExt{i}`,
   `prefillCache{i}`, `extCache{i}` → `.cpuAndNeuralEngine`; `rotaryEmb` → Core ML default.
5. **`VSTimer.clockExtToken(at:)`** gained a parameter that defaults to the current time
   (the original behaviour), so tests can supply timestamps.
6. **Compiler warnings fixed.**
   `extensions.swift`: the `@unchecked Sendable` conformances for the four `Unsafe*Pointer`
   types were redundant and are removed; the one for `MLState` is compiled only with
   toolchains older than Swift 6.2 (newer SDKs declare it); those for `MLModel`, `MLTask`
   and `MLMultiArray` are kept.
   `TokenStream.swift`: results of the cache-writer predictions are discarded explicitly
   (`_ = try await …`).
   `Tokenizer.swift`: an unused binding of `remove(at:)`'s result is dropped.
   `OuteTts.swift`: an unused loop variable and a `var` that is never mutated.
7. **Availability annotation.** `SamplingHelper` is annotated
   `@available(macOS 15.0, iOS 18.0, *)` like the other classes (it uses `MLTensor`); with the
   package's platform floor this has no effect.
8. **Documentation.** Doc comments were added throughout. The author's Chinese comments are
   kept, each followed by an English translation marked `(EN)`.
9. **Manifest.** `Package.swift` moved to the repository root; target paths point to
   `runtime/Sources/VectorSpace` and `runtime/Tests/VectorSpaceTests`; the test target copies
   `Fixtures/` as a resource and is built in Swift 5 language mode like the library.
   Dependency pins (`Package.resolved`) are unchanged.
10. **Attribution banners.** `Experimental/` files carry "experimental" banners and, where they
    derive from third-party code, the origin and licence (see `THIRD_PARTY.md`). Their code is
    unchanged apart from the two warning fixes in item 6.

---

## E. Tests

The original tests could only run on the author's machine (absolute paths to private model
directories). They are replaced by:

- pure-logic suites that run everywhere (sampling, bucket selection, padding and swap, decode
  mask, chat templates, truncation, timer definitions, model-object behaviour before the first
  prediction, experimental pure-logic code), using a small synthetic tokenizer fixture
  generated by `Tests/python/make_tiny_tokenizer.py`;
- opt-in suites that need a converted model directory, a real tokenizer folder or a Python
  interpreter, selected through environment variables and reported as skipped otherwise
  (`ModelIntegrationTests.swift`, `PythonReferenceTests.swift`).

The Python helper scripts moved from `Tests/VectorSpaceTests/python/` to `Tests/python/`.
They take all paths as arguments; `prompt_processor.py` gained an attribution header.
`Fixtures/test_messages.json` is a new, self-written conversation; `Fixtures/test_texts.json`
is the original list of test strings.

---

## F. Deliberately not changed

These were reviewed and left exactly as they were. They are documented as limitations in
`README.md`.

- **Bucket selection policy**: first bucket strictly larger than the prompt, else the largest
  bucket with front truncation.
- **KV-state lifecycle**: new states per request; no reuse across chat turns; no eviction.
- **Timer semantics**: all definitions, including the name `secondsToSecondToken` for what is
  a time to first token, the "skip the first 10 of more than 13" rule, and `extLoadSeconds`
  being about zero.
- **Warm-up**: 30 predictions; the early return after the second chunk.
- **Greedy decoding** and the dispatcher's order of operations.
- **Categorical draw fallback**: `sampleCategorical` and the temperature-only fast path
  return the last index when the uniform variate exceeds the Float16 probability sum.
- **`minP` with `type == .greedy`** still samples.
- **`MLTensor.topK` precondition**: `topK` equal to the vocabulary size (and temperature-only
  sampling with a vocabulary of at most 1024 entries) traps inside Core ML.
- **`VSTokenizedMessages.startOfMessageIndex` / `startOfContentIndex`** use Llama's offsets
  for every architecture; they only label removed ranges, whose *lengths* are correct.
- **`Experimental/Speculative.swift`**: unchanged, including a shape defect that makes it trap
  on reference-shaped inputs (documented in the file and by a disabled test).
- **OuteTTS text normalisation**: unchanged; it lacks upstream's `ftfy` step.
- Original identifier spellings (`extensionPipline`, `isFaske`, `maskePrefill`, `rotaryEmb`,
  `lastTokenTen`).

## License headers (2026-12-14, after review)

Comment-only change; no code changed. Every first-party source file in `Sources/`, `Tests/` and the root `Package.swift` now begins with
`Copyright 2025-2026 VoilaTech K.K.` and `SPDX-License-Identifier: Apache-2.0` (after a shebang or a
`swift-tools-version` line, which must stay first). Files that carried `Copyright 2025 voilatekku`
now name VoilaTech K.K., the holder given in `NOTICE`. Files copied or derived from other projects
keep their upstream headers and are listed in `THIRD_PARTY.md`.

