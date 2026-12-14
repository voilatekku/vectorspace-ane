# VectorSpace runtime (Swift package)

The on-device half of the project: a Swift package that loads the Core ML sub-models produced
by the converter and runs a decoder-only language model on the Apple Neural Engine.

This directory holds the sources and tests; the package manifest (`Package.swift`) and the
dependency pins (`Package.resolved`) are at the repository root.

```
Package.swift, Package.resolved      (repository root)
runtime/
  Sources/VectorSpace/
    VSModel.swift          model objects, loading, warm-up, context-bucket selection
    TokenStream.swift      one generation request: prefill, handover, decode, cache writes, bucket hop
    PipelineHelpers.swift  the model-free arithmetic (bucket choice, padding/swap, decode mask)
    ModelLoader.swift      sub-model loading, compute units, first-load compilation
    SamplingHelper.swift   greedy / temperature / top-k / top-p / min-p / repetition penalty
    Tokenizer.swift        swift-transformers wrapper + hard-coded chat templates (Qwen3, Llama 3)
    VSTimer.swift          wall-clock instrumentation
    DataModels/            VSResponseConfig, VSModelMeta, VSMessage
    Errors.swift, extensions.swift
    Experimental/          NOT wired into the LLM runtime (speculative sampling, OuteTTS)
  Tests/VectorSpaceTests/  Swift Testing suites (+ Fixtures/)
  Tests/python/            Python reference scripts for the opt-in cross-checks
  CHANGES.md               every difference from the original private sources
  THIRD_PARTY.md           derived code and dependencies
```

## Requirements

| | |
|---|---|
| Operating system | iOS 18+ or macOS 15+ (Core ML `MLState` and `MLTensor`) |
| Hardware | Apple silicon. The sources use `Float16`, which Swift does not provide on Intel Macs. |
| Swift tools version | 6.0 (`// swift-tools-version: 6.0`); both targets are built in Swift 5 language mode |
| Dependency | [huggingface/swift-transformers](https://github.com/huggingface/swift-transformers) ≥ 1.0.0 (tokenizer only; pinned to 1.0.0 in `Package.resolved`) |

Built and tested for this release with Swift 6.3 on macOS (arm64); the library target was
also cross-compiled for iOS 18 (arm64). Older Swift 6.0–6.2 toolchains were not tried.

## Adding the package

In `Package.swift` of the consuming project (replace the URL with wherever the repository is
published):

```swift
dependencies: [
    .package(url: "https://github.com/voilatekku/vectorspace-ane.git", branch: "main"),
],
targets: [
    .target(name: "MyApp", dependencies: [
        .product(name: "VectorSpace", package: "vectorspace-ane"),
    ]),
]
```

or in Xcode: *File ▸ Add Package Dependencies…* and select the `VectorSpace` library product.

## Usage

This example is compiled against the public API by
`Tests/VectorSpaceTests/ReadmeExampleTests.swift`.

```swift
import VectorSpace

// 1. Describe the converted model. The values must match the conversion.
let meta = VSModelMeta(
    contextWindows: [64, 300, 2000],   // context buckets, 64 first
    decoderCount: 1,                   // number of decoder chunks
    architecture: .qwen3,              // chat template + special tokens
    integratedHead: true               // LM head fused into the last chunk
)

// 2. Create the model object (loads the tokenizer only).
let model = try await VSLanguageModel.fromDirectory(modelDirectory, meta: meta)

// 3. First-load compilation, load, warm-up. Progress is in 0...1.
for try await progress in model.loadModel() {
    print("loading \(Int(progress * 100)) %")
}

// 4. Needed once before any prompt of 64 tokens or more.
for try await _ in model.compilePrefills() {}

// 5. Generate. Greedy decoding is the default.
var config = VSResponseConfig()
config.maxNewTokens = 256
config.enableThinking = false

let messages = [
    VSMessage(role: .system, content: "You are a concise assistant."),
    VSMessage(role: .user, content: "Why is the sky blue?"),
]
let stream = try await model.respond(toMessages: messages, config: config)
do {
    for try await piece in stream {
        print(piece, terminator: "")
    }
} catch VSError.predictionMaxLengthExceeded {
    // maxNewTokens reached: a normal way for a length-limited reply to end
}

// 6. Timers (see "What the timers measure").
if let ttft = model.timer.secondsToSecondToken, let rate = model.timer.tokensPerSecond {
    print("\ntime to first token: \(ttft) s, decode rate: \(rate) tokens/s")
}
```

How a stream ends:

| Event | What the consumer sees |
|---|---|
| The model emits its end-of-turn token | the `for try await` loop ends normally |
| `maxNewTokens` reached | `VSError.predictionMaxLengthExceeded` is thrown |
| The largest bucket is full (or the current one, with `slidingContextWindow = false`) | `VSError.predictionMaxSequenceLengthExceeded` |
| `model.cancel()` | `VSError.predictionCancelled` on the next token |
| Prompt of 64 tokens or more before `compilePrefills()` has completed | `respond` throws `VSError.prefillNotCompiled` |

For a multi-turn chat, append the assistant's reply and the next user message to `messages`
and call `respond` again with the whole conversation (see "Known limitations": the
conversation is prefilled again from scratch).

### Sampling

```swift
config.samplingStrategy = VSSamplingStrategy(type: .sample, temperature: 0.7, topK: 40, topP: 0.9)
```

The default is `.greedy` (argmax); every benchmark recorded for this project used the default.
Order of application: repetition penalty → temperature → top-k → top-p → min-p → draw.
Top-p and min-p sampling were corrected for this release (see `CHANGES.md`, entry 1).

## Model directory

`VSLanguageModel.fromDirectory(_:meta:)` expects one flat directory of **compiled** Core ML
models (`.mlmodelc`; the converter saves `.mlpackage` files and compiles them with
`xcrun coremlcompiler compile <name>.mlpackage <directory>`) plus the tokenizer files:

| File | Role | Inputs → outputs used by the runtime | Compute units requested |
|---|---|---|---|
| `emb.mlmodelc` | token embedding | `inputIds` → `hiddenStates` | `.cpuOnly` |
| `maskPrefill64.mlmodelc` | prefill attention mask, 64-token bucket | `seq_len`, `index` → `mask` | `.cpuOnly` |
| `maskPrefill.mlmodelc` | prefill attention mask, larger buckets | `seq_len`, `index` → `mask` | `.cpuOnly` |
| `decoderExt{i}.mlmodelc` | decode ("ext") chunk `i`: one token per call, reads the KV state; also prefills the 64 bucket | `x`, `mask`, `posIds` (+ state) → `kvs`, and `hiddenStates` or `logits0`, `logits1`, `logits2` | `.cpuAndNeuralEngine` |
| `decoderPrefill{i}.mlmodelc` | prefill chunk `i`: whole prompt per call, buckets > 64 | same names | `.cpuAndNeuralEngine` |
| `prefillCache{i}.mlmodelc` | cache writer: stores a prefill pass's keys/values in the state | `new_kv` (+ state) | `.cpuAndNeuralEngine` |
| `extCache{i}.mlmodelc` | cache writer: stores one token's keys/values at `position` | `new_kv`, `position` (+ state) | `.cpuAndNeuralEngine` |
| `head.mlmodelc` | LM head; only when `integratedHead == false` | `lastEmb` → `logits0`, `logits1`, `logits2` | `.cpuAndNeuralEngine` |
| `tokenizer.json`, `tokenizer_config.json` | Hugging Face tokenizer files of the source model (the release converter copies them from the checkpoint; with the original 2025 converter, copy them in by hand) | | |

`i` runs over `0 ..< decoderCount`. The GPU is never requested. `.cpuAndNeuralEngine` is a
*request*: Core ML decides per operation where it runs, and this package does not verify the
placement. (`rotaryEmb.mlmodelc` can be loaded by `ModelLoaderDefault.loadRotaryEmb()` with
default compute units, but nothing calls it.)

Nothing is read from disk to configure the runtime. The application states what was converted
through `VSModelMeta`:

| `VSModelMeta` field | Meaning |
|---|---|
| `contextWindows` | the context-length buckets the models were converted with (`ct.EnumeratedShapes`), ascending. **The first entry must be 64** (the initialiser traps otherwise). Example: `[64, 300, 2000]`. |
| `decoderCount` | number of decoder chunks the layers were split into (default 4) |
| `architecture` | `.qwen3` (default) or `.llama`: selects the hard-coded chat template and special-token IDs |
| `integratedHead` | `true`: the last chunk outputs `logits0/1/2`; `false` (default): a separate `head.mlmodelc` |
| `contextWindowIndex`, `contextWindow` | the bucket currently in use; set by the runtime |
| `loadedPrefillMaxCount` | derived: `min(decoderCount, 3)`, the number of prefill chunks kept loaded at once |
| `numHiddenLayers`, `cacheSize` (initialiser arguments) | accepted and ignored |

## How a request runs

Detailed doc comments are in the sources; this is the map.

1. **Loading** (`VSModel.loadModel()`, `VSModel.swift`). *Compile-by-load*: every
   `decoderExt{i}`, `prefillCache{i}` and `extCache{i}` is loaded once and discarded, so that
   Core ML's on-device specialisation for the Neural Engine happens, and is cached by the
   system, before the first request (`ModelLoaderDefault.compileDecoders`). Then the ext
   decoders, the CPU models, the optional head and all cache writers are loaded and kept.
   Finally 30 warm-up predictions run in the 64-token bucket. `compilePrefills()` does the
   same first load for the prefill chunks, which is the slowest part and therefore separate.
2. **Bucket selection** (`VSModel.shortenPrefillMessages`,
   `PipelineHelpers.selectContextWindowIndex`). The first bucket *strictly larger* than the
   templated prompt; if there is none, the largest bucket, and the prompt is truncated from
   the front of the oldest non-system message.
3. **Prefill** (`TokenStream.prefillPipeline`). The prompt is zero-padded to the bucket and
   the last real token is swapped into slot 0 (IDs and position IDs), so the next-token logits
   are always read at output index 0. The 64 bucket is prefilled by the ext decoders; larger
   buckets by the prefill decoders, each of which is released right after it has run.
4. **Prefill → ext handover.** While the remaining prefill chunks still run, the ext decoders
   are loaded again in background tasks; each decode step awaits the load of the chunk it
   needs.
5. **KV cache.** Each chunk has one `MLState`, created per request and sized at conversion
   time for the largest bucket. It is passed to four models: the two decoders (the ext decoder
   reads it; the prefill graph declares no state) and the two cache writers (which write it).
   The decoders return new keys/values as an ordinary output; the cache-writer prediction runs
   in a background task and is awaited only when the *next* token reaches the same chunk.
6. **Decode** (`TokenStream.extensionPipline`). One token per step. The bucket is signalled
   to Core ML through the input shapes (`mask` = `[1, 1, 1, bucket]`, and one extra zero column
   per bucket index on `posIds` and `x`). The next token is always computed one step ahead of
   the consumer (`TokenStream.nextTokenID`).
7. **Bucket hop** (`TokenStream.expandExtContextWindow`). When the sequence fills the
   bucket, the stream switches to the next larger one by changing the input shapes. Nothing is
   copied or recomputed, because the state already has the size of the largest bucket.

## What the timers measure

`model.timer` is a `VSTimer` (wall clock, `CFAbsoluteTimeGetCurrent()`):

| Property | Definition |
|---|---|
| `secondsToSecondToken` | **Time to first token**, despite the name: from the call of `respond` until the first generated token is handed to the consumer. Includes tokenisation, a decoder swap if one is needed, the whole prefill pass and sampling. |
| `averageExtSeconds` | Mean interval between consecutive token deliveries. If more than 13 tokens were delivered, the first 10 are left out; otherwise all are used. |
| `tokensPerSecond` | `1 / averageExtSeconds` |
| `prefillTokenSeconds` | from the call of `respond` until the prefill pass returned its token (before delivery) |
| `prefillLoadSeconds` | duration of the model object's initialiser, i.e. the tokenizer load only |
| `extLoadSeconds` | difference of two timestamps taken back to back: about 0, carries no information |

Model loading, first-load compilation and warm-up are not covered by any timer. Because of
the one-token look-ahead, delivery intervals equal per-token compute time only when the
consumer is not slower than the model. The timer is not synchronised; read it after the
stream has ended.

## Known limitations

These are properties of the original implementation, kept unchanged on purpose.

- **No KV-cache reuse across turns.** Every `respond` call creates new states and prefills
  the whole (possibly truncated) conversation again.
- **Sliding-window eviction is not implemented.** `VSResponseConfig.slidingContextWindow`
  only decides whether a full bucket leads to a hop to the next bucket (`true`) or to an error
  (`false`). When the largest bucket is full, generation stops with
  `predictionMaxSequenceLengthExceeded`.
- **Bucket policy.** The smallest bucket that leaves room for at least one generated token is
  chosen; a prompt of exactly 64 tokens therefore goes to the second bucket. Truncation
  removes tokens from the front of the oldest non-system message and can drop whole messages;
  system messages are never shortened.
- **One request at a time, not thread-safe.** `meta.contextWindowIndex`, the timer and the
  loaded-model table are shared mutable state of the model object, without locking; the
  classes are marked `@unchecked Sendable`.
- **The model description is not validated.** `ModelLoaderDefault.checkRequiredFilesExist()`
  is a no-op; a missing file or a `VSModelMeta` that does not match the conversion shows up as
  a Core ML error or a crash (several lookups are force-unwrapped).
- **Compute placement is requested, not verified** (see "Model directory").
- **Warm-up.** The 30 warm-up predictions are kept as they were; no measurement of their
  effect is recorded. With two or more chunks a warm-up prediction ends after the second
  chunk's decoder.
- **Chat templates are hard-coded** with the token IDs of Qwen3 and Llama 3.x; tools and
  images are not supported, and the Llama template has no default system preamble.
- **Sampling quirks** (unchanged): the categorical draw falls back to the *last* vocabulary
  index if the uniform variate exceeds the Float16 probability sum (a rare rounding effect);
  with `minP` set, a token is sampled even when `type == .greedy`; `topK` must be smaller
  than the vocabulary size, and temperature-only sampling needs a vocabulary larger than
  1024, otherwise `MLTensor.topK` traps.
- **`VSHelperLM`** (raw token IDs in and out) is module-internal, performs no bucket
  selection or truncation, and always uses the prefill decoders.

## Experimental code (not wired into the LLM runtime)

`Sources/VectorSpace/Experimental/` compiles, but is not part of the supported API and has no
recorded results.

- **`Speculative.swift`** — the accept/reject step of speculative decoding (a port of Hugging
  Face Transformers' `_speculative_sampling`). Nothing calls it; there is no draft-model loop,
  and `VSModel.speculatorModel` is never read. Known defect: with inputs shaped like the
  reference algorithm's it traps with a broadcasting error (documented in the file header and
  by a disabled test).
- **`OuteTts/`** — an OuteTTS-1.0 text-to-speech pipeline on top of `VSHelperLM` (all types
  are module-internal). It additionally expects `quantizer.mlmodelc` and `decoderNE.mlmodelc`
  in the model directory and a speaker profile in the OuteTTS v3 JSON format. **No speaker
  profile ships with this repository.** The text chunker, the audio helpers and the prompt
  construction are unit-tested; the end-to-end path was not run for this release. Known
  divergence from upstream: the Swift text normalisation has no `ftfy` step, so text with
  typographic quotes is normalised differently.

## Building and testing

From the repository root:

```sh
swift build
swift test
```

Add `--scratch-path <dir>` to keep build products out of the checkout. The library target can also be
cross-compiled for iOS (arm64), without signing, with

```sh
xcodebuild -scheme VectorSpace -destination 'generic/platform=iOS' \
  -derivedDataPath <dir> CODE_SIGNING_ALLOWED=NO build
```

(this command was reported to succeed by a December 2026 review run on macOS 26.5.2; it builds, it does
not run anything on a device). The default test run
needs no network (after dependency resolution), no model files and no Python: the pure-logic
suites run, and every test that needs external files is reported as *skipped* with the name of
the environment variable that enables it.

| Suite (file) | What it covers | Needs |
|---|---|---|
| `SamplingTests` | greedy unchanged; corrected top-p / min-p distributions (deterministic and seeded statistical tests); other sampling paths and their quirks | — |
| `PipelineHelpersTests` | bucket selection, prefill padding and swap, decode-step mask | — |
| `ChatTemplateTests` | Qwen3 and Llama templates, token counts, tokenizer wrapper, prompt truncation | bundled synthetic tokenizer |
| `ModelObjectTests` | `VSModelMeta`; `VSLanguageModel` behaviour up to the first prediction (bucket choice, decoder swap, error paths) with a loader that has no models | bundled synthetic tokenizer |
| `VSTimerTests` | timer definitions | — |
| `ExperimentalTests` | OuteTTS chunker, resampling, WAV writing, prompt construction; the speculative-sampling test is disabled (known defect) | — |
| `ReadmeExampleTests` | the usage example above compiles against the public API | — |
| `ModelIntegrationTests` | load, greedy generation, determinism, bucket hop, prefill path, OuteTTS end to end | `VECTORSPACE_MODEL_DIR` … |
| `PythonReferenceTests` | tokenizer and chat template against Hugging Face references; OuteTTS prompt code against Python | `VECTORSPACE_PYTHON`, `VECTORSPACE_TOKENIZER_DIR` … |

Environment variables for the opt-in tests:

| Variable | Meaning | Default |
|---|---|---|
| `VECTORSPACE_MODEL_DIR` | converted model directory (see above) | unset: integration tests are skipped |
| `VECTORSPACE_CONTEXT_WINDOWS` | buckets of that model, comma separated | `64,300,2000` |
| `VECTORSPACE_DECODER_COUNT` | number of decoder chunks | `1` |
| `VECTORSPACE_ARCHITECTURE` | `qwen3` or `llama` | `qwen3` |
| `VECTORSPACE_INTEGRATED_HEAD` | `1` or `0` | `1` |
| `VECTORSPACE_COMPILE_PREFILLS` | `1` also runs the tests that need the prefill decoders (first load can take minutes) | unset |
| `VECTORSPACE_LOGITS_DUMP` | file to which one request's prefill logits are written as JSON, for comparison with a reference | unset |
| `VECTORSPACE_TOKENIZER_DIR` | local Hugging Face model folder with `tokenizer.json` and `tokenizer_config.json` | unset |
| `VECTORSPACE_PYTHON` | Python interpreter for `Tests/python` (see its README for the packages) | unset |
| `VECTORSPACE_OUTETTS_MODEL_DIR`, `VECTORSPACE_OUTETTS_SPEAKER_JSON` | converted OuteTTS directory and a speaker profile (experimental path) | unset |

The integration tests check function only (it loads, greedy output repeats, the bucket logic
behaves as documented). They measure nothing.
