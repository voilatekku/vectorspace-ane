// Copyright 2025-2026 VoilaTech K.K.
// SPDX-License-Identifier: Apache-2.0
//
//  VSModel.swift
//  VectorSpace
//
//  The model objects: `VSModel` (sub-model lifecycle, context-bucket selection) and its two
//  front ends, `VSLanguageModel` (chat) and `VSHelperLM` (raw token IDs).
//
//  PIPELINE OVERVIEW
//  -----------------
//  One language model is a *set* of small Core ML models that share state:
//
//      emb ─► decoder chunk 0 ─► decoder chunk 1 ─► … ─► chunk N-1 (─► head) ─► logits0|1|2
//                 │  ▲               │  ▲
//             kvs ▼  │ read      kvs ▼  │ read
//            cache writer 0     cache writer 1          (one MLState per chunk)
//
//  * Every decoder chunk exists in two flavours: `decoderPrefill{i}` processes the whole
//    prompt in one fixed-shape call; `decoderExt{i}` processes one token per call and reads
//    the chunk's KV cache from a Core ML state. Neither flavour writes the state. Both return
//    the newly computed keys/values as an ordinary output (`kvs`).
//  * Two tiny "cache writer" models per chunk (`prefillCache{i}`, `extCache{i}`) copy `kvs`
//    into the state. They run in background tasks, off the critical path.
//  * The context length is variable through "buckets" (`VSModelMeta.contextWindows`, e.g.
//    `[64, 1024, 4000]`): every model was converted with one enumerated input shape per bucket.
//    The 64-token bucket is prefilled by the ext models themselves; larger buckets by the
//    prefill models, which are swapped in on demand and released as soon as they have run.
//
//  The per-request flow lives in `TokenStream` (TokenStream.swift); model loading in
//  `ModelLoaderDefault` (ModelLoader.swift).
//

import Foundation
import CoreML
import os



/// Base class holding the loaded sub-models of one converted language model.
///
/// Typical lifecycle (see `runtime/README.md`):
/// 1. `VSLanguageModel.fromDirectory(_:meta:)` — loads the tokenizer only.
/// 2. `loadModel()` — compile-by-load of the decode-side models, load them, warm up.
/// 3. `compilePrefills()` — compile-by-load of the prefill chunks (needed for prompts > 63 tokens).
/// 4. `respond(toMessages:config:)` — one `TokenStream` per request.
@available(macOS 15.0, iOS 18.0, *)
public class VSModel: @unchecked Sendable {
    /// Which decoder flavour currently occupies memory.
    public enum DecoderType {
        /// `decoderExt{i}`: single-token decode models (also prefill the 64-token bucket).
        case ext
        /// `decoderPrefill{i}`: whole-prompt prefill models for buckets larger than 64.
        case prefill
    }

    /// How much of the model has been through its first (compiling) load on this device.
    public enum CompiledState: Sendable {
        case none
        /// `loadModel()` finished: ext decoders and cache writers are compiled.
        case extOnly
        /// `compilePrefills()` finished as well.
        case all
    }
    /// The currently loaded sub-models, keyed by file stem (`"emb"`, `"decoderExt0"`, …).
    /// "Unloading" a sub-model means removing its entry.
    var subModels: [String: MLModel] = [:]
    var tokenizer: Tokenizer
    public var timer = VSTimer()
    /// EXPERIMENTAL / not wired in: reserved for a draft model for speculative decoding.
    /// Nothing in the runtime reads this property (see `Experimental/Speculative.swift`).
    public var speculatorModel: VSLanguageModel?
    public var meta: VSModelMeta
    let modelLoader: ModelLoader
    let logger = Logger(subsystem: "kk.voila.VectorSpace", category: "VSLanguageModel")
    var currentDecoderType: DecoderType = .ext
    public var compiledState: CompiledState = .none

    /// Never assigned (the code that would assign it is disabled in `reReady()`); awaiting it
    /// is therefore a no-op.
    var reReadTask: Task<Void, Error>?

    /// Loads the tokenizer only. Sub-models are loaded by `loadModel()`.
    init(modelLoader: ModelLoader, meta: VSModelMeta) async throws { //model loader:改文件的位置 (EN: model loader: lets the location of the files be changed)
        try modelLoader.checkRequiredFilesExist() //检测是否都下载完了 (EN: check whether everything has been downloaded)
        timer.clockStartPrefillLoad() //所有计时的 (EN: everything related to timing)
        self.modelLoader = modelLoader
        self.meta = meta
        self.tokenizer = try await modelLoader.loadTokenizer()
        timer.clockEndPrefillLoad()
    }

    /// Prepares the model for generation and reports progress in `0...1`.
    ///
    /// Steps:
    /// 1. **Compile-by-load** (progress 0 → 0.94): `ModelLoader.compileDecoders` loads every
    ///    `decoderExt{i}`, `prefillCache{i}` and `extCache{i}` once and discards it, so that
    ///    Core ML's on-device Neural Engine specialisation happens (and is cached) here.
    /// 2. Load the ext decoders and the shared models (`emb`, both mask generators, optional
    ///    `head`, all cache writers) and keep them.
    /// 3. **Warm-up**: 30 dummy prefill predictions in the 64-token bucket (all-ones input).
    ///    The original comment reads "this will significantly speed up TTFT"; no measurement
    ///    of the effect, and no rationale for the count of 30, is recorded.
    ///
    /// Prefill chunks are *not* touched; call `compilePrefills()` for those.
    public func loadModel() -> AsyncThrowingStream<Double, Error> {
        return AsyncThrowingStream { continuation in
            Task {
                do {
                    var currentProgress: Double = 0.0
                    for try await progress in modelLoader.compileDecoders(forCount: meta.decoderCount) {
                        logger.debug("loadModel. Compilation progress: \(Int(progress * 100))%")
                        currentProgress = progress * 0.94
                        continuation.yield(currentProgress)
                    }
                    if compiledState != .all {
                        compiledState = .extOnly
                    }
                    continuation.yield(0.96)
                    try await loadExtModels()
                    currentDecoderType = .ext
                    try await loadSharedModels()
                    continuation.yield(0.98)
                    // this will significantly speed up TTFT
                    for _ in 0..<30 {
                        try await fakePrefillPrediction()
                    }
                    continuation.yield(1.0)
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
        }
    }

    /// Compile-by-load of the prefill chunks (`decoderPrefill{i}`); sets `compiledState = .all`.
    /// Until this has completed, `respond` throws `VSError.prefillNotCompiled` for any prompt
    /// that does not fit the 64-token bucket.
    public func compilePrefills() -> AsyncThrowingStream<Double, Error> {
        return AsyncThrowingStream { continuation in
            Task {
                do {
                    for try await progress in modelLoader.compilePrefills(forCount: meta.decoderCount) {
                        logger.debug("Prefill compilation progress: \(Int(progress * 100))%")
                        continuation.yield(progress)
                    }
                    compiledState = .all
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
        }
    }

    /// Loads the models that stay resident for the lifetime of the object: the CPU models
    /// (`emb`, `maskPrefill64`, `maskPrefill`), the optional separate `head`, and both cache
    /// writers of every chunk.
    private func loadSharedModels() async throws {
        let embModel = try modelLoader.loadEmb()
        let maskPrefill64Model = try modelLoader.loadMaskPrefill64()
        let maskPrefillModel = try modelLoader.loadMaskPrefill()
        subModels["emb"] = embModel
        subModels["maskPrefill64"] = maskPrefill64Model
        subModels["maskPrefill"] = maskPrefillModel
        if !meta.integratedHead {
            let head = try modelLoader.loadHead()
            subModels["head"] = head
        }
        for i in 0..<meta.decoderCount {
            subModels["extCache\(i)"] = try modelLoader.loadExtCache(i)
            subModels["prefillCache\(i)"] = try modelLoader.loadPrefillCache(i)
        }
    }

    /// Loads the first `min(loadedPrefillMaxCount, decoderCount)` prefill chunks (at most 3).
    /// The remaining chunks are loaded one by one while the prefill pass advances
    /// (see `TokenStream.prefillPipeline(using:)`).
    func loadPrefillModels() async throws {
        logger.debug("loadPrefillModels")
        for i in 0..<Swift.min(meta.loadedPrefillMaxCount, meta.decoderCount) {
            subModels["decoderPrefill\(i)"] = try modelLoader.loadDecoder(i)
        }
    }


    func loadExtModels() async throws {
        logger.debug("loadExtModels")
        for i in 0..<meta.decoderCount {
            subModels["decoderExt\(i)"] = try modelLoader.loadDecoderExt(i)
        }
    }

    func unloadPrefillModels() {
        logger.debug("unloadPrefillModels")
        for i in 0..<meta.decoderCount {
            subModels["decoderPrefill\(i)"] = nil
        }
    }

    public func unloadExtModels() {
        logger.debug("unloadExtModels")
        for i in 0..<meta.decoderCount {
            subModels["decoderExt\(i)"] = nil
        }
    }

    /// Stub. It was meant to swap the prefill decoders back in after a response finished
    /// ("re-ready"); the body is disabled, so calling it does nothing:
    ///
    ///     reReadTask = Task {
    ///         unloadExtModels()
    ///         try await loadPrefillModels()
    ///     }
    func reReady() {
    }

    /// One warm-up prediction; overridden by the concrete model classes.
    func fakePrefillPrediction() async throws {
        fatalError()
    }

    // MARK: Context-bucket selection

    /// Selects the context bucket for a prompt and truncates the prompt to fit it.
    ///
    /// Policy (unchanged from the original; see `PipelineHelpers.selectContextWindowIndex`):
    /// the first bucket **strictly larger** than the templated prompt length; if none is
    /// larger, the largest bucket, and the prompt is truncated from the front of the oldest
    /// non-system message (`Tokenizer.shortenPrefillMessages(_:to:)`).
    ///
    /// Side effect: stores the choice in `meta.contextWindowIndex`.
    func shortenPrefillMessages(_ messages: VSTokenizedMessages) -> VSTokenizedMessages {
        let tokenCount = messages.tokenCount()
        let selectedIndex = PipelineHelpers.selectContextWindowIndex(tokenCount: tokenCount, contextWindows: meta.contextWindows)
        if meta.contextWindows[selectedIndex] > tokenCount {
            logger.debug("appropriateWindow \(self.meta.contextWindows[selectedIndex])")
        }
        meta.contextWindowIndex = selectedIndex
        return tokenizer.shortenPrefillMessages(messages, to: meta.contextWindow)
    }

    /// Attention mask for one decode step, shape `[1, 1, 1, seqLen]`
    /// (see `PipelineHelpers.extMaskScalars(seqLen:currentPos:)`). Built in Swift on the CPU.
    func generateExtMask(seqLen: Int, currentPos: Int) async -> MLTensor {
        let shape = [1, 1, 1, seqLen]
        let values = PipelineHelpers.extMaskScalars(seqLen: seqLen, currentPos: currentPos)

        let tensor = MLTensor(shape: shape, scalars: values, scalarType: Float16.self)
        return tensor
    }

}


/// Front end that takes and yields raw token IDs (no chat template, no detokenisation).
/// Used by the experimental OuteTTS path.
///
/// Differences from `VSLanguageModel`:
/// - `generate` performs **no bucket selection and no truncation**; the caller must set
///   `meta.contextWindowIndex` to a bucket that fits the prompt.
/// - `generate` always swaps to the prefill decoders, so the selected bucket must not be 64.
///
/// - Note: the class is declared without an access modifier (module-internal), as in the
///   original source.
@available(macOS 15.0, iOS 18.0, *)
class VSHelperLM: VSModel, @unchecked Sendable {
    weak fileprivate var currentTokenStream: TokenStreamForTokenIds?

    public static func fromDirectory(_ modelDirectory: URL, meta: VSModelMeta) async throws -> VSHelperLM {
        let modelLoader = ModelLoaderDefault(modelDirectory: modelDirectory, meta: meta)
        return try await .init(modelLoader: modelLoader, meta: meta)
    }

    public func generate(fromTokenIds tokenIds: [Int], config: VSResponseConfig = VSResponseConfig()) async throws -> TokenStreamForTokenIds {
        try await reReadTask?.value
        unloadExtModels()
        try await loadPrefillModels()
        currentDecoderType = .prefill
        timer.clockResponseRequested()
        let stream = TokenStreamForTokenIds(model: self, tokenIds: tokenIds, config: config)
        currentTokenStream = stream
        return stream
    }

    override func fakePrefillPrediction() async throws {
        logger.debug("fakePrefillPrediction")
        let emptyTokenIds: [Int] = [0]
        var config = VSResponseConfig()
        config.isFaske = true
        let fakeStream = TokenStreamForTokenIds(model: self, tokenIds: emptyTokenIds, config: config)
        let fakeInputIds = MLTensor(repeating: Int32(1), shape: [1,meta.contextWindow])
        _ = try await fakeStream.prefillPipeline(using: fakeInputIds)
    }

    public func cancel() {
        currentTokenStream?.cancelGeneration()
    }
}


/// Chat front end: messages in, a stream of text pieces out.
@available(macOS 15.0, iOS 18.0, *)
public final class VSLanguageModel: VSModel, @unchecked Sendable {
    weak fileprivate var currentTokenStream: TokenStreamForChat?

    /// Creates a model object for a converted model directory (see `ModelLoaderDefault` for the
    /// expected layout). Only the tokenizer is loaded here; call `loadModel()` next.
    public static func fromDirectory(_ modelDirectory: URL, meta: VSModelMeta) async throws -> VSLanguageModel {
        let modelLoader = ModelLoaderDefault(modelDirectory: modelDirectory, meta: meta)
        return try await .init(modelLoader: modelLoader, meta: meta)
    }

    /// Starts a response to a whole conversation and returns the stream of generated text.
    ///
    /// 1. Start the timer (`VSTimer.responseRequestedTime`).
    /// 2. Tokenise every message, append the open assistant message.
    /// 3. **Bucket selection** and truncation (`shortenPrefillMessages`).
    /// 4. **Decoder swap**: if the ext decoders are loaded and the chosen bucket is not 64,
    ///    unload them and load the prefill decoders (`VSError.prefillNotCompiled` if
    ///    `compilePrefills()` has not been run). A 64-token prompt needs no swap: the ext
    ///    decoders prefill it themselves.
    /// 5. Create a `TokenStreamForChat`, which immediately starts the prefill pass.
    ///
    /// Known limitation: every call builds a new stream with **fresh KV states** and prefills
    /// the entire (truncated) conversation again; the KV cache is not reused across turns.
    public func respond(toMessages messages: [VSMessage], config: VSResponseConfig = VSResponseConfig()) async throws -> TokenStreamForChat {
        try await reReadTask?.value
        timer.clockResponseRequested()
        let chatTemplateConfig = VSChatTemplateConfig(enableThinking: config.enableThinking)
        let tokenizedMessages = tokenizer.tokenizeMessages(messages, config: chatTemplateConfig)
        let addedGenMessages = tokenizer.addGenerationPrompt(to: tokenizedMessages)
        let shortenedMessages = shortenPrefillMessages(addedGenMessages)

        // Check if we need to swap from ext decoders to prefill decoders
        if self.currentDecoderType == .ext && meta.contextWindow != 64 {
            logger.debug("Context window changed from 64 to \(self.meta.contextWindow), loading prefill decoders")
            if self.compiledState == .extOnly {
                throw VSError.prefillNotCompiled
            }
            unloadExtModels()
            try await loadPrefillModels()
            currentDecoderType = .prefill
        }

        let stream = TokenStreamForChat(model: self, tokenizedMessages: shortenedMessages, config: config)
        currentTokenStream = stream
        return stream
    }

    /// One warm-up prediction: an all-ones `[1, contextWindow]` ID tensor (the 64 bucket while
    /// `loadModel()` runs) is pushed through the prefill pipeline of a throw-away stream with
    /// `isFaske = true`. With a single chunk the complete pass runs (decoder, cache write,
    /// logits, sampling). With two or more chunks the pipeline returns right after the decoder
    /// prediction of chunk index 1 (`if config.isFaske && i == 1 { return 0 }`), i.e. later
    /// chunks, the head and sampling are not exercised. The timer is reset afterwards.
    override func fakePrefillPrediction() async throws {
        logger.debug("fakePrefillPrediction")
        let emptyMessages = VSTokenizedMessages(messages: [], meta: .init(architecture: .llama))
        var config = VSResponseConfig()
//        TODO: fake prediction to warm up model
        config.isFaske = true
        let fakeStream = TokenStreamForChat(model: self, tokenizedMessages: emptyMessages, config: config)
        let fakeInputIds = MLTensor(repeating: Int32(1), shape: [1,meta.contextWindow])
        _ = try await fakeStream.prefillPipeline(using: fakeInputIds)
        timer = .init()
    }

    /// Asks the current stream to stop; its next token request throws `VSError.predictionCancelled`.
    public func cancel() {
        currentTokenStream?.cancelGeneration()
    }

}
