// Copyright 2025-2026 VoilaTech K.K.
// SPDX-License-Identifier: Apache-2.0
//
//  TokenStream.swift
//  VectorSpace
//
//  One generation request: prefill pass, prefill→ext handover, token-by-token decoding,
//  background KV-cache writes, context-bucket hop.
//

import Foundation
import CoreML
import os

/// The state and control flow of **one** generation request.
///
/// A stream owns one `MLState` per decoder chunk (the chunk's KV cache). The same state
/// object is handed to four different `MLModel`s:
///
/// | Model | Access to the state |
/// |---|---|
/// | `decoderExt{i}` | reads cached keys/values (decode steps, and the 64-bucket prefill) |
/// | `decoderPrefill{i}` | passed for uniformity; the prefill graph declares no state |
/// | `prefillCache{i}` | writes the `kvs` of a whole prefill pass (slots `0 ..< bucket`) |
/// | `extCache{i}` | writes the `kvs` of one decode step at slot `position` |
///
/// The state is created from the `prefillCache{i}` model (`makeState()`); it is sized for the
/// largest bucket at conversion time.
///
/// Lifecycle: `init` → (subclass starts) `singlePrediction()` = prefill → the consumer pulls
/// tokens through `nextTokenID()`, each call scheduling the following decode step.
///
/// Known limitation: states live and die with the stream. A new request creates new, empty
/// states and prefills its whole prompt again (no KV reuse across chat turns).
@available(macOS 15.0, iOS 18.0, *)
public class TokenStream: @unchecked Sendable {
    let model: VSModel
    let config: VSResponseConfig
    /// The most recent token as a `[1, 1]` Int32 tensor (input of the next decode step).
    var lastTokenTen: MLTensor {
        fatalError()
    }
    var isCancelled = false
    /// `true` until the prefill pass has produced the first token.
    var isInPrefill = true

    /// Per chunk: the pending KV-cache write (`prefillCache{i}` / `extCache{i}`), started right
    /// after the chunk's decoder returned and awaited before that chunk's *next* prediction.
    var cacheUpdateTasks: [Task<Void, Error>?]
    /// Per chunk: a pending background model load (next prefill chunk, or the ext decoder that
    /// replaces a prefill chunk that has just run); awaited before the chunk is used.
    var modelLoadTasks: [Task<Void, Error>?]
    /// The look-ahead prediction of the next token (see `nextTokenID()`).
    var predictionTask: Task<Int, Error>?
    var attentionMaskTask: Task<MLTensor, Error>?
    /// One KV-cache state per decoder chunk, shared by that chunk's four models.
    var decoderStates: [MLState]
    let logger = Logger(subsystem: "kk.voila.VectorSpace", category: "TokenStream")
    let samplingHelper = SamplingHelper()

    var generatedTokens: [Int] = []
    fileprivate(set) var prefillLength: Int = 0
    /// Number of tokens in the sequence so far (prompt + generated).
    var currentLength: Int {
        fatalError()
    }
    /// Position of the last token of the sequence.
    var currentIndex: Int {
        currentLength - 1
    }

    /// Creates the per-chunk KV states. Requires `prefillCache{i}` to be loaded
    /// (`VSModel.loadModel()`).
    init(model: VSModel, config: VSResponseConfig) {
        self.model = model
        self.config = config
        decoderStates = (0..<model.meta.decoderCount).map { i in
            model.subModels["prefillCache\(i)"]!.makeState()
        }
        cacheUpdateTasks = Array(repeating: nil, count: model.meta.decoderCount)
        modelLoadTasks = Array(repeating: nil, count: model.meta.decoderCount)
    }


    /// Builds the prefill input-ID tensor `[1, bucket]`: zero-padded, with the last real token
    /// swapped into slot 0 (see `PipelineHelpers.paddedSwappedInputIds`).
    func pad(tokenIds: [Int])  -> MLTensor {
        let targetLength = model.meta.contextWindow
        logger.debug("currentIndex \(self.currentIndex)")
        let int32Scalars = PipelineHelpers.paddedSwappedInputIds(tokenIds: tokenIds, targetLength: targetLength, lastIndex: currentIndex)
        let tensor: MLTensor = MLTensor(shape: [1, targetLength], scalars: int32Scalars, scalarType: Int32.self)

        return tensor
    }


    func cancelGeneration() {
        isCancelled = true
    }


    /// Returns the next generated token ID, or `nil` at end of turn.
    ///
    /// **One-token look-ahead.** The token returned here was computed by `predictionTask`,
    /// which was started earlier (by the subclass initialiser for the first token, by the
    /// previous call for all others). Before returning, this method appends the token to the
    /// sequence and immediately starts the task for the *following* token, so the model keeps
    /// working while the consumer detokenises and renders.
    ///
    /// The look-ahead task applies, in order: cancellation, `maxNewTokens`, the
    /// `slidingContextWindow == false` limit, and the **bucket hop** when the sequence has
    /// filled the current bucket.
    func nextTokenID() async throws -> Int? {
        let tokenID = try await predictionTask!.value
        if tokenID == model.tokenizer.specialTokens.eot.id {
            model.reReady()
            return nil
        }
        appendToGeneration(tokenID)

        predictionTask = Task {
            if isCancelled {
                model.reReady()
                throw VSError.predictionCancelled
            }

            // Check if we've reached the maximum tokens
            if let maxTokens = config.maxNewTokens, generatedTokens.count >= maxTokens {
                model.reReady()
                throw VSError.predictionMaxLengthExceeded
            }

            if config.slidingContextWindow == false,
               currentLength >= model.meta.contextWindow {
                logger.debug("exceed max contextWindow")
                model.reReady()
                throw VSError.predictionMaxSequenceLengthExceeded
            }

            if currentLength == model.meta.contextWindow {
                // The current bucket is full. A sliding window (evicting old tokens and their
                // cache entries) was sketched here but never implemented:
//                    let (messages, deletedRange) = model.tokenizer.shortenMessages(tokenizedMessages, goal: 100)
//                    tokenizedMessages = messages
//                    async let task1: Void = removeExtCache(state: state1, at: deletedRange)
//                    async let task2: Void = removeExtCache(state: state2, at: deletedRange)
//                    _ = await (task1, task2)
                // Instead, hop to the next larger bucket (throws when there is none).
                try expandExtContextWindow()
            }
            return try await singlePrediction()
        }

        return tokenID
    }


    /// The prefill pass: runs the whole (padded) prompt through all chunks once and returns
    /// the first generated token.
    ///
    /// - Parameter tensor: `[1, bucket]` Int32 input IDs from `pad(tokenIds:)`.
    ///
    /// Steps:
    /// 1. **Mask (CPU model, concurrent).** `maskPrefill64` (bucket 64) or `maskPrefill`
    ///    (larger buckets) is called with `seq_len` = bucket and `index` = position of the last
    ///    real token, in a task that overlaps with the embedding lookup.
    /// 2. **Embedding** (`emb`, CPU) and **position IDs** with slot 0 / slot `index` exchanged
    ///    (`PipelineHelpers.swappedPositionIds`).
    /// 3. **Per chunk i:**
    ///    - bucket 64: `decoderExt{i}` does the prefill itself.
    ///    - larger buckets: wait for a pending load of this chunk, run `decoderPrefill{i}`,
    ///      **release it immediately**, and start a background load of either the prefill chunk
    ///      `i + loadedPrefillMaxCount` (sliding window of at most 3 loaded prefill chunks) or,
    ///      when no prefill chunk is left to load, of an ext decoder: this is the
    ///      **prefill→ext handover**, which overlaps with the remaining prefill work.
    ///    - start a background task that writes the chunk's `kvs` into the chunk's state
    ///      through `prefillCache{i}` (**off the critical path**: the next chunk does not wait
    ///      for it; the first decode step on this chunk does).
    /// 4. **After the last chunk:** start loading the remaining ext decoders, read the three
    ///    logit tensors (`logits0|1|2`, from the chunk itself or from `head`), concatenate them
    ///    along the vocabulary axis, gather slot 0 (the last real token, thanks to the swap),
    ///    and sample.
    func prefillPipeline(using tensor: MLTensor) async throws -> Int {
        logger.debug("in prefillPipeline. Index is \(self.currentIndex)")
        attentionMaskTask = Task {
            let seqLenTensor = MLTensor(shape: [1], scalars: [Int32(model.meta.contextWindow)], scalarType: Int32.self)
            let index = MLTensor(shape: [1], scalars: [Int32(currentIndex)])
            let maskInputs = [
                "seq_len": seqLenTensor,
                "index": index
            ]
            let maskModel: MLModel
            if model.meta.contextWindow == 64 {
                maskModel = model.subModels["maskPrefill64"]!
            } else {
                maskModel = model.subModels["maskPrefill"]!
            }
            let maskResult = try await maskModel.prediction(from: maskInputs)
            return maskResult["mask"]!
        }
        let embInputs = [
            "inputIds": tensor
        ]
        let embResult = try await model.subModels["emb"]!.prediction(from: embInputs)
        let embeddings = embResult["hiddenStates"]!
        func makeSwappedTensor(n: Int) -> MLTensor {
            let s = model.meta.contextWindow
            let scalars = PipelineHelpers.swappedPositionIds(lastIndex: n, contextWindow: s)

            return MLTensor(shape: [s], scalars: scalars, scalarType: Float16.self)
        }
        var posIds = makeSwappedTensor(n: currentIndex)
        posIds = posIds.expandingShape(at: 1)
        let attentionMask = try await attentionMaskTask!.value

        var currentEmbeddings = embeddings
        for i in 0..<model.meta.decoderCount {
            let decoderInputs: [String: MLTensor] = [
                "x": currentEmbeddings,
                "mask": attentionMask,
                "posIds": posIds,
            ]
            let decoderResult: [String: MLTensor]
            if model.meta.contextWindow == 64 {
                // 64-token bucket: the ext (decode) model prefills.
                decoderResult = try await model.subModels["decoderExt\(i)"]!.prediction(from: decoderInputs, using: decoderStates[i])
            } else {
                // Larger bucket: dedicated prefill model, used once and released.
                try await modelLoadTasks[i]?.value
                decoderResult = try await model.subModels["decoderPrefill\(i)"]!.prediction(from: decoderInputs, using: decoderStates[i])
                model.subModels["decoderPrefill\(i)"] = nil
                if i < model.meta.decoderCount - model.meta.loadedPrefillMaxCount {
                    // Keep the window of loaded prefill chunks moving.
                    modelLoadTasks[i+model.meta.loadedPrefillMaxCount] = Task {
                        model.subModels["decoderPrefill\(i+model.meta.loadedPrefillMaxCount)"] = try model.modelLoader.loadDecoder(i+model.meta.loadedPrefillMaxCount)
                    }
                } else {
                    // No prefill chunk left to load: start bringing the ext decoders back
                    // (prefill→ext handover) while the remaining prefill chunks still run.
                    let index = i - (model.meta.decoderCount - model.meta.loadedPrefillMaxCount)
                    modelLoadTasks[index] = Task {
                        model.subModels["decoderExt\(index)"] = try model.modelLoader.loadDecoderExt(index)
                    }
                }
            }

            // Warm-up predictions stop here for the second chunk.
            if config.isFaske && i == 1 {
                return 0
            }

            // KV-cache write, off the critical path: the chunk's new keys/values are copied
            // into the chunk's state by the cache-writer model while the pipeline moves on.
            cacheUpdateTasks[i] = Task {
                let extCacheInputs = [
                    "new_kv": decoderResult["kvs"]!,
                ]
                _ = try await model.subModels["prefillCache\(i)"]!.prediction(from: extCacheInputs, using: decoderStates[i])
            }

            // For all decoders except the last, use non-integrated head (hiddenStates)
            if i == model.meta.decoderCount - 1 {
                if model.currentDecoderType != .ext {
                    // Load remaining exts
                    for index in (model.meta.loadedPrefillMaxCount-1)..<model.meta.decoderCount {
                        modelLoadTasks[index] = Task {
                            model.subModels["decoderExt\(index)"] = try model.modelLoader.loadDecoderExt(index)
                        }
                    }
                    model.currentDecoderType = .ext
                }

                // Last decoder - use integrated/separate head logic
                let (logits0, logits1, logits2) = try await extractLogits(from: decoderResult)
                var logits = logits0.concatenated(with: logits1, alongAxis: -1).concatenated(with: logits2, alongAxis: -1)
                await config.logitHandler?(logits, currentLength)
                logits = gatherLastDimension(tensor: logits)
                let predictedTokenId = await samplingHelper.sample(from: logits, strategy: config.samplingStrategy, generatedTokens: generatedTokens)
                return predictedTokenId
            } else {
                // Non-last decoder - use hiddenStates as input for next decoder
                currentEmbeddings = decoderResult["hiddenStates"]!
            }
        }

        fatalError("Should not reach here - loop should return in last iteration")
    }

    /// Selects sequence slot 0 of the prefill logits. Because of the input swap, slot 0 holds
    /// the last real token, so these are the next-token logits. (The name is historical.)
    func gatherLastDimension(tensor: MLTensor) -> MLTensor {
        let lastIndex = MLTensor([Int32(0)], scalarType: Int32.self)
        return tensor.gathering(atIndices: lastIndex, alongAxis: 1)
    }

    /// The **3-way LM head**: the vocabulary projection is split into three parts whose
    /// outputs `logits0`, `logits1`, `logits2` are concatenated by the caller. With
    /// `integratedHead` the last decoder chunk produces them; otherwise the separate `head`
    /// model is fed the chunk's `hiddenStates` (input name `lastEmb`).
    func extractLogits(from decoderResult: [String: MLTensor]) async throws -> (MLTensor, MLTensor, MLTensor) {
        let logits0: MLTensor
        let logits1: MLTensor
        let logits2: MLTensor

        if model.meta.integratedHead {
            // Head logic is integrated into decoder outputs
            logits0 = decoderResult["logits0"]!
            logits1 = decoderResult["logits1"]!
            logits2 = decoderResult["logits2"]!
        } else {
            // Use separate head model
            let headInput = ["lastEmb": decoderResult["hiddenStates"]!]
            let headResult = try await model.subModels["head"]!.prediction(from: headInput)
            logits0 = headResult["logits0"]!
            logits1 = headResult["logits1"]!
            logits2 = headResult["logits2"]!
        }

        return (logits0, logits1, logits2)
    }

    /// One decode ("ext") step: runs the last token through all chunks and returns the next
    /// token. (The spelling `extensionPipline` is original.)
    ///
    /// - Parameter tensor: `[1, 1]` Int32, the last token.
    ///
    /// Steps:
    /// 1. Mask `[1, 1, 1, bucket]` built in Swift (`VSModel.generateExtMask`), concurrently with
    ///    the embedding lookup.
    /// 2. **Bucket signalling through input shapes.** Core ML picks the enumerated shape, and
    ///    therefore the context length, from the input shapes. So that every bucket has a
    ///    unique shape for every input, bucket index `b` is encoded as: `mask` =
    ///    `[1, 1, 1, bucket]`, `posIds` = `[1, 1 + b]` (zero-padded), `x` =
    ///    `[1, 1, hidden + b]` (zero-padded). The padding columns are sliced away inside the
    ///    converted model. Inside the graph, `mask.shape[3] - mask.shape[2]` = `bucket - 1` is
    ///    the number of cache slots read; the token's own key/value is appended after them,
    ///    which is why the mask's last slot is always open.
    /// 3. **Per chunk i:** await the chunk's pending cache write and pending model load, run
    ///    `decoderExt{i}` against the chunk's state, then start a background task that writes
    ///    this token's `kvs` at `position` through `extCache{i}`. The write overlaps with the
    ///    following chunks, sampling and detokenisation; it is only awaited when the *next*
    ///    token reaches the same chunk.
    /// 4. After the last chunk: 3-way head logits, concatenation, sampling.
    ///
    /// With several chunks the padding of `x` is re-applied for every chunk, because a
    /// non-final chunk returns `hiddenStates` of the plain hidden width.
    func extensionPipline(using tensor: MLTensor) async throws -> Int {
        attentionMaskTask = Task {
            let nextPos = currentIndex
            return await model.generateExtMask(seqLen: model.meta.contextWindow, currentPos: nextPos)
        }
        let embInputs = [
            "inputIds": tensor
        ]
        let embResult = try await model.subModels["emb"]!.prediction(from: embInputs)
        var embeddings = embResult["hiddenStates"]!
        let attentionMask = try await attentionMaskTask!.value
        var posIds = MLTensor(shape: [1,1], scalars: [Float16(currentIndex)], scalarType: Float16.self)

        if model.meta.contextWindowIndex > 0 {
            let posIdsDummy = MLTensor(zeros: [1,model.meta.contextWindowIndex], scalarType: Float16.self)
            posIds = posIds.concatenated(with: posIdsDummy, alongAxis: 1)
        }

        for i in 0..<model.meta.decoderCount {
            if model.meta.contextWindowIndex > 0 {
                let tensor = MLTensor(zeros: [1,1,model.meta.contextWindowIndex], scalarType: Float16.self)
                embeddings = embeddings.concatenated(with: tensor, alongAxis: 2)
            }
            try await cacheUpdateTasks[i]?.value
            try await modelLoadTasks[i]?.value
            let decoderInputs: [String: MLTensor] = [
                "x": embeddings,
                "mask": attentionMask,
                "posIds": posIds,
            ]
            let decoderResult = try await model.subModels["decoderExt\(i)"]!.prediction(from: decoderInputs, using: decoderStates[i])

            // KV-cache write for this token, off the critical path.
            cacheUpdateTasks[i] = Task {
                let position = MLTensor(shape: [1], scalars: [Int32(currentIndex)], scalarType: Int32.self)
                let extCacheInputs = [
                    "new_kv": decoderResult["kvs"]!,
                    "position": position
                ]
                _ = try await model.subModels["extCache\(i)"]!.prediction(from: extCacheInputs, using: decoderStates[i])
            }

            // For all decoders except the last, use non-integrated head (hiddenStates)
            if i == model.meta.decoderCount - 1 {
                // Last decoder - use integrated/separate head logic
                let (logits0, logits1, logits2) = try await extractLogits(from: decoderResult)
                let logits = logits0.concatenated(with: logits1, alongAxis: -1).concatenated(with: logits2, alongAxis: -1)
                let predictedTokenId = await samplingHelper.sample(from: logits, strategy: config.samplingStrategy, generatedTokens: generatedTokens)
                return predictedTokenId
            } else {
                // Non-last decoder - use hiddenStates as input for next decoder
                embeddings = decoderResult["hiddenStates"]!
            }
        }

        fatalError("Should not reach here - loop should return in last iteration")
    }

    /// Computes one token: the prefill pass on the first call, a decode step afterwards.
    ///
    /// The prefill pass itself yields the first generated token. `VSTimer.prefillTokenTime`
    /// and `VSTimer.endExtLoadTime` are stamped back to back right after it.
    func singlePrediction() async throws -> Int {
        let predictedTokenId: Int
        switch isInPrefill {
        case true:
            let tokenIds = try await prefillPrepareTokenIds()
            let paddedInputIds = pad(tokenIds: tokenIds)
            predictedTokenId = try await prefillPipeline(using: paddedInputIds)
            logger.debug("prefillClocked")
            model.timer.clockPrefillToken()
            isInPrefill = false
            model.timer.clockEndExtLoad()
        case false:
            predictedTokenId = try await extensionPipline(using: lastTokenTen)
        }
        return predictedTokenId
    }

    /// The full prompt as token IDs; provided by the subclasses.
    func prefillPrepareTokenIds() async throws -> [Int] {
        fatalError()
    }

    func appendToGeneration(_ predictedTokenId: Int) {
        generatedTokens.append(predictedTokenId)
    }

    /// **Bucket hop without copying.** When the sequence has filled the current bucket, the
    /// stream simply moves `meta.contextWindowIndex` to the next larger bucket. Nothing is
    /// copied or re-prefilled: the per-chunk state was allocated for the largest bucket when it
    /// was created, and the cached entries stay where they are. From the next decode step on,
    /// the inputs are built with the new bucket's shapes (longer mask, one more padding column
    /// in `posIds`/`x`), which makes Core ML select the enumerated shape that reads more cache
    /// slots.
    ///
    /// Throws `VSError.predictionMaxSequenceLengthExceeded` when already in the largest bucket.
    func expandExtContextWindow() throws {
        guard let newWindowIndex = findNextWindowIndex() else {
            throw VSError.predictionMaxSequenceLengthExceeded
        }
        logger.debug("expandExtContextWindow newWindow: \(self.model.meta.contextWindows[newWindowIndex])")
        model.meta.contextWindowIndex = newWindowIndex
        // Cache expansion is handled by MLState automatically

        func findNextWindowIndex() -> Int? {
            let currentIndex = model.meta.contextWindowIndex

            // Find the next larger window index
            if currentIndex + 1 < model.meta.contextWindows.count {
                return currentIndex + 1
            }
            return nil
        }
    }

}

/// Streams the reply as text pieces.
@available(macOS 15.0, iOS 18.0, *)
extension TokenStreamForChat: AsyncSequence {
    public typealias Element = String

    public func makeAsyncIterator() -> TokenIterator {
        isCancelled = false
        return TokenIterator(stream: self)
    }

    /// Pulls token IDs from the stream and detokenises them incrementally. Tokens are
    /// buffered while the decoded text ends in an incomplete UTF-8 sequence (U+FFFD), so that
    /// multi-token characters are emitted whole.
    ///
    /// `VSTimer.clockExtToken()` is called here for every token received, including the first.
    public class TokenIterator: AsyncIteratorProtocol, @unchecked Sendable {
        private let stream: TokenStreamForChat
        private var tokenBuffer: [Int] = []

        init(stream: TokenStreamForChat) {
            self.stream = stream
        }

        public func next() async throws -> String? {
            while true {
                let tokenID = try await stream.nextTokenID()
                guard let tokenID else {
                    // Stream ended - decode any remaining tokens
                    if !tokenBuffer.isEmpty {
                        defer { tokenBuffer.removeAll() }
                        let finalText = try stream.model.tokenizer.decode(tokenIds: tokenBuffer)
                        return finalText
                    }
                    return nil
                }

                stream.model.timer.clockExtToken()
                tokenBuffer.append(tokenID)

                // Try to decode accumulated tokens
                let decodedText = try stream.model.tokenizer.decode(tokenIds: tokenBuffer)

                // Check if we have valid text without replacement characters
                if !decodedText.contains("\u{FFFD}") {
                    // We have valid complete text, return it and clear buffer
                    tokenBuffer.removeAll()
                    return decodedText
                }

                // If we have replacement characters, check if we can extract valid prefix
                if decodedText.contains("\u{FFFD}") {
                    let validPart = extractValidPrefix(from: decodedText)
                    // Find how many tokens we need to keep for the incomplete part
                    let incompleteTokens = findTokensForIncompletePart(validPart: validPart, fullText: decodedText)
                    tokenBuffer = Array(tokenBuffer.suffix(incompleteTokens))
                    return validPart

                }

                // Continue accumulating if we don't have valid output yet
            }
        }

        private func extractValidPrefix(from text: String) -> String {
            if let replacementRange = text.range(of: "\u{FFFD}") {
                return String(text[..<replacementRange.lowerBound])
            }
            return text
        }

        private func findTokensForIncompletePart(validPart: String, fullText: String) -> Int {
            // Estimate how many tokens might be needed for the incomplete part
            // This is a heuristic - keep the last 1-2 tokens that might form the incomplete sequence
            let remainingText = String(fullText.dropFirst(validPart.count))
            return remainingText.contains("\u{FFFD}") ? Swift.min(2, tokenBuffer.count) : 0
        }

    }
}


/// The request type behind `VSLanguageModel.respond`: holds the tokenised conversation and
/// appends generated tokens to its last (assistant) message.
@available(macOS 15.0, iOS 18.0, *)
public class TokenStreamForChat: TokenStream, @unchecked Sendable {
    var tokenizedMessages: VSTokenizedMessages
    override var lastTokenTen: MLTensor {
        MLTensor(shape:[1, 1], scalars: [Int32(tokenizedMessages.messages.last!.content.last!)])
    }

    override var currentLength: Int {
        tokenizedMessages.tokenCount()
    }

    /// Starts the prefill pass immediately (unless this is a warm-up stream).
    init(model: VSLanguageModel, tokenizedMessages: VSTokenizedMessages, config: VSResponseConfig) {
        self.tokenizedMessages = tokenizedMessages
        super.init(model: model, config: config)
        prefillLength = tokenizedMessages.tokenCount()
        guard !config.isFaske else { return }
        predictionTask = Task { try await singlePrediction() }
    }

    override func prefillPrepareTokenIds() async throws -> [Int] {
        let chatTemplateConfig = VSChatTemplateConfig(enableThinking: config.enableThinking)
        let tokenIds = model.tokenizer.applyChatTemplate(messages: tokenizedMessages, config: chatTemplateConfig)
        logger.debug("tokenIDs \(tokenIds)")
        return tokenIds
    }

    override func appendToGeneration(_ predictedTokenId: Int) {
        super.appendToGeneration(predictedTokenId)
        tokenizedMessages.messages[tokenizedMessages.messages.count - 1].content.append(predictedTokenId)
    }

}

/// The request type behind `VSHelperLM.generate`: a plain token-ID sequence.
@available(macOS 15.0, iOS 18.0, *)
public class TokenStreamForTokenIds: TokenStream, @unchecked Sendable {
    var tokenIds: [Int]
    override var lastTokenTen: MLTensor {
        return MLTensor(shape:[1, 1], scalars: [Int32(tokenIds.last!)])
    }
    override var currentLength: Int {
        tokenIds.count
    }

    init(model: VSHelperLM, tokenIds: [Int], config: VSResponseConfig) {
        self.tokenIds = tokenIds
        super.init(model: model, config: config)
        prefillLength = tokenIds.count
        guard !config.isFaske else { return }
        predictionTask = Task { try await singlePrediction() }
    }

    override func prefillPrepareTokenIds() async throws -> [Int] {
        return tokenIds
    }

    override func appendToGeneration(_ predictedTokenId: Int) {
        super.appendToGeneration(predictedTokenId)
        tokenIds.append(predictedTokenId)
    }

}


/// Streams raw token IDs.
@available(macOS 15.0, iOS 18.0, *)
extension TokenStreamForTokenIds: AsyncSequence {
    public typealias Element = Int

    public func makeAsyncIterator() -> TokenIterator {
        isCancelled = false
        return TokenIterator(stream: self)
    }

    public class TokenIterator: AsyncIteratorProtocol, @unchecked Sendable {
        private let stream: TokenStreamForTokenIds

        init(stream: TokenStreamForTokenIds) {
            self.stream = stream
        }

        public func next() async throws -> Int? {
            let tokenID = try await stream.nextTokenID()
            guard let tokenID else {
                return nil
            }
            stream.model.timer.clockExtToken()
            return tokenID
        }
    }
}
