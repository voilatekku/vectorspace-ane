// Copyright 2025-2026 VoilaTech K.K.
// SPDX-License-Identifier: Apache-2.0
//
//  Configs.swift
//  VectorSpace
//
//  Per-request configuration (`VSResponseConfig`) and the static description of a
//  converted model directory (`VSModelMeta`).
//

import Foundation
import CoreML


/// Options for one `respond(toMessages:config:)` / `generate(fromTokenIds:config:)` call.
public struct VSResponseConfig: Sendable {
    /// Stop after this many generated tokens (the stream then throws
    /// `VSError.predictionMaxLengthExceeded`). `nil` = no limit other than the context size.
    public var maxNewTokens: Int?
    /// Name kept for API compatibility. **Sliding-window eviction is not implemented.**
    /// - `true` (default): when the sequence fills the current context bucket the stream hops to
    ///   the next larger bucket; when the largest bucket is full it throws
    ///   `VSError.predictionMaxSequenceLengthExceeded`.
    /// - `false`: the stream throws as soon as the *current* bucket is full (no bucket hop).
    public var slidingContextWindow: Bool = true
    /// Qwen3 only: when `false`, an empty `<think></think>` block is appended to the prompt.
    public var enableThinking: Bool = true
    /// Internal flag ("isFake", original spelling kept): marks the warm-up predictions issued by
    /// `VSModel.loadModel()`; such a stream never starts generating on its own.
    var isFaske: Bool = false
    /// Debug hook called once per request with the full prefill logits (`[1, bucket, vocab]`)
    /// and the prompt length, before the last-token logits are gathered and sampled.
    public var logitHandler: (@Sendable (MLTensor, Int) async -> Void)?

    /// Greedy (argmax) by default. All recorded benchmarks were run with the default.
    public var samplingStrategy: VSSamplingStrategy = .greedy

    public init() { }

    public func validate() -> Bool {
        guard samplingStrategy.validate() else {
            return false
        }

        if let maxTokens = maxNewTokens {
            guard maxTokens > 0 else {
                return false
            }
        }

        return true
    }

    public var validationDescription: String {
        var issues: [String] = []

        if !samplingStrategy.validate() {
            issues.append("Sampling strategy: \(samplingStrategy.validationDescription)")
        }

        if let maxTokens = maxNewTokens, maxTokens <= 0 {
            issues.append("Max new tokens must be > 0")
        }

        return issues.isEmpty ? "Configuration is valid" : issues.joined(separator: "; ")
    }
}

public struct VSChatTemplateConfig: Sendable {
    public var enableThinking: Bool = true

    public init() { }

    public init(enableThinking: Bool = true) {
        self.enableThinking = enableThinking
    }
}

/// Static description of a converted model directory. It must match what the converter
/// produced; nothing here is read from disk.
public struct VSModelMeta: Sendable {
    /// Index into `contextWindows` of the bucket currently in use. Set by the runtime
    /// (bucket selection in `VSModel.shortenPrefillMessages`, bucket hop in
    /// `TokenStream.expandExtContextWindow`).
    public var contextWindowIndex: Int
    /// The context-length "buckets" the model was converted with (`ct.EnumeratedShapes`),
    /// in ascending order. **The first entry must be 64**: the 64-token bucket is prefilled by
    /// the ext (decode) models themselves, all larger buckets by the separate prefill models.
    public let contextWindows: [Int]
    /// Number of decoder *chunks* the transformer layers were split into
    /// (`decoderExt0 … decoderExt{decoderCount-1}`, and likewise for the other per-chunk models).
    public let decoderCount: Int
    /// At most this many prefill chunks are kept loaded at once (`min(decoderCount, 3)`).
    public let loadedPrefillMaxCount: Int
    /// Selects the hard-coded chat template and special tokens.
    public let architecture: VSSupportedModel

    /// `true`: the LM head is fused into the last decoder chunk, which outputs
    /// `logits0/logits1/logits2`. `false`: a separate `head.mlmodelc` is fed the last hidden state.
    public let integratedHead: Bool

    /// Length (in tokens) of the bucket currently in use.
    public var contextWindow: Int {
        return contextWindows[contextWindowIndex]
    }

    /// - Parameters:
    ///   - numHiddenLayers: accepted for call-site compatibility; **not stored and not used**.
    ///   - cacheSize: accepted for call-site compatibility; **not stored and not used**.
    /// - Precondition: `contextWindows.first == 64` (otherwise the initialiser traps).
    public init(contextWindows: [Int], decoderCount: Int = 4, numHiddenLayers: Int = 7, cacheSize: Int = 1024, architecture: VSSupportedModel = .qwen3, integratedHead: Bool = false) {
        guard contextWindows.first == 64 else {
            fatalError("64 must always be the first of contextWindows")
        }
        self.contextWindows = contextWindows
        self.contextWindowIndex = 0
        self.decoderCount = decoderCount
        self.architecture = architecture
        self.integratedHead = integratedHead
        loadedPrefillMaxCount = min(decoderCount, 3)
    }
}
