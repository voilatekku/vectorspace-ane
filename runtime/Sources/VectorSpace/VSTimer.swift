// Copyright 2025-2026 VoilaTech K.K.
// SPDX-License-Identifier: Apache-2.0
//
//  VSTimer.swift
//  VectorSpace
//
//  Wall-clock instrumentation of one model instance.
//

import Foundation

/// Wall-clock timestamps (`CFAbsoluteTimeGetCurrent()`, seconds) recorded by the runtime, and
/// the derived quantities that the author's notes and the demo app report.
///
/// What is actually measured (read this before quoting any number):
///
/// | Property | Definition | Usually reported as |
/// |---|---|---|
/// | `secondsToSecondToken` | time from `respond()`/`generate()` being called until the **first** generated token is handed to the consumer of the stream. Includes tokenisation, any ext→prefill decoder swap, the complete prefill pass and sampling. Despite the name it is a time-to-*first*-token. | "TTFT" |
/// | `tokensPerSecond` | `1 / averageExtSeconds` | "t/s" |
/// | `averageExtSeconds` | mean interval between consecutive token *deliveries* to the consumer. If more than 13 tokens were delivered, the first 10 are dropped, i.e. a steady-state decode rate that excludes prefill and early tokens; with 13 or fewer tokens all intervals are used. | — |
/// | `prefillTokenSeconds` | `respond()` called → prefill pipeline returned its token (before detokenisation/delivery). | — |
/// | `prefillLoadSeconds` | duration of the model object's `init` (tokenizer load only; sub-models are loaded later by `loadModel()`). | — |
/// | `extLoadSeconds` | `endExtLoadTime - prefillTokenTime`; both stamps are taken back to back, so this is ≈ 0 and carries no information. | — |
///
/// Notes:
/// - Token timestamps are taken in the stream iterators when a token is returned by
///   `TokenStream.nextTokenID()`, for **every** token including the first one produced by the
///   prefill pass.
/// - Because the next token is computed one step ahead (see `TokenStream.nextTokenID()`), the
///   delivery intervals equal the per-token compute time only if the consumer is not slower
///   than the model.
/// - `VSLanguageModel` replaces its timer with a fresh instance after every warm-up prediction.
/// - The class is not synchronised; read it after the stream has finished.
public class VSTimer {
    var startPrefillLoadTime: CFAbsoluteTime = 0
    var endPrefillLoadTime: CFAbsoluteTime = 0
    var responseRequestedTime: CFAbsoluteTime = 0
    var prefillTokenTime: CFAbsoluteTime = 0
    var endExtLoadTime: CFAbsoluteTime = 0
    private(set) var extTokenTimes: [CFAbsoluteTime] = []

    public init() {

    }
    /// Duration of the model object's initialiser (tokenizer load). Seconds.
    public var prefillLoadSeconds: Double {
        endPrefillLoadTime-startPrefillLoadTime
    }
    /// ≈ 0 by construction (see the type documentation). Seconds.
    public var extLoadSeconds: Double {
        endExtLoadTime-prefillTokenTime
    }
    /// Request → prefill pipeline produced the first token id. Seconds.
    public var prefillTokenSeconds: Double {
        prefillTokenTime-responseRequestedTime
    }
    /// Time to **first** token (request → first token delivered to the consumer). Seconds.
    /// The name is historical.
    public var secondsToSecondToken: Double? {
        guard let first = extTokenTimes.first else { return nil }
        return first - responseRequestedTime
    }
    /// Mean interval between token deliveries; skips the first 10 tokens when more than 13
    /// were delivered. Seconds per token.
    public var averageExtSeconds: Double? {
        guard extTokenTimes.count > 1 else { return nil }
        if extTokenTimes.count <= 13 {
            // 少于或等于 13 个时，保持原逻辑
            // (EN) With 13 or fewer timestamps, keep the original logic (use all of them).
            guard let last = extTokenTimes.last else { return nil }
            return (last - extTokenTimes.first!) / Double(extTokenTimes.count - 1)
        } else {
            // 多于 13 个时，从第 11 个开始计算
            // (EN) With more than 13 timestamps, start the computation from the 11th.
            let trimmed = Array(extTokenTimes.dropFirst(10))
            guard let last = trimmed.last else { return nil }
            return (last - trimmed.first!) / Double(trimmed.count - 1)
        }
    }

    /// `1 / averageExtSeconds`.
    public var tokensPerSecond: Double? {
        guard let averageExtSeconds = averageExtSeconds else { return nil }
        return 1/averageExtSeconds
    }

    func clockStartPrefillLoad() {
        startPrefillLoadTime = CFAbsoluteTimeGetCurrent()
    }
    func clockEndPrefillLoad() {
        endPrefillLoadTime = CFAbsoluteTimeGetCurrent()
    }
    func clockResponseRequested() {
        responseRequestedTime = CFAbsoluteTimeGetCurrent()
    }
    func clockPrefillToken() {
        prefillTokenTime = CFAbsoluteTimeGetCurrent()
    }
    func clockEndExtLoad() {
        endExtLoadTime = CFAbsoluteTimeGetCurrent()
    }
    /// Records the delivery of one token. The `time` parameter exists for unit tests; the
    /// runtime always uses the default (now).
    func clockExtToken(at time: CFAbsoluteTime = CFAbsoluteTimeGetCurrent()) {
        let currentTime = time
        extTokenTimes.append(currentTime)
    }
}
