// Copyright 2025-2026 VoilaTech K.K.
// SPDX-License-Identifier: Apache-2.0
//
//  ReadmeExampleTests.swift
//  VectorSpaceTests
//
//  Compile-time check of the usage example in runtime/README.md. This file imports the
//  package WITHOUT `@testable`, so it only compiles if the example sticks to the public API.
//  The function is never called (it needs a converted model directory).
//

import Foundation
import VectorSpace

/// Keep in sync with the "Usage" section of runtime/README.md.
func readmeUsageExample(modelDirectory: URL) async throws {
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
}

/// Keep in sync with the "Sampling" section of runtime/README.md.
func readmeSamplingExample() -> VSResponseConfig {
    var config = VSResponseConfig()
    config.samplingStrategy = VSSamplingStrategy(type: .sample, temperature: 0.7, topK: 40, topP: 0.9)
    return config
}
