// Copyright 2025-2026 VoilaTech K.K.
// SPDX-License-Identifier: Apache-2.0
//
//  ModelIntegrationTests.swift
//  VectorSpaceTests
//
//  End-to-end tests against a CONVERTED MODEL DIRECTORY. They are opt-in: without the
//  environment variables below every test in this file is reported as skipped, with the
//  reason. No model files are stored in the repository.
//
//      VECTORSPACE_MODEL_DIR         converted model directory (required)
//      VECTORSPACE_CONTEXT_WINDOWS   e.g. "64,300,2000"   (default)
//      VECTORSPACE_DECODER_COUNT     number of decoder chunks (default 1)
//      VECTORSPACE_ARCHITECTURE      qwen3 (default) | llama
//      VECTORSPACE_INTEGRATED_HEAD   1 (default) | 0
//      VECTORSPACE_COMPILE_PREFILLS  1 to also run the tests that need the prefill decoders
//      VECTORSPACE_LOGITS_DUMP       optional file path; the prefill logits of one request are
//                                    written there as JSON for comparison with a reference
//
//  The values must describe the directory (they become the `VSModelMeta`).
//  These are functional checks only (does it load, does greedy decoding repeat itself, does
//  the bucket logic do what the documentation says). They assert nothing about speed.
//

import Foundation
import CoreML
import Testing
@testable import VectorSpace

/// Collects a chat stream into token-piece strings. Reaching `maxNewTokens` ends a stream
/// with `VSError.predictionMaxLengthExceeded`; that is treated as a normal end here.
private func collect(_ stream: TokenStreamForChat) async throws -> [String] {
    var pieces: [String] = []
    do {
        for try await piece in stream {
            pieces.append(piece)
        }
    } catch VSError.predictionMaxLengthExceeded {
        // normal termination for a length-limited request
    }
    return pieces
}

private func loadedModel() async throws -> VSLanguageModel {
    let model = try await VSLanguageModel.fromDirectory(TestEnvironment.modelDirectory!, meta: TestEnvironment.modelMeta)
    var last = -1.0
    for try await progress in model.loadModel() {
        #expect(progress >= last, "progress is monotone")
        last = progress
    }
    #expect(last == 1.0)
    return model
}

@Suite("Model integration (opt-in, needs VECTORSPACE_MODEL_DIR)", .serialized)
struct ModelIntegrationTests {

    @Test("loadModel(): compile-by-load, load, warm-up; then a greedy reply in the 64-token bucket",
          .enabled(if: TestEnvironment.modelDirectory != nil, TestEnvironment.modelSkipMessage))
    func shortPromptGreedy() async throws {
        let model = try await loadedModel()
        #expect(model.compiledState == .extOnly)
        #expect(model.subModels["emb"] != nil)
        #expect(model.subModels["decoderExt0"] != nil)
        #expect(model.subModels["decoderPrefill0"] == nil, "prefill decoders are not loaded by loadModel()")

        var config = VSResponseConfig()
        config.maxNewTokens = 16
        config.enableThinking = false

        let messages = [VSMessage(role: .user, content: "Tell me a joke.")]
        let first = try await collect(try await model.respond(toMessages: messages, config: config))
        #expect(model.meta.contextWindow == 64)
        #expect(!first.isEmpty)
        #expect(model.timer.secondsToSecondToken != nil)

        // Greedy decoding is deterministic, and nothing is carried over between requests.
        let second = try await collect(try await model.respond(toMessages: messages, config: config))
        #expect(first == second)
    }

    @Test("Bucket hop: a reply that outgrows the 64-token bucket continues in the next bucket",
          .enabled(if: TestEnvironment.modelDirectory != nil && TestEnvironment.contextWindows.count > 1, TestEnvironment.modelSkipMessage))
    func bucketHop() async throws {
        let model = try await loadedModel()
        var config = VSResponseConfig()
        config.maxNewTokens = 80          // more than fits into the 64 bucket together with the prompt
        config.enableThinking = false
        let stream = try await model.respond(toMessages: [VSMessage(role: .user, content: "Count from 1 to 100, one number per line.")], config: config)
        #expect(model.meta.contextWindowIndex == 0, "the prompt itself fits the 64 bucket")
        _ = try await collect(stream)
        if stream.generatedTokens.count >= 80 {
            // The sequence passed 64 tokens without the prefill decoders: the ext decoders
            // serve every bucket, and the hop needs no re-prefill.
            #expect(model.meta.contextWindowIndex == 1)
            #expect(model.subModels["decoderPrefill0"] == nil)
        }
    }

    @Test("slidingContextWindow = false stops at the end of the current bucket",
          .enabled(if: TestEnvironment.modelDirectory != nil, TestEnvironment.modelSkipMessage))
    func noBucketHop() async throws {
        let model = try await loadedModel()
        var config = VSResponseConfig()
        config.slidingContextWindow = false
        config.enableThinking = false
        let stream = try await model.respond(toMessages: [VSMessage(role: .user, content: "Count from 1 to 100, one number per line.")], config: config)
        do {
            for try await _ in stream {}
        } catch VSError.predictionMaxSequenceLengthExceeded {
            #expect(stream.currentLength == 64)
        }
        #expect(model.meta.contextWindowIndex == 0)
        #expect(stream.currentLength <= 64)
    }

    @Test("A prompt beyond 64 tokens throws prefillNotCompiled until compilePrefills() has run",
          .enabled(if: TestEnvironment.modelDirectory != nil && TestEnvironment.contextWindows.count > 1, TestEnvironment.modelSkipMessage))
    func prefillRequired() async throws {
        let model = try await loadedModel()
        let messages = try JSONDecoder().decode([VSMessage].self, from: Data(contentsOf: Fixtures.resource("test_messages.json")))
            + [VSMessage(role: .assistant, content: String(repeating: "Red and green light together look yellow. ", count: 12))]
        await #expect(throws: VSError.self) {
            _ = try await model.respond(toMessages: messages)
        }
    }

    @Test("Prefill path: a long prompt uses a larger bucket, the prefill decoders, and the prefill→ext handover",
          .enabled(if: TestEnvironment.modelDirectory != nil && TestEnvironment.compilePrefills && TestEnvironment.contextWindows.count > 1, TestEnvironment.prefillSkipMessage))
    func longPromptGreedy() async throws {
        let model = try await loadedModel()
        for try await _ in model.compilePrefills() {}
        #expect(model.compiledState == .all)

        var messages = try JSONDecoder().decode([VSMessage].self, from: Data(contentsOf: Fixtures.resource("test_messages.json")))
        messages[1].content += " " + String(repeating: "Please keep the answer short and factual. ", count: 12)

        var config = VSResponseConfig()
        config.maxNewTokens = 16
        config.enableThinking = false
        if let dump = ProcessInfo.processInfo.environment["VECTORSPACE_LOGITS_DUMP"], !dump.isEmpty {
            let url = URL(fileURLWithPath: dump)
            config.logitHandler = { logits, promptLength in
                await LogitsDump.write(logits, promptLength: promptLength, to: url)
            }
        }

        let first = try await collect(try await model.respond(toMessages: messages, config: config))
        #expect(model.meta.contextWindow > 64)
        #expect(!first.isEmpty)
        // After the prefill pass the ext decoders are back and the prefill decoders are released.
        #expect(model.subModels["decoderExt0"] != nil)
        #expect(model.subModels["decoderPrefill0"] == nil)

        let second = try await collect(try await model.respond(toMessages: messages, config: config))
        #expect(first == second)
    }

    @Test("EXPERIMENTAL OuteTTS path: text to a WAV file",
          .enabled(if: TestEnvironment.outeTtsModelDirectory != nil && TestEnvironment.outeTtsSpeakerJSON != nil, TestEnvironment.outeTtsSkipMessage))
    func outeTtsEndToEnd() async throws {
        let output = FileManager.default.temporaryDirectory.appendingPathComponent("vectorspace-outetts-\(UUID().uuidString).wav")
        defer { try? FileManager.default.removeItem(at: output) }
        let tts = try await OuteTts(modelPath: TestEnvironment.outeTtsModelDirectory!, speakerDictPath: TestEnvironment.outeTtsSpeakerJSON!)
        _ = try await tts.generateAudio(for: "Hello! This is a short test sentence.", outputURL: output)
        let size = try FileManager.default.attributesOfItem(atPath: output.path)[.size] as? Int ?? 0
        #expect(size > 44, "a WAV file with audio data was written")
    }
}

/// Writes prefill logits as JSON (`{"shape": [...], "data": [...], "dtype": "float16"}`) so
/// that they can be compared with a PyTorch reference of the same prompt.
enum LogitsDump {
    struct Payload: Codable {
        let shape: [Int]
        let data: [Float]
        let dtype: String
    }

    static func write(_ logits: MLTensor, promptLength: Int, to url: URL) async {
        // Keep only the real prompt positions: [1, promptLength, vocab].
        let sliced = logits[0..<1, 0..<promptLength]
        let array = await sliced.shapedArray(of: Float16.self)
        let payload = Payload(shape: sliced.shape, data: array.scalars.map { Float($0) }, dtype: "float16")
        if let data = try? JSONEncoder().encode(payload) {
            try? data.write(to: url)
        }
    }
}
