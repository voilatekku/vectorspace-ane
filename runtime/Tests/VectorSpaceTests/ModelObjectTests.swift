// Copyright 2025-2026 VoilaTech K.K.
// SPDX-License-Identifier: Apache-2.0
//
//  ModelObjectTests.swift
//  VectorSpaceTests
//
//  Tests of `VSModelMeta` and of everything a `VSLanguageModel` does before its first Core ML
//  prediction: construction, bucket selection + truncation on real tokenised messages, the
//  decoder-swap decision, error propagation from the loader, and the decode-step mask tensor.
//  A loader that provides only the synthetic tokenizer stands in for a model directory.
//

import Foundation
import CoreML
import Testing
@testable import VectorSpace

@Suite("VSModelMeta")
struct ModelMetaTests {

    @Test("Stores the bucket list and starts in the 64-token bucket")
    func basics() {
        var meta = VSModelMeta(contextWindows: [64, 300, 2000], decoderCount: 1, architecture: .qwen3, integratedHead: true)
        #expect(meta.contextWindows == [64, 300, 2000])
        #expect(meta.contextWindowIndex == 0)
        #expect(meta.contextWindow == 64)
        meta.contextWindowIndex = 2
        #expect(meta.contextWindow == 2000)
        #expect(meta.integratedHead)
        #expect(meta.architecture == .qwen3)
    }

    @Test("Defaults: 4 chunks, Qwen3, separate head")
    func defaults() {
        let meta = VSModelMeta(contextWindows: [64])
        #expect(meta.decoderCount == 4)
        #expect(meta.architecture == .qwen3)
        #expect(meta.integratedHead == false)
    }

    @Test("At most three prefill chunks are kept loaded", arguments: [(1, 1), (2, 2), (3, 3), (4, 3), (8, 3)])
    func loadedPrefillMaxCount(decoderCount: Int, expected: Int) {
        #expect(VSModelMeta(contextWindows: [64, 1024], decoderCount: decoderCount).loadedPrefillMaxCount == expected)
    }
}

@Suite("VSLanguageModel before the first prediction")
struct ModelObjectTests {

    private func makeModel(_ architecture: VSSupportedModel = .qwen3, windows: [Int] = [64, 300, 2000]) async throws -> VSLanguageModel {
        let meta = VSModelMeta(contextWindows: windows, decoderCount: 1, architecture: architecture, integratedHead: true)
        return try await VSLanguageModel(modelLoader: TokenizerOnlyModelLoader(architecture: architecture), meta: meta)
    }

    private func qwenPrompt(userTokens: Int, system: [Int]? = nil) -> VSTokenizedMessages {
        var messages: [VSTokenizedMessage] = []
        if let system { messages.append(.init(role: .system, content: system)) }
        messages.append(.init(role: .user, content: Array(1...userTokens)))
        messages.append(.init(role: .assistant, content: [], eot: false))
        return VSTokenizedMessages(messages: messages, meta: .init(architecture: .qwen3, chatTemplateConfig: .init(enableThinking: true)))
    }

    @Test("Construction loads the tokenizer only")
    func construction() async throws {
        let model = try await makeModel()
        #expect(model.compiledState == .none)
        #expect(model.meta.contextWindow == 64)
        #expect(model.subModels.isEmpty)
        #expect(model.timer.prefillLoadSeconds >= 0)
        #expect(model.speculatorModel == nil)
    }

    @Test("Bucket selection on tokenised messages: 63 tokens stay in the 64 bucket, 64 tokens move up")
    func bucketSelection() async throws {
        let model = try await makeModel()
        // Qwen3 overhead: user 3 + 2, open assistant 3  ->  prompt length = userTokens + 8.
        let fits = qwenPrompt(userTokens: 55)
        #expect(fits.tokenCount() == 63)
        _ = model.shortenPrefillMessages(fits)
        #expect(model.meta.contextWindowIndex == 0)

        let full = qwenPrompt(userTokens: 56)
        #expect(full.tokenCount() == 64)
        let unchanged = model.shortenPrefillMessages(full)
        #expect(model.meta.contextWindowIndex == 1)
        #expect(model.meta.contextWindow == 300)
        #expect(unchanged.tokenCount() == 64, "no truncation when a larger bucket exists")

        _ = model.shortenPrefillMessages(qwenPrompt(userTokens: 1000))
        #expect(model.meta.contextWindow == 2000)

        // The selection is recomputed for every request (it can go back down).
        _ = model.shortenPrefillMessages(fits)
        #expect(model.meta.contextWindow == 64)
    }

    @Test("A prompt larger than the largest bucket is truncated from the front, keeping the system message")
    func truncationToLargestBucket() async throws {
        let model = try await makeModel()
        let prompt = qwenPrompt(userTokens: 3000, system: [9001, 9002])
        #expect(prompt.tokenCount() == 3000 + 8 + 7)
        let shortened = model.shortenPrefillMessages(prompt)
        #expect(model.meta.contextWindow == 2000)
        #expect(shortened.tokenCount() == 2000)
        #expect(shortened.messages[0].content == [9001, 9002])
        // The newest user tokens survive.
        let user = shortened.messages[1].content
        #expect(user.count == 3000 - 1015)
        #expect(user.last == 3000 && user.first == 1016)
        #expect(shortened.messages.last?.role == .assistant)
    }

    @Test("respond(): a prompt beyond the 64 bucket needs compiled prefill decoders")
    func prefillNotCompiled() async throws {
        let model = try await makeModel()
        model.compiledState = .extOnly                       // as after loadModel() without compilePrefills()
        let longText = Array(repeating: "hello world", count: 60).joined(separator: " ")
        await #expect(throws: VSError.self) {
            _ = try await model.respond(toMessages: [VSMessage(role: .user, content: longText)])
        }
        do {
            _ = try await model.respond(toMessages: [VSMessage(role: .user, content: longText)])
            Issue.record("respond should have thrown")
        } catch VSError.prefillNotCompiled {
            // expected
        } catch {
            Issue.record("unexpected error \(error)")
        }
        #expect(model.meta.contextWindow == 300, "bucket selection ran before the error")
    }

    @Test("respond(): the decoder swap asks the loader for the prefill decoders")
    func decoderSwapLoadsPrefill() async throws {
        let model = try await makeModel()
        model.compiledState = .all
        let longText = Array(repeating: "hello world", count: 60).joined(separator: " ")
        await #expect(throws: NoModelsAvailable.self) {
            _ = try await model.respond(toMessages: [VSMessage(role: .user, content: longText)])
        }
    }

    @Test("loadModel() and compilePrefills() surface loader errors through their progress streams")
    func loaderErrors() async throws {
        let model = try await makeModel()
        await #expect(throws: NoModelsAvailable.self) {
            for try await _ in model.loadModel() {}
        }
        #expect(model.compiledState == .none)
        await #expect(throws: NoModelsAvailable.self) {
            for try await _ in model.compilePrefills() {}
        }
        #expect(model.compiledState == .none)
    }

    @Test("Decode-step mask tensor has shape [1, 1, 1, bucket]")
    func extMaskTensor() async throws {
        let model = try await makeModel()
        let mask = await model.generateExtMask(seqLen: 64, currentPos: 5)
        #expect(mask.shape == [1, 1, 1, 64])
        let values = await mask.shapedArray(of: Float16.self).scalars
        #expect(Array(values) == PipelineHelpers.extMaskScalars(seqLen: 64, currentPos: 5))
        #expect(values.filter { $0 == 0 }.count == 6)
    }
}
