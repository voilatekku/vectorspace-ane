// Copyright 2025-2026 VoilaTech K.K.
// SPDX-License-Identifier: Apache-2.0
//
//  ChatTemplateTests.swift
//  VectorSpaceTests
//
//  The hard-coded chat templates, the token accounting that bucket selection relies on, and
//  prompt truncation. Uses the synthetic tokenizer fixture; no network, no models.
//

import Foundation
import Testing
@testable import VectorSpace

private func conversation(_ architecture: VSSupportedModel, enableThinking: Bool? = nil, _ messages: [VSTokenizedMessage]) -> VSTokenizedMessages {
    VSTokenizedMessages(
        messages: messages,
        meta: VSTokenMeta(architecture: architecture, chatTemplateConfig: enableThinking.map { VSChatTemplateConfig(enableThinking: $0) })
    )
}

@Suite("Chat templates")
struct ChatTemplateTests {

    @Test("Llama 3 template")
    func llama() {
        let tokens = SpecialTokensLlama()
        var messages = conversation(.llama, [
            .init(role: .system, content: [1, 2]),
            .init(role: .user, content: [3, 4, 5]),
        ])
        messages = tokens.addGenerationPrompt(to: messages)
        #expect(messages.messages.count == 3)
        #expect(messages.messages.last?.role == .assistant)
        #expect(messages.messages.last?.eot == false)

        let ids = tokens.applyChatTemplate(messages: messages, config: .init())
        #expect(ids == [
            128000,                                   // <|begin_of_text|>
            128006, 9125, 128007, 271, 1, 2, 128009,  // system
            128006, 882, 128007, 271, 3, 4, 5, 128009,// user
            128006, 78191, 128007, 271,               // open assistant header
        ])
        #expect(messages.tokenCount() == ids.count)
        #expect(tokens.eot.id == 128009)
    }

    @Test("Qwen3 template, thinking enabled")
    func qwen3Thinking() {
        let tokens = SpecialTokensQwen3()
        var messages = conversation(.qwen3, enableThinking: true, [
            .init(role: .system, content: [1, 2]),
            .init(role: .user, content: [3, 4, 5]),
        ])
        messages = tokens.addGenerationPrompt(to: messages)
        let ids = tokens.applyChatTemplate(messages: messages, config: .init(enableThinking: true))
        #expect(ids == [
            151644, 8948, 198, 1, 2, 151645, 198,     // <|im_start|>system\n … <|im_end|>\n
            151644, 872, 198, 3, 4, 5, 151645, 198,   // user
            151644, 77091, 198,                       // <|im_start|>assistant\n
        ])
        #expect(messages.tokenCount() == ids.count)
        #expect(tokens.eot.id == 151645)
    }

    @Test("Qwen3 template, thinking disabled appends an empty think block")
    func qwen3NoThinking() {
        let tokens = SpecialTokensQwen3()
        var messages = conversation(.qwen3, enableThinking: false, [
            .init(role: .user, content: [3, 4, 5]),
        ])
        messages = tokens.addGenerationPrompt(to: messages)
        let ids = tokens.applyChatTemplate(messages: messages, config: .init(enableThinking: false))
        #expect(ids == [
            151644, 872, 198, 3, 4, 5, 151645, 198,
            151644, 77091, 198,
            151667, 271, 151668, 271,                 // <think>\n\n</think>\n\n
        ])
        #expect(messages.tokenCount() == ids.count)
    }

    @Test("tokenCount() equals the templated length (the invariant behind bucket selection)")
    func tokenCountMatchesTemplate() {
        var generator = SplitMix64(seed: 77)
        let roles: [VSMessageRole] = [.system, .user, .assistant]
        for architecture in [VSSupportedModel.llama, .qwen3] {
            for enableThinking in [true, false] {
                for _ in 0..<50 {
                    var list: [VSTokenizedMessage] = []
                    for _ in 0..<Int.random(in: 0...6, using: &generator) {
                        let length = Int.random(in: 0...40, using: &generator)
                        list.append(.init(role: roles.randomElement(using: &generator)!, content: Array(repeating: 7, count: length)))
                    }
                    var messages = conversation(architecture, enableThinking: enableThinking, list)
                    let ids: [Int]
                    switch architecture {
                    case .llama:
                        messages = SpecialTokensLlama().addGenerationPrompt(to: messages)
                        ids = SpecialTokensLlama().applyChatTemplate(messages: messages, config: .init(enableThinking: enableThinking))
                    case .qwen3:
                        messages = SpecialTokensQwen3().addGenerationPrompt(to: messages)
                        ids = SpecialTokensQwen3().applyChatTemplate(messages: messages, config: .init(enableThinking: enableThinking))
                    }
                    #expect(messages.tokenCount() == ids.count)
                }
            }
        }
    }
}

@Suite("Tokenizer wrapper (synthetic fixture, offline)")
struct TokenizerWrapperTests {

    @Test("Encode and decode round-trip through swift-transformers")
    func roundTrip() async throws {
        let tokenizer = try await VectorSpace.Tokenizer(folderURL: Fixtures.tinyTokenizerDirectory, modelType: .qwen3)
        // Fixture ids: "<|endoftext|>" = 0, byte b = b + 1, then the merges: "he" = 257,
        // "ll" = 258, "hell" = 259, "hello" = 260, …, "Ġworld" = 265.
        #expect(tokenizer.tokenize("hello world") == [260, 265])
        #expect(tokenizer.tokenize("he hell") == [257, 33, 259])
        #expect(try tokenizer.decode(tokenIds: [260, 265]) == "hello world")
        #expect(try tokenizer.decode(tokenId: 260) == "hello")

        for text in ["hello world", "Numbers 123 and symbols @#$%", "Unicode: 你好 café 🌍", "line one\nline two\ttabbed"] {
            let ids = tokenizer.tokenize(text)
            #expect(try tokenizer.decode(tokenIds: ids) == text)
        }
    }

    @Test("A character split across tokens decodes to U+FFFD until it is complete")
    func partialCharacter() async throws {
        // This is the condition the streaming iterator (`TokenStreamForChat.TokenIterator`)
        // buffers on.
        let tokenizer = try await VectorSpace.Tokenizer(folderURL: Fixtures.tinyTokenizerDirectory, modelType: .qwen3)
        let ids = tokenizer.tokenize("é")            // two UTF-8 bytes, no merge in the fixture
        #expect(ids == [0xC3 + 1, 0xA9 + 1])
        #expect(try tokenizer.decode(tokenIds: [ids[0]]).contains("\u{FFFD}"))
        #expect(try tokenizer.decode(tokenIds: ids) == "é")
    }

    @Test("The architecture selects the special tokens")
    func architectureSelectsTemplate() async throws {
        let llama = try await VectorSpace.Tokenizer(folderURL: Fixtures.tinyTokenizerDirectory, modelType: .llama)
        let qwen = try await VectorSpace.Tokenizer(folderURL: Fixtures.tinyTokenizerDirectory, modelType: .qwen3)
        #expect(llama.specialTokens.eot.id == 128009)
        #expect(qwen.specialTokens.eot.id == 151645)
    }

    @Test("tokenizeMessages tokenises contents only and marks every message as closed")
    func tokenizeMessages() async throws {
        let tokenizer = try await VectorSpace.Tokenizer(folderURL: Fixtures.tinyTokenizerDirectory, modelType: .qwen3)
        let tokenized = tokenizer.tokenizeMessages([
            VSMessage(role: .system, content: "hello"),
            VSMessage(role: .user, content: "hello world"),
        ], config: .init(enableThinking: false))
        #expect(tokenized.messages.map(\.content) == [[260], [260, 265]])
        #expect(tokenized.messages.allSatisfy { $0.eot })
        #expect(tokenized.meta.architecture == .qwen3)
        #expect(tokenized.meta.chatTemplateConfig?.enableThinking == false)

        let withPrompt = tokenizer.addGenerationPrompt(to: tokenized)
        let ids = tokenizer.applyChatTemplate(messages: withPrompt, config: .init(enableThinking: false))
        #expect(ids == [151644, 8948, 198, 260, 151645, 198,
                        151644, 872, 198, 260, 265, 151645, 198,
                        151644, 77091, 198, 151667, 271, 151668, 271])
    }

    @Test("A missing tokenizer folder is reported as an error, not a crash")
    func missingFolder() async {
        let missing = FileManager.default.temporaryDirectory.appendingPathComponent("vectorspace-no-such-dir-\(UUID().uuidString)")
        await #expect(throws: (any Error).self) {
            _ = try await VectorSpace.Tokenizer(folderURL: missing, modelType: .qwen3)
        }
    }
}

@Suite("Prompt truncation")
struct TruncationTests {

    private func makeTokenizer() async throws -> VectorSpace.Tokenizer {
        try await VectorSpace.Tokenizer(folderURL: Fixtures.tinyTokenizerDirectory, modelType: .llama)
    }

    // Llama accounting: 1 (BOS) + per message (content + 4 header tokens + 1 EOT).
    private let base = conversation(.llama, [
        .init(role: .system, content: [1, 2]),                     // 7
        .init(role: .user, content: [3, 4, 5]),                    // 8
        .init(role: .assistant, content: [6, 7, 8, 9, 10, 11]),    // 11
    ])

    @Test("A prompt that fits is returned unchanged")
    func noTruncation() async throws {
        let tokenizer = try await makeTokenizer()
        #expect(base.tokenCount() == 27)
        let result = tokenizer.shortenPrefillMessages(base, to: 27)
        #expect(result.messages.map(\.content) == base.messages.map(\.content))
    }

    @Test("Tokens are removed from the front of the first non-system message")
    func partial() async throws {
        let tokenizer = try await makeTokenizer()
        let result = tokenizer.shortenPrefillMessages(base, to: 25)
        #expect(result.messages.map(\.content) == [[1, 2], [5], [6, 7, 8, 9, 10, 11]])
        #expect(result.tokenCount() == 25)
    }

    @Test("A message that is not longer than the excess is dropped whole; system messages stay")
    func wholeMessage() async throws {
        let tokenizer = try await makeTokenizer()
        // Excess 3 == length of the user message: the whole message (8 tokens) goes.
        let result = tokenizer.shortenPrefillMessages(base, to: 24)
        #expect(result.messages.map(\.role) == [.system, .assistant])
        #expect(result.messages.map(\.content) == [[1, 2], [6, 7, 8, 9, 10, 11]])
        #expect(result.tokenCount() == 19)
    }

    @Test("Truncation continues with the next message until the prompt fits")
    func multipleSteps() async throws {
        let tokenizer = try await makeTokenizer()
        // Excess 12: drop the user message (8), then 4 tokens from the front of the assistant message.
        let result = tokenizer.shortenPrefillMessages(base, to: 15)
        #expect(result.messages.map(\.content) == [[1, 2], [10, 11]])
        #expect(result.tokenCount() == 15)
    }

    @Test("One truncation step reports how many templated positions it removed")
    func singleStepRange() async throws {
        let tokenizer = try await makeTokenizer()
        let (partial, partialRange) = tokenizer.shortenMessages(base, goal: 2)
        #expect(partial.messages[1].content == [5])
        #expect(partialRange.count == 2)

        let (whole, wholeRange) = tokenizer.shortenMessages(base, goal: 3)
        #expect(whole.messages.count == 2)
        #expect(wholeRange.count == 8)
    }
}
