// Copyright 2025-2026 VoilaTech K.K.
// SPDX-License-Identifier: Apache-2.0
//
//  Tokenizer.swift
//  VectorSpace
//
//  Tokenisation and chat templates.
//
//  All text <-> token-ID conversion is delegated to huggingface/swift-transformers
//  (`AutoTokenizer.from(modelFolder:)`). The chat templates, in contrast, are NOT rendered
//  from the model's Jinja template: they are hard-coded token-ID sequences for the two
//  supported architectures (Llama 3.x and Qwen3), assembled around the already-tokenised
//  message contents. That keeps the per-message token counts exact, which the runtime
//  needs for context-bucket selection and prompt truncation.
//

import Foundation
import CoreML
import os.log
import Tokenizers

/// A token with a fixed ID (a special token, or an ordinary token whose ID is known a priori,
/// such as the role names and the newline tokens used by the chat templates).
struct AddedToken: Identifiable, Codable {
    let id: Int
    let content: String
}

/// Architectures for which a hard-coded chat template exists.
public enum VSSupportedModel: String, Sendable {
    case llama
    case qwen3
}

public struct VSTokenMeta: Sendable {
    public let architecture: VSSupportedModel
    public let chatTemplateConfig: VSChatTemplateConfig?

    public init(architecture: VSSupportedModel, chatTemplateConfig: VSChatTemplateConfig? = nil) {
        self.architecture = architecture
        self.chatTemplateConfig = chatTemplateConfig
    }
}

/// The special tokens and the chat template of one architecture.
protocol SpecialTokens {
    /// End-of-turn token; generation stops when the model emits it.
    var eot: AddedToken { get }

    var systemRole: AddedToken { get }
    var userRole: AddedToken { get }
    var assistantRole: AddedToken { get }

    /// Flattens tokenised messages into the model's input-ID sequence.
    func applyChatTemplate(messages: VSTokenizedMessages, config: VSChatTemplateConfig) -> [Int]
    /// Appends the (empty, open) assistant message that the model is asked to complete.
    func addGenerationPrompt(to messages: VSTokenizedMessages) -> VSTokenizedMessages
}

extension SpecialTokens {
    func fromMessage(_ role: VSMessageRole) -> AddedToken {
        switch role {
        case .system:
            return systemRole
        case .user:
            return userRole
        case .assistant:
            return assistantRole
        }
    }
}

/// Llama 3.x chat template:
/// `<|begin_of_text|>` then, per message,
/// `<|start_header_id|>{role}<|end_header_id|>\n\n{content}[<|eot_id|>]`.
struct SpecialTokensLlama: SpecialTokens {
    let beginOfText = AddedToken(id: 128000, content: "")
    let endOfText = AddedToken(id: 128001, content: "")
    let startHead = AddedToken(id: 128006, content: "")
    let endHead = AddedToken(id: 128007, content: "")
    let doubleNewLine = AddedToken(id: 271, content: "\n\n")
    let eot = AddedToken(id: 128009, content: "")

    let systemRole = AddedToken(id: 9125, content: "system")
    let userRole = AddedToken(id: 882, content: "user")
    let assistantRole = AddedToken(id: 78191, content: "assistant")

    func applyChatTemplate(messages: VSTokenizedMessages, config: VSChatTemplateConfig) -> [Int] {
        // 把一些message分段进行tokenize，返回所有的tokenID。函数内首先根据message加入前后的特殊token，再对一般的字段进行tokenize。
        // (EN) Tokenises the messages segment by segment and returns all token IDs. Inside the
        // function, the special tokens before and after each message are added first, then the
        // ordinary text fields are tokenised. [Editor's note: in the current code the text has
        // already been tokenised by `Tokenizer.tokenizeMessages`; only the IDs are appended here.]
        var tokenIds: [Int] = [self.beginOfText.id]
        for message in messages.messages {
            tokenIds.append(self.startHead.id)
            tokenIds.append(self.fromMessage(message.role).id)
            tokenIds.append(self.endHead.id)
            tokenIds.append(self.doubleNewLine.id)
            tokenIds += message.content
            if message.eot {
                tokenIds.append(self.eot.id)
            }
        }
        return tokenIds
    }

    func addGenerationPrompt(to messages: VSTokenizedMessages) -> VSTokenizedMessages {
        var updatedMessages = messages
        updatedMessages.messages.append(VSTokenizedMessage(
            role: .assistant,
            content: [],
            eot: false
        ))
        return updatedMessages
    }
}

/// Qwen3 (ChatML) chat template:
/// per message `<|im_start|>{role}\n{content}[<|im_end|>\n]`. For the open assistant
/// message, when thinking is disabled, an empty `<think>\n\n</think>\n\n` block is appended so
/// that the model answers directly.
struct SpecialTokensQwen3: SpecialTokens {
    let beginMessage = AddedToken(id: 151644, content: "<|im_start|>")
    let beginThink = AddedToken(id: 151667, content: "<think>")
    let endThink = AddedToken(id: 151668, content: "</think>")
    let newLine = AddedToken(id: 198, content: "\n")
    let doubleNewLine = AddedToken(id: 271, content: "\n\n")
    let eot = AddedToken(id: 151645, content: "<|im_end|>")

    let systemRole = AddedToken(id: 8948, content: "system")
    let userRole = AddedToken(id: 872, content: "user")
    let assistantRole = AddedToken(id: 77091, content: "assistant")

    func applyChatTemplate(messages: VSTokenizedMessages, config: VSChatTemplateConfig = .init()) -> [Int] {
        var tokenIds: [Int] = []
        for message in messages.messages {
            tokenIds.append(beginMessage.id)
            tokenIds.append(fromMessage(message.role).id)
            tokenIds.append(newLine.id)
            tokenIds += message.content
            if message.eot {
                tokenIds.append(eot.id)
                tokenIds.append(newLine.id)
            } else if message.role == .assistant && !config.enableThinking {
                tokenIds.append(beginThink.id)
                tokenIds.append(doubleNewLine.id)
                tokenIds.append(endThink.id)
                tokenIds.append(doubleNewLine.id)
            }
        }
        return tokenIds
    }

    func addGenerationPrompt(to messages: VSTokenizedMessages) -> VSTokenizedMessages {
        var messages = messages
        messages.messages.append(.init(role: .assistant, content: [], eot: false))
        return messages
    }

}

/// Thin wrapper around a swift-transformers tokenizer plus the hard-coded chat template of
/// the model's architecture.
///
/// `folderURL` must be a local directory that contains `tokenizer.json` and
/// `tokenizer_config.json` (copy them from the model's Hugging Face repository next to the
/// `.mlmodelc` bundles; the original converter does not copy them). Nothing is downloaded.
@available(macOS 15.0, iOS 18.0, *)
public class Tokenizer {
    let hfTokenizer: any Tokenizers.Tokenizer
    let modelType: VSSupportedModel
    let specialTokens: SpecialTokens

    public init (folderURL: URL, modelType: VSSupportedModel = .llama) async throws {
        self.modelType = modelType
        switch modelType {
        case .llama:
            self.specialTokens = SpecialTokensLlama()
        case .qwen3:
            self.specialTokens = SpecialTokensQwen3()
        }
        hfTokenizer = try await AutoTokenizer.from(modelFolder: folderURL)
    }

    func applyChatTemplate(messages: VSTokenizedMessages, config: VSChatTemplateConfig = .init()) -> [Int] {
        return specialTokens.applyChatTemplate(messages: messages, config: config)
    }

    func addGenerationPrompt(to messages: VSTokenizedMessages) -> VSTokenizedMessages {
        return specialTokens.addGenerationPrompt(to: messages)
    }

    /// Tokenises the *content* of every message separately (no special tokens); the template
    /// tokens are added later by `applyChatTemplate`.
    func tokenizeMessages(_ messages: [VSMessage], config: VSChatTemplateConfig? = nil) -> VSTokenizedMessages {
        let tokenizedMessages = messages.map {
            VSTokenizedMessage(
                role: $0.role,
                content: tokenize($0.content),
                eot: true
            )
        }
        return VSTokenizedMessages(
            messages: tokenizedMessages,
            meta: VSTokenMeta(architecture: self.modelType, chatTemplateConfig: config)
        )
    }

    /// Truncates a tokenised conversation until its templated length is at most `length` tokens.
    ///
    /// System messages are never touched. Tokens are removed from the *front* of the first
    /// non-system message; if that message is not longer than what still has to be removed,
    /// the whole message (including its template tokens) is dropped and the loop continues
    /// with the next one.
    func shortenPrefillMessages(_ messages: VSTokenizedMessages, to length: Int) -> VSTokenizedMessages {
        func calculateGoal(_ messages: VSTokenizedMessages) -> Int {
            return messages.tokenCount() - length
        }

        var messages = messages
        var goal = calculateGoal(messages)
        guard goal > 0 else { return messages }

        while goal > 0 {
            let result = shortenMessages(messages, goal: goal)
            messages = result.0
            goal -= result.1.count
        }

        return messages
    }

    /// One truncation step; returns the shortened conversation and the range of removed
    /// positions in the templated token sequence.
    func shortenMessages(_ messages: VSTokenizedMessages, goal: Int) -> (VSTokenizedMessages, Range<Int>) {
        var updatedMessages = messages
        let removedIndexes: Range<Int>

        // the first index that is not systemMessage.
        let firstNonSysIndex = updatedMessages.messages.firstIndex { !($0.role == VSMessageRole.system) }
        guard let firstNonSysIndex else { fatalError("At least one non-system message is needed") }
        if updatedMessages.messages[firstNonSysIndex].content.count > goal {
            // remove first items of content
            updatedMessages.messages[firstNonSysIndex].content.removeFirst(goal)
            // removedIndices is startOfContentIndex..<startOfContentIndex+goal
            let startIndex = messages.startOfContentIndex(messageIndex: firstNonSysIndex)
            removedIndexes = startIndex..<startIndex+goal
        } else {
            // remove the entire message
            let removedTokenCount = messages.tokenCountWithExtras(forMessageIdx: firstNonSysIndex)
            updatedMessages.messages.remove(at: firstNonSysIndex)
            let startIndex = messages.startOfMessageIndex(for: firstNonSysIndex)
            removedIndexes = startIndex..<startIndex+removedTokenCount
        }

        return (updatedMessages, removedIndexes)
    }

    public func tokenize(_ input: String) -> [Int] {
        let tokenIds = self.hfTokenizer.encode(text: input)
        return tokenIds
    }

    func decode(tokenIds ids: [Int]) throws -> String {
        return hfTokenizer.decode(tokens: ids)
    }


    public func decode(tokenId id: Int) throws -> String {
        return hfTokenizer.decode(tokens: [id])
    }
}
