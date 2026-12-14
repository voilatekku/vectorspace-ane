// Copyright 2025-2026 VoilaTech K.K.
// SPDX-License-Identifier: Apache-2.0
//
//  VSMessage.swift
//  VectorSpace
//
//  Chat messages (text) and their tokenised form, plus the token accounting used for
//  context-bucket selection and prompt truncation.
//

import Foundation

public enum VSMessageRole: String, Sendable {
    case system
    case user
    case assistant
//    case unmanaged
}

private protocol VSMessageBase: Sendable {
    var role: VSMessageRole {get set}
    var eot: Bool {get set}
}

private protocol VSMessages: Sendable {
    associatedtype M: VSMessageBase
    var messages: [M] { get set }
}

/// One chat message as supplied by the application.
public struct VSMessage: VSMessageBase {
    public init(role: VSMessageRole, content: String) {
        self.role = role
        self.content = content
    }

    public var role: VSMessageRole
    public var content: String
    var eot = true
}



/// A message whose `content` has been tokenised (content tokens only, no template tokens).
/// `eot == false` marks the open assistant message that the model is completing.
struct VSTokenizedMessage: VSMessageBase {
    var role: VSMessageRole
    var content: [Int]
    var eot: Bool = true
}

/// A tokenised conversation. `meta` selects the chat template used for token accounting.
struct VSTokenizedMessages: VSMessages, Sendable {
    var messages: [VSTokenizedMessage]
    var meta: VSTokenMeta
}


extension VSMessageRole: Codable {}

extension VSMessage: Codable {
    private enum CodingKeys: String, CodingKey {
        case role, content, eot
    }
    
    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        role = try container.decode(VSMessageRole.self, forKey: .role)
        content = try container.decode(String.self, forKey: .content)
        eot = try container.decodeIfPresent(Bool.self, forKey: .eot) ?? true
    }
    
    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(role, forKey: .role)
        try container.encode(content, forKey: .content)
        try container.encode(eot, forKey: .eot)
    }
}

extension VSTokenizedMessages {
    
    /// Number of tokens message `messageIndex` occupies once the chat template is applied
    /// (content + role header + end-of-turn tokens). Must stay in sync with
    /// `SpecialTokensLlama.applyChatTemplate` / `SpecialTokensQwen3.applyChatTemplate`.
    func tokenCountWithExtras(forMessageIdx messageIndex: Int) -> Int {
        let message = messages[messageIndex]
        var extra: Int = 0
        switch meta.architecture {
        case .llama:
            extra = 4
            switch message.eot {
            case true: extra += 1
            case false: break
            }
        case .qwen3:
            extra = 3 // beginMessage + fromMessage + newLine
            switch message.eot {
            case true:
                extra += 2 // eot + newLine
            case false:
                if message.role == .assistant {
                    let enableThinking = meta.chatTemplateConfig?.enableThinking ?? true
                    if !enableThinking {
                        extra += 4 // beginThink + doubleNewLine + endThink + doubleNewLine
                    }
                }
            }
        }
        
        return message.content.count + extra
    }
    
    /// Length of the templated prompt in tokens (Llama adds one `<|begin_of_text|>`).
    /// This is the number compared against the context buckets.
    func tokenCount() -> Int {
        let initialCount: Int
        switch meta.architecture {
        case .llama:
            initialCount = 1
        case .qwen3:
            initialCount = 0
        }
        return messages.enumerated().reduce(initialCount) { $0 + tokenCountWithExtras(forMessageIdx: $1.offset) }
    }
    
    /// Position of the first template token of message `messageIndex` in the templated sequence.
    /// Note: the offset of 1 (and the `+ 3` in `startOfContentIndex`) follow the Llama layout;
    /// the returned positions are only used to size removed ranges during truncation.
    func startOfMessageIndex(for messageIndex: Int) -> Int {
        // start with 1, because of beginOfText
        return (0..<messageIndex).reduce(1) { (index, msgIdx) in
            index + tokenCountWithExtras(forMessageIdx: msgIdx)
        }
    }
    
    func startOfContentIndex(messageIndex: Int) -> Int {
        let messageIndex = self.startOfMessageIndex(for: messageIndex)
        return messageIndex + 3
    }
}
