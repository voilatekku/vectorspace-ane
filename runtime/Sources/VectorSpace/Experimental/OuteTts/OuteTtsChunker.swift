// Copyright 2025-2026 VoilaTech K.K.
// SPDX-License-Identifier: Apache-2.0
//
//  OuteTtsChunker.swift
//  VectorSpace
//
//  EXPERIMENTAL - NOT PART OF THE PUBLIC API, NOT USED BY THE LLM RUNTIME.
//
//  Splits input text into short chunks (5 to 10 words by default) that are synthesised
//  one after another.
//
//  Status: the code compiles and its pure-logic parts are unit-tested, but the end-to-end
//  text-to-speech path has no recorded output, timing or quality measurement, and no voice
//  profile ("speaker dictionary") ships with this repository. See runtime/README.md.
//

import Foundation
import NaturalLanguage

final class OuteTtsChunker {
    private struct SentenceInfo {
        let text: String
        let tokens: [String]
        let isCJK: Bool
    }
    
    private struct ChunkInfo {
        let text: String
        let tokenCount: Int
    }
    
    private let minWords: Int
    private let maxWords: Int
    private let sentenceRegex = try! NSRegularExpression(pattern: "([.!?。！？︕︖]+)")
    
    init(minWords: Int = 5, maxWords: Int = 10) {
        self.minWords = minWords
        self.maxWords = maxWords
    }
    
    func chunkText(_ text: String) -> [String] {
        let normalized = normalizeText(text)
        guard !normalized.isEmpty else { return [] }
        let sentences = splitIntoSentences(normalized)
        guard !sentences.isEmpty else { return [] }
        
        var chunks: [ChunkInfo] = []
        var currentSentences: [SentenceInfo] = []
        var currentCount = 0
        
        for sentence in sentences {
            let info = tokenizeSentence(sentence)
            let tokenCount = info.tokens.count
            if tokenCount == 0 {
                continue
            }
            
            if tokenCount > maxWords {
                if !currentSentences.isEmpty {
                    let chunkText = joinSentences(currentSentences)
                    chunks.append(.init(text: chunkText, tokenCount: currentCount))
                    currentSentences.removeAll()
                    currentCount = 0
                }
                
                let parts = splitLongSentence(tokens: info.tokens, isCJK: info.isCJK)
                chunks.append(contentsOf: parts)
                continue
            }
            
            if currentCount + tokenCount > maxWords && !currentSentences.isEmpty {
                let chunkText = joinSentences(currentSentences)
                chunks.append(.init(text: chunkText, tokenCount: currentCount))
                currentSentences.removeAll()
                currentCount = 0
            }
            
            currentSentences.append(info)
            currentCount += tokenCount
        }
        
        if !currentSentences.isEmpty {
            let chunkText = joinSentences(currentSentences)
            chunks.append(.init(text: chunkText, tokenCount: currentCount))
        }
        
        return mergeTrailingShortChunk(chunks).map { $0.text }
    }
    
    private func normalizeText(_ text: String) -> String {
        let normalized = text.precomposedStringWithCompatibilityMapping
        let collapsed = normalized.replacingOccurrences(of: "\\s+", with: " ", options: .regularExpression)
        return collapsed.trimmingCharacters(in: .whitespacesAndNewlines)
    }
    
    private func splitIntoSentences(_ text: String) -> [String] {
        let nsText = text as NSString
        let fullRange = NSRange(location: 0, length: nsText.length)
        var sentences: [String] = []
        var lastIndex = 0
        
        sentenceRegex.enumerateMatches(in: text, range: fullRange) { match, _, _ in
            guard let match = match else { return }
            let endIndex = match.range.location + match.range.length
            let range = NSRange(location: lastIndex, length: endIndex - lastIndex)
            let sentence = nsText.substring(with: range).trimmingCharacters(in: .whitespacesAndNewlines)
            if !sentence.isEmpty {
                sentences.append(sentence)
            }
            lastIndex = endIndex
        }
        
        if lastIndex < nsText.length {
            let trailing = nsText.substring(from: lastIndex).trimmingCharacters(in: .whitespacesAndNewlines)
            if !trailing.isEmpty {
                sentences.append(trailing)
            }
        }
        
        return sentences
    }
    
    private func tokenizeSentence(_ text: String) -> SentenceInfo {
        let isCJK = looksLikeCJK(text)
        let tokens = tokenizeWithNaturalLanguage(text)
        return SentenceInfo(text: text, tokens: tokens, isCJK: isCJK)
    }
    
    private func joinSentences(_ sentences: [SentenceInfo]) -> String {
        var output = ""
        var previousIsCJK: Bool? = nil
        
        for sentence in sentences {
            if output.isEmpty {
                output = sentence.text
            } else {
                let needsSpace = (previousIsCJK == false && sentence.isCJK == false)
                output += needsSpace ? " " + sentence.text : sentence.text
            }
            previousIsCJK = sentence.isCJK
        }
        
        return output
    }
    
    private func splitLongSentence(tokens: [String], isCJK: Bool) -> [ChunkInfo] {
        let joiner = isCJK ? "" : " "
        var parts: [ChunkInfo] = []
        var index = 0
        
        while index < tokens.count {
            let end = min(index + maxWords, tokens.count)
            let slice = tokens[index..<end]
            let text = slice.joined(separator: joiner)
            parts.append(.init(text: text, tokenCount: end - index))
            index = end
        }
        
        return parts
    }
    
    private func mergeTrailingShortChunk(_ chunks: [ChunkInfo]) -> [ChunkInfo] {
        guard chunks.count >= 2 else {
            return chunks
        }
        
        var result = chunks
        let lastIndex = result.count - 1
        let last = result[lastIndex]
        if last.tokenCount >= minWords {
            return result
        }
        
        let prev = result[lastIndex - 1]
        if prev.tokenCount + last.tokenCount > maxWords {
            return result
        }
        
        let joiner = (!looksLikeCJK(prev.text) && !looksLikeCJK(last.text)) ? " " : ""
        let merged = ChunkInfo(text: prev.text + joiner + last.text, tokenCount: prev.tokenCount + last.tokenCount)
        result.removeLast(2)
        result.append(merged)
        return result
    }
    
    private func looksLikeCJK(_ text: String) -> Bool {
        for scalar in text.unicodeScalars {
            switch scalar.value {
            case 0x3040...0x309F, 0x30A0...0x30FF, 0x3400...0x4DBF,
                 0x4E00...0x9FFF, 0xF900...0xFAFF, 0xAC00...0xD7AF:
                return true
            default:
                break
            }
        }
        return false
    }
    
    private func tokenizeCJKFallback(_ text: String) -> [String] {
        let compact = text.replacingOccurrences(of: "\\s+", with: "", options: .regularExpression)
        return compact.map { String($0) }
    }
    
    private func tokenizeWithNaturalLanguage(_ text: String) -> [String] {
        var tokens: [String] = []
        let tokenizer = NLTokenizer(unit: .word)
        tokenizer.string = text
        let range = text.startIndex..<text.endIndex
        tokenizer.enumerateTokens(in: range) { tokenRange, _ in
            let token = String(text[tokenRange])
            if !token.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                tokens.append(token)
            }
            return true
        }
        
        if tokens.isEmpty {
            return tokenizeCJKFallback(text)
        }
        
        return tokens
    }
}
