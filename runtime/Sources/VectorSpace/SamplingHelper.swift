// Copyright 2025-2026 VoilaTech K.K.
// SPDX-License-Identifier: Apache-2.0
//
//  SamplingHelper.swift
//  VectorSpace
//
//  Token selection from next-token logits. Everything here runs on the CPU side
//  (`MLTensor` operations plus plain Swift over `Float16` arrays).
//
//  The default strategy is greedy (argmax); all recorded benchmarks used it.
//

import Foundation
import CoreML
import Accelerate
import os

fileprivate let logger = Logger(subsystem: "VectorSpace", category: "SamplingHelper")

/// Which repetition-penalty variant to apply.
public enum VSRepetitionPenaltyType: Sendable {
    /// Penalise every token generated so far in this request.
    case standard
    /// Penalise only tokens among the last 64 generated ones (used by the OuteTTS path).
    case tts
}

public enum VSSamplingType: Sendable {
    /// Deterministic argmax.
    case greedy
    /// Random sampling from the (filtered, renormalised) distribution.
    case sample
}

/// How the next token is chosen. See `SamplingHelper.sample(from:strategy:generatedTokens:)`
/// for the exact order in which the options are applied.
public struct VSSamplingStrategy: Sendable {
    public var type: VSSamplingType = .greedy
    public var temperature: Float?
    public var topK: Int?
    public var topP: Float?
    public var minP: Float?
    public var repetitionPenalty: Float?
    public var repetitionPenaltyType: VSRepetitionPenaltyType = .standard

    public static let greedy = VSSamplingStrategy(type: .greedy)

    public init(type: VSSamplingType, temperature: Float? = nil, topK: Int? = nil, topP: Float? = nil, minP: Float? = nil, repetitionPenalty: Float? = nil, repetitionPenaltyType: VSRepetitionPenaltyType = .standard) {
        self.type = type
        self.temperature = temperature
        self.topK = topK
        self.topP = topP
        self.minP = minP
        self.repetitionPenalty = repetitionPenalty
        self.repetitionPenaltyType = repetitionPenaltyType
    }

    public func validate() -> Bool {
        if let temp = temperature {
            guard temp > 0.0 else { return false }
        }

        if let k = topK {
            guard k >= 1 else { return false }
        }

        if let p = topP {
            guard p > 0.0 && p <= 1.0 else { return false }
        }

        if let minP = minP {
            guard minP > 0.0 && minP <= 1.0 else { return false }
        }

        if let penalty = repetitionPenalty {
            guard penalty > 0.0 else { return false }
        }

        return true
    }

    public var validationDescription: String {
        var issues: [String] = []

        if let temp = temperature, temp <= 0.0 {
            issues.append("Temperature must be > 0")
        }

        if let k = topK, k < 1 {
            issues.append("Top-k must be >= 1")
        }

        if let p = topP, !(p > 0.0 && p <= 1.0) {
            issues.append("Top-p must be between 0 and 1")
        }

        if let minP = minP, !(minP > 0.0 && minP <= 1.0) {
            issues.append("Min-p must be between 0 and 1")
        }

        if let penalty = repetitionPenalty, penalty <= 0.0 {
            issues.append("Repetition penalty must be > 0")
        }

        return issues.isEmpty ? "Configuration is valid" : issues.joined(separator: "; ")
    }
}

/// Implements the sampling strategies.
///
/// All randomness is drawn through `uniform`, a source of uniform variates in `[0, 1]`.
/// It defaults to the system generator; tests inject a seeded or a deterministic sequence.
@available(macOS 15.0, iOS 18.0, *)
public class SamplingHelper: @unchecked Sendable {

    /// Returns one uniform variate in `0...1` per call.
    var uniform: () -> Float

    init(uniform: @escaping () -> Float = { Float.random(in: 0...1) }) {
        self.uniform = uniform
    }

    // MARK: Primitives

    /// Greedy choice: index of the largest logit (`MLTensor.topK(1)`).
    func sampleArgmax(from tensor: MLTensor) async -> Int {
        let (_, indices) = tensor.topK(1)
        let indicesArray = await indices.shapedArray(of: Int32.self)
        let largestInt = Int(indicesArray.scalars[0])
        return Int(largestInt)
    }

    /// Draws index `i` with probability `weights[i] / sum(weights)`.
    ///
    /// This is the weighted pick used by the top-p and min-p samplers: `weights` are the
    /// probabilities of the surviving tokens, so dividing by their sum is exactly the
    /// renormalisation of the truncated distribution.
    ///
    /// Entries with zero weight are never returned. If the weights carry no usable mass
    /// (empty sum, NaN or infinite), index 0 is returned.
    func sampleWeighted(weights: [Float]) -> Int {
        let total = weights.reduce(0, +)
        guard total > 0, total.isFinite else { return 0 }
        let threshold = uniform() * total
        var cumulative: Float = 0.0
        var lastPositive = 0
        for (index, weight) in weights.enumerated() where weight > 0 {
            cumulative += weight
            lastPositive = index
            if threshold < cumulative {
                return index
            }
        }
        // Only reached when `uniform()` returned exactly 1 or through rounding.
        return lastPositive
    }

    /// Categorical draw from a probability tensor (inverse-CDF over all entries).
    func sampleCategorical(from probabilities: MLTensor) async -> Int {
        let probsArray = await probabilities.shapedArray(of: Float16.self)
        let random = uniform()
        var cumulative: Float = 0.0

        for (index, prob) in probsArray.scalars.enumerated() {
            cumulative += Float(prob)
            if random <= cumulative {
                return index
            }
        }

        return probsArray.scalars.count - 1
    }

    // MARK: Temperature

    func sampleTemperature(from logits: MLTensor, temperature: Float) async -> Int {
        return await sampleTemperatureOptimized(from: logits, temperature: temperature)
    }

    /// Temperature-only sampling: softmax of `logits / temperature` as `MLTensor` operations,
    /// then a categorical draw that scans the 1024 most probable tokens first.
    func sampleTemperatureOptimized(from logits: MLTensor, temperature: Float) async -> Int {
        // Use MLTensor operations exclusively - leverages CoreML parallelism
        let invTemp = 1.0 / temperature
        let tempScalar = MLTensor(shape: [1], scalars: [Float16(invTemp)], scalarType: Float16.self)
        let scaledLogits = logits * tempScalar

        // Use MLTensor softmax
        let probabilities = scaledLogits.softmax(alongAxis: -1)

        return await sampleCategoricalMLTensor(from: probabilities)
    }

    private func sampleCategoricalMLTensor(from probabilities: MLTensor) async -> Int {
        let random = uniform()

        // Use topK to get most likely tokens first - avoids full array conversion
        let k = min(1024, Int(probabilities.shape.last!))
        let (topKProbs, topKIndices) = probabilities.topK(k)

        // Get arrays only for the top K tokens
        let probsArray = await topKProbs.shapedArray(of: Float16.self)
        let indicesArray = await topKIndices.shapedArray(of: Int32.self)

        // Sample from top K tokens first (most likely case)
        var cumulative: Float = 0.0
        for (i, prob) in probsArray.scalars.enumerated() {
            cumulative += Float(prob)
            if random <= cumulative {
                return Int(indicesArray.scalars[i])
            }
        }

        // If not found in top K, fall back to full array (rare case)
        let fullArray = await probabilities.shapedArray(of: Float16.self)
        cumulative = 0.0
        for (index, prob) in fullArray.scalars.enumerated() {
            cumulative += Float(prob)
            if random <= cumulative {
                return index
            }
        }

        return fullArray.scalars.count - 1
    }

    // MARK: Top-k

    func sampleTopK(from logits: MLTensor, k: Int) async -> Int {
        let (topKValues, topKIndices) = logits.topK(k)
        let probabilities = topKValues.softmax(alongAxis: -1)
        let sampledIndex = await sampleCategorical(from: probabilities)
        let indicesArray = await topKIndices.shapedArray(of: Int32.self)
        return Int(indicesArray.scalars[sampledIndex])
    }

    // MARK: Top-p (nucleus)

    /// Nucleus sampling: keep the most probable tokens until their cumulative probability
    /// reaches `p` (the token that crosses `p` is included), then draw one of them **in
    /// proportion to its probability** (renormalised over the kept set).
    ///
    /// - Note: Corrected in the public release. The original picked uniformly among the kept
    ///   tokens (see `runtime/CHANGES.md`).
    func sampleTopP(from logits: MLTensor, p: Float) async -> Int {
        let probabilities = logits.softmax(alongAxis: -1)
        let probsArray = await probabilities.shapedArray(of: Float16.self)

        var indexed: [(Float, Int)] = []
        for (index, prob) in probsArray.scalars.enumerated() {
            indexed.append((Float(prob), index))
        }

        indexed.sort { $0.0 > $1.0 }

        var validIndices: [Int] = []
        var validProbs: [Float] = []
        var cumulativeSum: Float = 0.0

        for (prob, index) in indexed {
            if cumulativeSum < p {
                validIndices.append(index)
                validProbs.append(prob)
                cumulativeSum += prob
            } else {
                break
            }
        }

        if validIndices.isEmpty {
            validIndices.append(indexed[0].1)
            validProbs.append(indexed[0].0)
        }

        // Probability-weighted choice among the nucleus (was: uniform choice).
        let chosen = sampleWeighted(weights: validProbs)
        return validIndices[chosen]
    }

    func sampleTemperatureTopK(from logits: MLTensor, temperature: Float, k: Int) async -> Int {
        let tempTensor = MLTensor(shape: [1], scalars: [Float16(temperature)], scalarType: Float16.self)
        let scaledLogits = logits / tempTensor
        return await sampleTopK(from: scaledLogits, k: k)
    }

    func sampleTemperatureTopP(from logits: MLTensor, temperature: Float, p: Float) async -> Int {
        let tempTensor = MLTensor(shape: [1], scalars: [Float16(temperature)], scalarType: Float16.self)
        let scaledLogits = logits / tempTensor
        return await sampleTopP(from: scaledLogits, p: p)
    }

    /// Temperature, then top-k, then nucleus sampling within the top-k set, with a
    /// **probability-weighted** final draw.
    ///
    /// - Note: Corrected in the public release. The original picked uniformly among the kept
    ///   tokens (see `runtime/CHANGES.md`).
    func sampleTemperatureTopKTopP(from logits: MLTensor, temperature: Float, k: Int, p: Float) async -> Int {
        let tempTensor = MLTensor(shape: [1], scalars: [Float16(temperature)], scalarType: Float16.self)
        let scaledLogits = logits / tempTensor
        let (topKValues, topKIndices) = scaledLogits.topK(k)
        let probabilities = topKValues.softmax(alongAxis: -1)

        let probsArray = await probabilities.shapedArray(of: Float16.self)
        let indicesArray = await topKIndices.shapedArray(of: Int32.self)

        var indexed: [(Float, Int)] = []
        for (index, prob) in probsArray.scalars.enumerated() {
            indexed.append((Float(prob), index))
        }

        indexed.sort { $0.0 > $1.0 }

        var validIndices: [Int] = []
        var validProbs: [Float] = []
        var cumulativeSum: Float = 0.0

        for (prob, index) in indexed {
            if cumulativeSum < p {
                validIndices.append(index)
                validProbs.append(prob)
                cumulativeSum += prob
            } else {
                break
            }
        }

        if validIndices.isEmpty {
            validIndices.append(0)
            validProbs.append(1)
        }

        // Probability-weighted choice among the nucleus (was: uniform choice).
        let chosen = sampleWeighted(weights: validProbs)
        return Int(indicesArray.scalars[validIndices[chosen]])
    }

    // MARK: Min-p

    /// Min-p sampling: keep every token whose probability is at least `minP` times the
    /// probability of the most likely token, then draw one of them **in proportion to its
    /// probability** (renormalised over the kept set).
    ///
    /// Entries of `logits` that are `-inf` (e.g. removed by `applyTopPFiltering`) have
    /// probability 0 and are never kept.
    ///
    /// - Note: Corrected in the public release. The original picked uniformly among the kept
    ///   tokens (see `runtime/CHANGES.md`). This is the sampler reached from
    ///   `sample(from:strategy:generatedTokens:)` whenever `minP` is set.
    func sampleMinP(from logits: MLTensor, minP: Float) async -> Int {
        let probabilities = logits.softmax(alongAxis: -1)
        let probsArray = await probabilities.shapedArray(of: Float16.self)

        let maxProb = probsArray.scalars.max() ?? Float16(0.0)
        let threshold = maxProb * Float16(minP)

        var validIndices: [Int] = []
        var validProbs: [Float] = []
        for (index, prob) in probsArray.scalars.enumerated() {
            if prob >= threshold {
                validIndices.append(index)
                validProbs.append(Float(prob))
            }
        }

        if validIndices.isEmpty {
            return await sampleArgmax(from: logits)
        }

        // Probability-weighted choice among the survivors (was: uniform choice).
        let chosen = sampleWeighted(weights: validProbs)
        return validIndices[chosen]
    }

    // MARK: Repetition penalty

    /// Standard repetition penalty over **all** generated tokens: a positive logit is divided
    /// by `penalty`, a non-positive one multiplied by it.
    func applyRepetitionPenalty(to logits: MLTensor, generatedTokens: [Int], penalty: Float) async -> MLTensor {
        let logitsArray = await logits.shapedArray(of: Float16.self)
        var modifiedLogits = logitsArray.scalars

        for tokenId in Set(generatedTokens) {
            if tokenId >= 0 && tokenId < modifiedLogits.count {
                let originalLogit = modifiedLogits[tokenId]
                if originalLogit > 0 {
                    modifiedLogits[tokenId] = originalLogit / Float16(penalty)
                } else {
                    modifiedLogits[tokenId] = originalLogit * Float16(penalty)
                }
            }
        }

        return MLTensor(shape: logitsArray.shape, scalars: modifiedLogits, scalarType: Float16.self)
    }

    /// Repetition penalty restricted to the last 64 generated tokens (the windowed variant
    /// used for OuteTTS audio-code generation).
    func applyRepetitionPenaltyTTS(to logits: MLTensor, generatedTokens: [Int], penalty: Float) async -> MLTensor {
        let penaltyLastN = 64

        // Early exit conditions
        guard penaltyLastN > 0 && penalty != 1.0 else {
            return logits
        }

        guard penalty > 0.0 else {
            return logits
        }

        let logitsArray = await logits.shapedArray(of: Float16.self)
        var modifiedLogits = logitsArray.scalars
        let vocabSize = modifiedLogits.count
        let seqLen = generatedTokens.count

        // Determine the penalty window
        let startIndex = max(0, seqLen - penaltyLastN)
        let windowTokens = Array(generatedTokens[startIndex...])

        // Skip if window is empty
        guard !windowTokens.isEmpty else {
            return logits
        }

        // Find unique tokens within the window
        let tokensInWindow = Set(windowTokens)

        // Apply repetition penalty to the scores
        for tokenId in tokensInWindow {
            guard tokenId >= 0 && tokenId < vocabSize else {
                continue
            }

            let logit = modifiedLogits[tokenId]

            if logit <= 0 {
                modifiedLogits[tokenId] = logit * Float16(penalty)
            } else {
                modifiedLogits[tokenId] = logit / Float16(penalty)
            }
        }

        return MLTensor(shape: logitsArray.shape, scalars: modifiedLogits, scalarType: Float16.self)
    }

    // MARK: Filters

    /// Nucleus *filter*: returns logits in which every token outside the top-p nucleus is set
    /// to `-inf`. The caller samples from the softmax of the result, which renormalises the
    /// kept probabilities.
    func applyTopPFiltering(to logits: MLTensor, p: Float) async -> MLTensor {
        let probabilities = logits.softmax(alongAxis: -1)
        let probsArray = await probabilities.shapedArray(of: Float16.self)

        var indexed: [(Float, Int)] = []
        for (index, prob) in probsArray.scalars.enumerated() {
            indexed.append((Float(prob), index))
        }

        indexed.sort { $0.0 > $1.0 }

        var validIndices = Set<Int>()
        var cumulativeSum: Float = 0.0

        for (prob, index) in indexed {
            if cumulativeSum < p {
                validIndices.insert(index)
                cumulativeSum += prob
            } else {
                break
            }
        }

        if validIndices.isEmpty {
            validIndices.insert(indexed[0].1)
        }

        let logitsArray = await logits.shapedArray(of: Float16.self)
        var filteredLogits = Array(repeating: -Float16.infinity, count: logitsArray.scalars.count)

        for index in validIndices {
            filteredLogits[index] = logitsArray.scalars[index]
        }

        return MLTensor(shape: logitsArray.shape, scalars: filteredLogits, scalarType: Float16.self)
    }

    // MARK: Dispatcher

    /// Chooses the next token.
    ///
    /// Order of operations:
    /// 1. Repetition penalty (if set), `.standard` or `.tts`.
    /// 2. **Temperature only** (no top-k/top-p/min-p): `.sample` → temperature sampling;
    ///    `.greedy` → argmax.
    /// 3. Otherwise: divide by temperature (if set); restrict to top-k (if set); apply the
    ///    top-p filter (if set); then
    ///    - if `minP` is set: min-p sampling over what is left (probability-weighted);
    ///    - else `.sample`: categorical draw from the softmax of what is left;
    ///    - else `.greedy`: argmax.
    ///
    /// With the default strategy (`.greedy`, every option `nil`) this is a plain argmax and
    /// consumes no randomness.
    ///
    /// Quirk kept from the original: when `minP` is set, the result is sampled even if
    /// `type == .greedy`.
    func sample(from logits: MLTensor, strategy: VSSamplingStrategy, generatedTokens: [Int] = []) async -> Int {
        var processedLogits = logits

        if let penalty = strategy.repetitionPenalty {
            switch strategy.repetitionPenaltyType {
            case .standard:
                processedLogits = await applyRepetitionPenalty(to: processedLogits, generatedTokens: generatedTokens, penalty: penalty)
            case .tts:
                processedLogits = await applyRepetitionPenaltyTTS(to: processedLogits, generatedTokens: generatedTokens, penalty: penalty)
            }
        }

        // For temperature-only sampling, use the optimized path
        if let temp = strategy.temperature,
           strategy.topK == nil && strategy.topP == nil && strategy.minP == nil {
            switch strategy.type {
            case .sample:
                return await sampleTemperatureOptimized(from: processedLogits, temperature: temp)
            case .greedy:
                return await sampleArgmax(from: processedLogits)
            }
        }

        if let temp = strategy.temperature {
            let tempTensor = MLTensor(shape: [1], scalars: [Float16(temp)], scalarType: Float16.self)
            processedLogits = processedLogits / tempTensor
        }

        if let k = strategy.topK {
            let (topKValues, topKIndices) = processedLogits.topK(k)
            processedLogits = topKValues

            if let p = strategy.topP {
                processedLogits = await applyTopPFiltering(to: processedLogits, p: p)
            }

            let finalIndex: Int
            if let minP = strategy.minP {
                finalIndex = await sampleMinP(from: processedLogits, minP: minP)
            } else if strategy.type == .sample {
                let probabilities = processedLogits.softmax(alongAxis: -1)
                finalIndex = await sampleCategorical(from: probabilities)
            } else {
                finalIndex = await sampleArgmax(from: processedLogits)
            }

            let indicesArray = await topKIndices.shapedArray(of: Int32.self)
            return Int(indicesArray.scalars[finalIndex])
        }

        if let p = strategy.topP {
            processedLogits = await applyTopPFiltering(to: processedLogits, p: p)
        }

        if let minP = strategy.minP {
            return await sampleMinP(from: processedLogits, minP: minP)
        }

        switch strategy.type {
        case .greedy:
            return await sampleArgmax(from: processedLogits)
        case .sample:
            let probabilities = processedLogits.softmax(alongAxis: -1)
            return await sampleCategorical(from: probabilities)
        }
    }
}
