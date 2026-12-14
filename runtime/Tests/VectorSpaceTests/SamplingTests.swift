// Copyright 2025-2026 VoilaTech K.K.
// SPDX-License-Identifier: Apache-2.0
//
//  SamplingTests.swift
//  VectorSpaceTests
//
//  Pure-logic tests of `SamplingHelper` (no converted models needed).
//
//  The central group, "corrected distribution", pins the fix described in runtime/CHANGES.md:
//  top-p and min-p must draw a surviving token in proportion to its (renormalised)
//  probability. The original code drew uniformly among the survivors; every test in that
//  group fails against the original implementation.
//

import Foundation
import CoreML
import Testing
@testable import VectorSpace

// MARK: - Reference implementation (independent of SamplingHelper)

/// Double-precision reference of the sampling pipeline used to compute the expected
/// distributions: temperature -> top-k -> top-p -> min-p -> renormalise.
private enum Reference {
    static func softmax(_ logits: [Double]) -> [Double] {
        let maxLogit = logits.max()!
        let exps = logits.map { $0 == -.infinity ? 0 : Foundation.exp($0 - maxLogit) }
        let sum = exps.reduce(0, +)
        return exps.map { $0 / sum }
    }

    static func normalised(_ weights: [Double]) -> [Double] {
        let sum = weights.reduce(0, +)
        return weights.map { $0 / sum }
    }

    /// Nucleus: most probable tokens while the cumulative probability is still below `p`.
    static func topPMask(_ probabilities: [Double], p: Double) -> [Bool] {
        let order = probabilities.indices.sorted { probabilities[$0] > probabilities[$1] }
        var keep = [Bool](repeating: false, count: probabilities.count)
        var cumulative = 0.0
        for index in order {
            if cumulative < p {
                keep[index] = true
                cumulative += probabilities[index]
            } else {
                break
            }
        }
        return keep
    }

    /// Expected next-token distribution over the full vocabulary.
    static func distribution(probabilities: [Double], temperature: Double? = nil, topK: Int? = nil, topP: Double? = nil, minP: Double? = nil) -> [Double] {
        var logits = probabilities.map { Foundation.log($0) }
        if let temperature {
            logits = logits.map { $0 / temperature }
        }
        if let topK {
            let order = logits.indices.sorted { logits[$0] > logits[$1] }
            let kept = Set(order.prefix(topK))
            logits = logits.indices.map { kept.contains($0) ? logits[$0] : -.infinity }
        }
        if let topP {
            let keep = topPMask(softmax(logits), p: topP)
            logits = logits.indices.map { keep[$0] ? logits[$0] : -.infinity }
        }
        var probs = softmax(logits)
        if let minP {
            let threshold = probs.max()! * minP
            probs = normalised(probs.map { $0 >= threshold ? $0 : 0 })
        }
        return probs
    }
}

private func histogram(vocab: Int, draws: Int, _ draw: () async -> Int) async -> [Int] {
    var counts = [Int](repeating: 0, count: vocab)
    for _ in 0..<draws {
        counts[await draw()] += 1
    }
    return counts
}

private func maxAbsDeviation(observed: [Int], expected: [Double]) -> Double {
    let total = Double(observed.reduce(0, +))
    return zip(observed, expected).map { abs(Double($0) / total - $1) }.max()!
}

// MARK: - Greedy (the default; used for all recorded benchmarks)

@Suite("Greedy decoding is unchanged")
struct GreedySamplingTests {

    @Test("The default configuration is greedy with every sampling option unset")
    func defaultIsGreedy() {
        let strategy = VSResponseConfig().samplingStrategy
        #expect(strategy.type == .greedy)
        #expect(strategy.temperature == nil)
        #expect(strategy.topK == nil)
        #expect(strategy.topP == nil)
        #expect(strategy.minP == nil)
        #expect(strategy.repetitionPenalty == nil)
        #expect(VSSamplingStrategy.greedy.type == .greedy)
    }

    @Test("Greedy returns the argmax and consumes no randomness")
    func greedyIsArgmax() async {
        var generator = SplitMix64(seed: 2025)
        let source = UniformSource(seed: 1)
        let helper = SamplingHelper(source: source)

        for vocab in [3, 17, 1000, 4097] {
            for _ in 0..<5 {
                let logits = (0..<vocab).map { _ in Float.random(in: -20...20, using: &generator) }
                // Reference argmax over the same Float16 values the tensor holds.
                let asFloat16 = logits.map { Float16($0) }
                let expected = asFloat16.indices.max { asFloat16[$0] < asFloat16[$1] }!
                // Make the maximum unique so that the expectation does not depend on tie-breaking.
                var unique = logits
                unique[expected] += 1

                let chosen = await helper.sample(from: logitsTensor(unique), strategy: .greedy)
                #expect(chosen == expected)

                // The history of generated tokens does not matter without a repetition penalty.
                let withHistory = await helper.sample(from: logitsTensor(unique), strategy: .greedy, generatedTokens: [expected, expected, 0, 1])
                #expect(withHistory == expected)
            }
        }
        #expect(source.drawCount == 0, "greedy decoding must not draw random numbers")
    }

    @Test("Greedy is deterministic across repeated calls and helper instances")
    func greedyIsDeterministic() async {
        let logits: [Float] = [0.1, 2.5, -1.0, 2.4, 0.0, -7.5]
        var results = Set<Int>()
        for seed in 0..<20 {
            let helper = SamplingHelper(source: UniformSource(seed: UInt64(seed)))
            results.insert(await helper.sample(from: logitsTensor(logits), strategy: VSSamplingStrategy(type: .greedy)))
        }
        // And with the production random source.
        results.insert(await SamplingHelper().sample(from: logitsTensor(logits), strategy: .greedy))
        #expect(results == [1])
    }

    @Test("Greedy with a temperature, top-k or top-p still returns the argmax")
    func greedyWithFilters() async {
        let source = UniformSource(seed: 3)
        let helper = SamplingHelper(source: source)
        let logits = logitsTensor(probabilities: [0.05, 0.4, 0.2, 0.3, 0.05])

        let strategies: [VSSamplingStrategy] = [
            .init(type: .greedy, temperature: 0.7),
            .init(type: .greedy, topK: 3),
            .init(type: .greedy, topP: 0.8),
            .init(type: .greedy, temperature: 0.7, topK: 3, topP: 0.8),
        ]
        for strategy in strategies {
            let chosen = await helper.sample(from: logits, strategy: strategy)
            #expect(chosen == 1)
        }
        #expect(source.drawCount == 0)
    }

    @Test("Greedy with the standard repetition penalty is the argmax of the penalised logits")
    func greedyWithRepetitionPenalty() async {
        let helper = SamplingHelper(source: UniformSource(seed: 4))
        // Token 1 leads; after dividing its positive logit by 2 token 3 leads.
        let logits = logitsTensor([0.0, 3.0, -1.0, 2.0])
        let strategy = VSSamplingStrategy(type: .greedy, repetitionPenalty: 2.0)
        let withoutHistory = await helper.sample(from: logits, strategy: strategy, generatedTokens: [])
        let withHistory = await helper.sample(from: logits, strategy: strategy, generatedTokens: [1])
        #expect(withoutHistory == 1)
        #expect(withHistory == 3)
    }
}

// MARK: - The corrected distribution (top-p / min-p)

@Suite("Top-p and min-p sample in proportion to probability (corrected)")
struct CorrectedDistributionTests {

    // Vocabulary of 5 tokens, deliberately not sorted by probability.
    static let probabilities: [Double] = [0.05, 0.40, 0.20, 0.30, 0.05]

    @Test("sampleWeighted: stratified draws reproduce the weights exactly")
    func weightedPickDeterministic() {
        let weights: [Float] = [4, 0, 2, 1, 1]
        let draws = 8000
        let helper = SamplingHelper(source: .stratified(count: draws))
        var counts = [Int](repeating: 0, count: weights.count)
        for _ in 0..<draws {
            counts[helper.sampleWeighted(weights: weights)] += 1
        }
        #expect(counts == [4000, 0, 2000, 1000, 1000])
    }

    @Test("sampleWeighted: edge cases")
    func weightedPickEdgeCases() {
        // u == 1 (the closed upper end of the production range) selects the last positive weight.
        #expect(SamplingHelper(source: UniformSource(sequence: [1.0])).sampleWeighted(weights: [1, 2, 0]) == 1)
        // u == 0 never selects a zero-weight entry.
        #expect(SamplingHelper(source: UniformSource(sequence: [0.0])).sampleWeighted(weights: [0, 0, 5]) == 2)
        // No usable mass: falls back to index 0.
        #expect(SamplingHelper(source: UniformSource(sequence: [0.5])).sampleWeighted(weights: [0, 0]) == 0)
        #expect(SamplingHelper(source: UniformSource(sequence: [0.5])).sampleWeighted(weights: [.nan, 1]) == 0)
        // A single survivor is always chosen.
        #expect(SamplingHelper(source: UniformSource(sequence: [0.73])).sampleWeighted(weights: [0.2]) == 0)
    }

    @Test("min-p: deterministic check of the renormalised distribution")
    func minPDeterministic() async {
        // Exactly representable probabilities: survivors of minP = 0.2 are tokens 0, 1, 2
        // (threshold 0.1) with renormalised probabilities 4/7, 2/7, 1/7.
        let probabilities: [Double] = [0.5, 0.25, 0.125, 0.0625, 0.0625]
        let expected = Reference.distribution(probabilities: probabilities, minP: 0.2)
        #expect(abs(expected[0] - 4.0 / 7.0) < 1e-12 && expected[3] == 0 && expected[4] == 0)

        let draws = 7000
        let helper = SamplingHelper(source: .stratified(count: draws))
        let logits = logitsTensor(probabilities: probabilities)
        let counts = await histogram(vocab: 5, draws: draws) { await helper.sampleMinP(from: logits, minP: 0.2) }

        #expect(counts[3] == 0 && counts[4] == 0, "tokens below the min-p threshold must never be drawn")
        #expect(maxAbsDeviation(observed: counts, expected: expected) < 0.002, "counts \(counts)")
        // The original (uniform) behaviour would give roughly 1/3 each.
        #expect(counts[0] > 3 * counts[2])
    }

    @Test("min-p: seeded statistical test")
    func minPStatistical() async {
        let expected = Reference.distribution(probabilities: Self.probabilities, minP: 0.4)
        // threshold = 0.16 -> survivors 1, 2, 3 with 0.4 : 0.2 : 0.3
        #expect(expected.map { $0 > 0 } == [false, true, true, true, false])

        let draws = 8000
        let helper = SamplingHelper(source: UniformSource(seed: 0x5EED))
        let logits = logitsTensor(probabilities: Self.probabilities)
        let counts = await histogram(vocab: 5, draws: draws) { await helper.sampleMinP(from: logits, minP: 0.4) }

        #expect(counts[0] == 0 && counts[4] == 0)
        // 2 degrees of freedom; 20 corresponds to p ≈ 4.5e-5. The seed is fixed, so this is deterministic.
        #expect(chiSquare(observed: counts, expectedProbabilities: expected) < 20, "counts \(counts)")
        // Against the uniform alternative the same statistic must be enormous.
        let uniform: [Double] = [0, 1.0 / 3, 1.0 / 3, 1.0 / 3, 0]
        #expect(chiSquare(observed: counts, expectedProbabilities: uniform) > 300, "counts \(counts)")
    }

    @Test("top-p: deterministic check of the renormalised distribution")
    func topPDeterministic() async {
        // Nucleus for p = 0.8: tokens 1 (0.4), 3 (0.3), 2 (0.2); renormalised 4/9, 3/9, 2/9.
        let expected = Reference.distribution(probabilities: Self.probabilities, topP: 0.8)
        #expect(abs(expected[1] - 4.0 / 9.0) < 1e-12 && abs(expected[2] - 2.0 / 9.0) < 1e-12)

        let draws = 9000
        let helper = SamplingHelper(source: .stratified(count: draws))
        let logits = logitsTensor(probabilities: Self.probabilities)
        let counts = await histogram(vocab: 5, draws: draws) { await helper.sampleTopP(from: logits, p: 0.8) }

        #expect(counts[0] == 0 && counts[4] == 0, "tokens outside the nucleus must never be drawn")
        #expect(maxAbsDeviation(observed: counts, expected: expected) < 0.002, "counts \(counts)")
        #expect(counts[1] > counts[3] && counts[3] > counts[2])
    }

    @Test("top-p: seeded statistical test")
    func topPStatistical() async {
        let expected = Reference.distribution(probabilities: Self.probabilities, topP: 0.8)
        let draws = 8000
        let helper = SamplingHelper(source: UniformSource(seed: 42))
        let logits = logitsTensor(probabilities: Self.probabilities)
        let counts = await histogram(vocab: 5, draws: draws) { await helper.sampleTopP(from: logits, p: 0.8) }

        #expect(chiSquare(observed: counts, expectedProbabilities: expected) < 20, "counts \(counts)")
        let uniform: [Double] = [0, 1.0 / 3, 1.0 / 3, 1.0 / 3, 0]
        #expect(chiSquare(observed: counts, expectedProbabilities: uniform) > 300, "counts \(counts)")
    }

    @Test("temperature + top-p helper applies the temperature before the nucleus")
    func temperatureTopP() async {
        let expected = Reference.distribution(probabilities: Self.probabilities, temperature: 0.5, topP: 0.8)
        let draws = 8000
        let helper = SamplingHelper(source: UniformSource(seed: 7))
        let logits = logitsTensor(probabilities: Self.probabilities)
        let counts = await histogram(vocab: 5, draws: draws) { await helper.sampleTemperatureTopP(from: logits, temperature: 0.5, p: 0.8) }
        let degreesOfFreedomBound = 25.0
        #expect(chiSquare(observed: counts, expectedProbabilities: expected) < degreesOfFreedomBound, "counts \(counts) expected \(expected)")
    }

    @Test("temperature + top-k + top-p helper: probability-weighted, mapped back to vocabulary ids")
    func temperatureTopKTopP() async {
        let expected = Reference.distribution(probabilities: Self.probabilities, temperature: 1.0, topK: 4, topP: 0.8)
        #expect(expected.map { $0 > 0 } == [false, true, true, true, false])

        let draws = 9000
        let helper = SamplingHelper(source: .stratified(count: draws))
        let logits = logitsTensor(probabilities: Self.probabilities)
        let counts = await histogram(vocab: 5, draws: draws) {
            await helper.sampleTemperatureTopKTopP(from: logits, temperature: 1.0, k: 4, p: 0.8)
        }
        #expect(counts[0] == 0 && counts[4] == 0)
        #expect(maxAbsDeviation(observed: counts, expected: expected) < 0.002, "counts \(counts)")
    }

    struct Composite: Sendable, CustomTestStringConvertible {
        var temperature: Float
        var topK: Int
        var topP: Float
        var minP: Float
        var testDescription: String { "T=\(temperature) topK=\(topK) topP=\(topP) minP=\(minP)" }
    }

    @Test("Dispatcher with min-p set (the OuteTTS-style configuration) is probability-weighted",
          arguments: [
            Composite(temperature: 1.0, topK: 4, topP: 0.8, minP: 0.05),
            Composite(temperature: 0.4, topK: 4, topP: 0.9, minP: 0.05),
            Composite(temperature: 1.5, topK: 3, topP: 0.95, minP: 0.3),
          ])
    func dispatcherComposite(_ parameters: Composite) async {
        let (temperature, topK, topP, minP) = (parameters.temperature, parameters.topK, parameters.topP, parameters.minP)
        let expected = Reference.distribution(probabilities: Self.probabilities, temperature: Double(temperature), topK: topK, topP: Double(topP), minP: Double(minP))
        let strategy = VSSamplingStrategy(type: .sample, temperature: temperature, topK: topK, topP: topP, minP: minP)
        #expect(strategy.validate())

        let draws = 8000
        let helper = SamplingHelper(source: UniformSource(seed: 99))
        let logits = logitsTensor(probabilities: Self.probabilities)
        let counts = await histogram(vocab: 5, draws: draws) { await helper.sample(from: logits, strategy: strategy) }

        for (index, probability) in expected.enumerated() where probability == 0 {
            #expect(counts[index] == 0, "token \(index) is filtered out and must never be drawn")
        }
        #expect(chiSquare(observed: counts, expectedProbabilities: expected) < 25, "counts \(counts) expected \(expected)")
    }

    @Test("Dispatcher with only min-p set is probability-weighted")
    func dispatcherMinPOnly() async {
        let expected = Reference.distribution(probabilities: Self.probabilities, minP: 0.4)
        let draws = 8000
        let helper = SamplingHelper(source: UniformSource(seed: 1234))
        let logits = logitsTensor(probabilities: Self.probabilities)
        let strategy = VSSamplingStrategy(type: .sample, minP: 0.4)
        let counts = await histogram(vocab: 5, draws: draws) { await helper.sample(from: logits, strategy: strategy) }
        #expect(chiSquare(observed: counts, expectedProbabilities: expected) < 20, "counts \(counts)")
    }

    @Test("A dominant token is chosen almost always (the uniform bug chose it only 1/n of the time)")
    func dominantToken() async {
        // p = [0.97, 0.01, 0.01, 0.01]; min-p 0.005 keeps all four tokens.
        let probabilities: [Double] = [0.97, 0.01, 0.01, 0.01]
        let draws = 2000
        let helper = SamplingHelper(source: UniformSource(seed: 5))
        let logits = logitsTensor(probabilities: probabilities)
        let counts = await histogram(vocab: 4, draws: draws) { await helper.sampleMinP(from: logits, minP: 0.005) }
        #expect(Double(counts[0]) / Double(draws) > 0.94, "counts \(counts)")
    }
}

// MARK: - Behaviour that was already correct and must stay as it is

@Suite("Other sampling paths (unchanged behaviour)")
struct OtherSamplingTests {

    @Test("Temperature-only sampling follows softmax(logits / T)")
    func temperatureOnly() async {
        // The temperature-only fast path asks MLTensor for the top 1024 entries, and
        // `MLTensor.topK(k)` traps unless k is smaller than the vocabulary, so this test uses a
        // realistic vocabulary size: five tokens carry the mass, the rest are negligible.
        let vocab = 2000
        let head: [Double] = [0.05, 0.40, 0.20, 0.30, 0.05]
        let probabilities = head + [Double](repeating: 1e-12, count: vocab - head.count)
        let expected = Array(Reference.distribution(probabilities: probabilities, temperature: 0.7).prefix(head.count))
        let draws = 8000
        let helper = SamplingHelper(source: UniformSource(seed: 11))
        let logits = logitsTensor(probabilities: probabilities)
        let strategy = VSSamplingStrategy(type: .sample, temperature: 0.7)
        let counts = await histogram(vocab: vocab, draws: draws) { await helper.sample(from: logits, strategy: strategy) }
        // Known quirk (see `categoricalFallbackQuirk`): a small spill onto the last vocabulary
        // index. Nothing else in the tail may be drawn.
        #expect(counts[head.count..<(vocab - 1)].allSatisfy { $0 == 0 })
        #expect(Double(counts[vocab - 1]) / Double(draws) < 0.005, "spill \(counts[vocab - 1])")
        // 4 degrees of freedom; 30 corresponds to p ≈ 5e-6.
        #expect(chiSquare(observed: Array(counts.prefix(head.count)), expectedProbabilities: expected) < 30, "counts \(counts.prefix(head.count))")
    }

    @Test("Top-k then categorical sampling follows the renormalised top-k distribution")
    func topKSample() async {
        let probabilities: [Double] = [0.05, 0.40, 0.20, 0.30, 0.05]
        let expected = Reference.distribution(probabilities: probabilities, topK: 2)
        let draws = 8000
        let helper = SamplingHelper(source: UniformSource(seed: 12))
        let logits = logitsTensor(probabilities: probabilities)
        let strategy = VSSamplingStrategy(type: .sample, topK: 2)
        let counts = await histogram(vocab: 5, draws: draws) { await helper.sample(from: logits, strategy: strategy) }
        #expect(counts[0] == 0 && counts[2] == 0 && counts[4] == 0)
        #expect(chiSquare(observed: counts, expectedProbabilities: expected) < 20, "counts \(counts)")
    }

    @Test("Top-p filter + categorical sampling follows the renormalised nucleus")
    func topPSampleThroughDispatcher() async {
        let probabilities: [Double] = [0.05, 0.40, 0.20, 0.30, 0.05]
        let expected = Reference.distribution(probabilities: probabilities, topP: 0.8)
        let draws = 8000
        let helper = SamplingHelper(source: UniformSource(seed: 13))
        let logits = logitsTensor(probabilities: probabilities)
        let strategy = VSSamplingStrategy(type: .sample, topP: 0.8)
        let counts = await histogram(vocab: 5, draws: draws) { await helper.sample(from: logits, strategy: strategy) }
        #expect(counts[0] == 0)
        // Known quirk (see `categoricalFallbackQuirk`): a small spill onto the last index.
        #expect(Double(counts[4]) / Double(draws) < 0.005, "spill \(counts[4])")
        #expect(chiSquare(observed: Array(counts[1...3]), expectedProbabilities: Array(expected[1...3])) < 20, "counts \(counts)")
    }

    @Test("Known quirk, unchanged: the categorical fallback returns the last index")
    func categoricalFallbackQuirk() async {
        // `sampleCategorical` walks the cumulative sum of the Float16 probabilities and, if the
        // uniform draw is larger than the total (possible because Float16 probabilities need
        // not sum to exactly 1), returns the LAST index, whatever its probability. Here the
        // effect is exaggerated with an unnormalised input: total 0.75, draw 0.9.
        let helper = SamplingHelper(source: UniformSource(sequence: [0.9]))
        let probabilities = MLTensor(shape: [1, 1, 3], scalars: [Float16(0.5), Float16(0.25), Float16(0.0)], scalarType: Float16.self)
        let chosen = await helper.sampleCategorical(from: probabilities)
        #expect(chosen == 2)
        // The corrected top-p / min-p draw scales the variate by the total instead.
        let weighted = SamplingHelper(source: UniformSource(sequence: [0.9])).sampleWeighted(weights: [0.5, 0.25, 0.0])
        #expect(weighted == 1)
    }

    @Test("applyTopPFiltering keeps the nucleus and sets everything else to -inf")
    func topPFilter() async {
        let helper = SamplingHelper()
        let logits = logitsTensor(probabilities: [0.05, 0.40, 0.20, 0.30, 0.05])
        let filtered = await helper.applyTopPFiltering(to: logits, p: 0.8)
        let values = await filtered.shapedArray(of: Float16.self).scalars
        let original = await logits.shapedArray(of: Float16.self).scalars
        #expect(filtered.shape == [1, 1, 5])
        #expect(values[0] == -Float16.infinity && values[4] == -Float16.infinity)
        #expect(values[1] == original[1] && values[2] == original[2] && values[3] == original[3])
    }

    @Test("Standard repetition penalty: positive logits divided, non-positive multiplied, all history")
    func repetitionPenaltyStandard() async {
        let helper = SamplingHelper()
        let logits = logitsTensor([2.0, -2.0, 4.0, 0.5, -1.0])
        // 100 generated tokens: the standard variant penalises any token that ever occurred.
        let history = [0] + [Int](repeating: 3, count: 98) + [1, 99 /* out of range, ignored */]
        let penalised = await helper.applyRepetitionPenalty(to: logits, generatedTokens: history, penalty: 2.0)
        let values = await penalised.shapedArray(of: Float16.self).scalars
        #expect(values == [1.0, -4.0, 4.0, 0.25, -1.0])
    }

    @Test("TTS repetition penalty only looks at the last 64 generated tokens")
    func repetitionPenaltyTTS() async {
        let helper = SamplingHelper()
        let logits = logitsTensor([2.0, -2.0, 4.0, 0.5, -1.0])
        // Token 0 occurs only outside the 64-token window; token 1 and 3 inside it.
        let history = [0] + [Int](repeating: 3, count: 63) + [1]
        #expect(history.count == 65)
        let penalised = await helper.applyRepetitionPenaltyTTS(to: logits, generatedTokens: history, penalty: 2.0)
        let values = await penalised.shapedArray(of: Float16.self).scalars
        #expect(values == [2.0, -4.0, 4.0, 0.25, -1.0])

        // penalty == 1 and an empty history leave the logits untouched.
        let same = await helper.applyRepetitionPenaltyTTS(to: logits, generatedTokens: history, penalty: 1.0)
        let sameValues = await same.shapedArray(of: Float16.self).scalars
        #expect(sameValues == [2.0, -2.0, 4.0, 0.5, -1.0])
        let empty = await helper.applyRepetitionPenaltyTTS(to: logits, generatedTokens: [], penalty: 2.0)
        let emptyValues = await empty.shapedArray(of: Float16.self).scalars
        #expect(emptyValues == [2.0, -2.0, 4.0, 0.5, -1.0])
    }

    @Test("Quirk kept from the original: min-p samples even when the type is greedy")
    func greedyWithMinPStillSamples() async {
        let source = UniformSource(seed: 21)
        let helper = SamplingHelper(source: source)
        let logits = logitsTensor(probabilities: [0.5, 0.5])
        var seen = Set<Int>()
        for _ in 0..<200 {
            seen.insert(await helper.sample(from: logits, strategy: VSSamplingStrategy(type: .greedy, minP: 0.5)))
        }
        #expect(seen == [0, 1])
        #expect(source.drawCount == 200)
    }

    @Test("Strategy validation")
    func validation() {
        #expect(VSSamplingStrategy(type: .sample, temperature: 0.4, topK: 40, topP: 0.9, minP: 0.05, repetitionPenalty: 1.1, repetitionPenaltyType: .tts).validate())
        #expect(!VSSamplingStrategy(type: .sample, temperature: 0).validate())
        #expect(!VSSamplingStrategy(type: .sample, topK: 0).validate())
        #expect(!VSSamplingStrategy(type: .sample, topP: 1.5).validate())
        #expect(!VSSamplingStrategy(type: .sample, minP: 0).validate())
        #expect(!VSSamplingStrategy(type: .sample, repetitionPenalty: -1).validate())
        #expect(VSSamplingStrategy(type: .sample, topP: 1.5).validationDescription.contains("Top-p"))
        #expect(VSSamplingStrategy.greedy.validationDescription == "Configuration is valid")

        var config = VSResponseConfig()
        #expect(config.validate())
        config.maxNewTokens = 0
        #expect(!config.validate())
        #expect(config.validationDescription.contains("Max new tokens"))
    }
}
