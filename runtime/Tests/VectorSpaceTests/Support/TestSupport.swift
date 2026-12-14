// Copyright 2025-2026 VoilaTech K.K.
// SPDX-License-Identifier: Apache-2.0
//
//  TestSupport.swift
//  VectorSpaceTests
//
//  Shared helpers: deterministic random sources, tensor helpers, the synthetic tokenizer
//  fixture, a model loader that has no models, and environment-variable configuration for
//  the tests that need converted models.
//

import Foundation
import CoreML
import Testing
@testable import VectorSpace

// MARK: - Deterministic randomness

/// SplitMix64: a small, well-known seeded generator. Used so that the statistical tests are
/// reproducible bit for bit.
struct SplitMix64: RandomNumberGenerator {
    private var state: UInt64

    init(seed: UInt64) {
        state = seed
    }

    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}

/// Sources of uniform variates in `[0, 1)` for `SamplingHelper.uniform`.
final class UniformSource: @unchecked Sendable {
    private var generator: SplitMix64?
    private var sequence: [Float] = []
    private var cursor = 0
    /// Number of variates handed out so far.
    private(set) var drawCount = 0

    /// Pseudo-random with a fixed seed.
    init(seed: UInt64) {
        generator = SplitMix64(seed: seed)
    }

    /// A fixed, repeating sequence.
    init(sequence: [Float]) {
        self.sequence = sequence
    }

    /// The stratified sequence `(i + 0.5) / count`, `i = 0 ..< count`: it covers `[0, 1)`
    /// evenly, so `count` draws from an inverse-CDF sampler reproduce the target
    /// probabilities up to rounding (a deterministic check of the distribution).
    static func stratified(count: Int) -> UniformSource {
        UniformSource(sequence: (0..<count).map { (Float($0) + 0.5) / Float(count) })
    }

    func next() -> Float {
        drawCount += 1
        if generator != nil {
            // 24 random bits -> [0, 1)
            return Float(generator!.next() >> 40) / Float(1 << 24)
        }
        let value = sequence[cursor % sequence.count]
        cursor += 1
        return value
    }
}

extension SamplingHelper {
    convenience init(source: UniformSource) {
        self.init(uniform: { source.next() })
    }
}

// MARK: - Tensors

/// Logits tensor of shape `[1, 1, vocab]` (the shape the pipeline passes to the sampler)
/// whose softmax equals `probabilities` (up to Float16 rounding).
func logitsTensor(probabilities: [Double]) -> MLTensor {
    let logits = probabilities.map { Float16(Foundation.log($0)) }
    return MLTensor(shape: [1, 1, logits.count], scalars: logits, scalarType: Float16.self)
}

func logitsTensor(_ logits: [Float]) -> MLTensor {
    MLTensor(shape: [1, 1, logits.count], scalars: logits.map { Float16($0) }, scalarType: Float16.self)
}

/// Pearson chi-square statistic of observed counts against expected probabilities.
func chiSquare(observed: [Int], expectedProbabilities: [Double]) -> Double {
    let total = Double(observed.reduce(0, +))
    var statistic = 0.0
    for (count, probability) in zip(observed, expectedProbabilities) where probability > 0 {
        let expected = total * probability
        statistic += (Double(count) - expected) * (Double(count) - expected) / expected
    }
    return statistic
}

// MARK: - Tokenizer fixture

enum Fixtures {
    /// The copied `Fixtures` directory inside the test bundle. SwiftPM command-line builds
    /// produce a flat bundle, Xcode builds a `Contents/Resources` bundle; look in both places.
    static var directory: URL {
        let candidates = [
            Bundle.module.bundleURL.appendingPathComponent("Fixtures", isDirectory: true),
            Bundle.module.resourceURL?.appendingPathComponent("Fixtures", isDirectory: true),
        ].compactMap { $0 }
        return candidates.first { FileManager.default.fileExists(atPath: $0.path) } ?? candidates[0]
    }

    /// Directory of the synthetic byte-level BPE tokenizer (see `Fixtures/README.md`).
    static var tinyTokenizerDirectory: URL {
        directory.appendingPathComponent("TinyTokenizer", isDirectory: true)
    }

    static func resource(_ name: String) -> URL {
        directory.appendingPathComponent(name)
    }

    /// `runtime/Tests/python`, located relative to this source file.
    static var pythonScriptsDirectory: URL {
        URL(fileURLWithPath: #filePath)      // …/Tests/VectorSpaceTests/Support/TestSupport.swift
            .deletingLastPathComponent()     // Support
            .deletingLastPathComponent()     // VectorSpaceTests
            .deletingLastPathComponent()     // Tests
            .appendingPathComponent("python", isDirectory: true)
    }
}

struct NoModelsAvailable: Error {}

/// A `ModelLoader` that provides the fixture tokenizer and no Core ML models at all.
/// It lets the tests construct a real `VSLanguageModel` and exercise everything that happens
/// before the first Core ML prediction.
final class TokenizerOnlyModelLoader: ModelLoader {
    let architecture: VSSupportedModel

    init(architecture: VSSupportedModel) {
        self.architecture = architecture
    }

    func loadEmb() throws -> MLModel { throw NoModelsAvailable() }
    func loadHead() throws -> MLModel { throw NoModelsAvailable() }
    func loadRotaryEmb() throws -> MLModel { throw NoModelsAvailable() }
    func loadMaskPrefill64() throws -> MLModel { throw NoModelsAvailable() }
    func loadMaskPrefill() throws -> MLModel { throw NoModelsAvailable() }
    func loadDecoder(_ number: Int) throws -> MLModel { throw NoModelsAvailable() }
    func loadDecoderExt(_ number: Int) throws -> MLModel { throw NoModelsAvailable() }
    func loadPrefillCache(_ number: Int) throws -> MLModel { throw NoModelsAvailable() }
    func loadExtCache(_ number: Int) throws -> MLModel { throw NoModelsAvailable() }

    func loadTokenizer() async throws -> VectorSpace.Tokenizer {
        try await VectorSpace.Tokenizer(folderURL: Fixtures.tinyTokenizerDirectory, modelType: architecture)
    }

    func compileDecoders(forCount count: Int) -> AsyncThrowingStream<Double, Error> {
        AsyncThrowingStream { $0.finish(throwing: NoModelsAvailable()) }
    }

    func compilePrefills(forCount count: Int) -> AsyncThrowingStream<Double, Error> {
        AsyncThrowingStream { $0.finish(throwing: NoModelsAvailable()) }
    }

    func checkRequiredFilesExist() throws {}
}

// MARK: - Environment configuration for model-dependent tests

/// Environment variables that enable the tests which need files that are not in the
/// repository. When a variable is absent the corresponding tests are reported as skipped.
enum TestEnvironment {
    private static func value(_ name: String) -> String? {
        guard let value = ProcessInfo.processInfo.environment[name], !value.isEmpty else { return nil }
        return value
    }

    /// `VECTORSPACE_MODEL_DIR`: a converted LLM directory (see runtime/README.md, "Model directory").
    static var modelDirectory: URL? {
        value("VECTORSPACE_MODEL_DIR").map { URL(fileURLWithPath: $0, isDirectory: true) }
    }

    /// `VECTORSPACE_CONTEXT_WINDOWS`: comma-separated buckets, e.g. `64,300,2000` (default).
    static var contextWindows: [Int] {
        guard let raw = value("VECTORSPACE_CONTEXT_WINDOWS") else { return [64, 300, 2000] }
        return raw.split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
    }

    /// `VECTORSPACE_DECODER_COUNT`: number of decoder chunks (default 1).
    static var decoderCount: Int {
        value("VECTORSPACE_DECODER_COUNT").flatMap { Int($0) } ?? 1
    }

    /// `VECTORSPACE_ARCHITECTURE`: `qwen3` (default) or `llama`.
    static var architecture: VSSupportedModel {
        value("VECTORSPACE_ARCHITECTURE").flatMap { VSSupportedModel(rawValue: $0) } ?? .qwen3
    }

    /// `VECTORSPACE_INTEGRATED_HEAD`: `1` (default) or `0`.
    static var integratedHead: Bool {
        value("VECTORSPACE_INTEGRATED_HEAD").map { $0 != "0" } ?? true
    }

    /// `VECTORSPACE_COMPILE_PREFILLS=1`: also run the tests that need the prefill decoders
    /// (first run compiles them on device, which can take minutes).
    static var compilePrefills: Bool {
        value("VECTORSPACE_COMPILE_PREFILLS") == "1"
    }

    static var modelMeta: VSModelMeta {
        VSModelMeta(contextWindows: contextWindows, decoderCount: decoderCount, architecture: architecture, integratedHead: integratedHead)
    }

    /// `VECTORSPACE_PYTHON`: a Python interpreter with the packages needed by `Tests/python`.
    static var python: URL? {
        value("VECTORSPACE_PYTHON").map { URL(fileURLWithPath: $0) }
    }

    /// `VECTORSPACE_TOKENIZER_DIR`: a local Hugging Face model folder (tokenizer files) used
    /// to compare Swift and Python tokenisation.
    static var tokenizerDirectory: URL? {
        value("VECTORSPACE_TOKENIZER_DIR").map { URL(fileURLWithPath: $0, isDirectory: true) }
    }

    /// `VECTORSPACE_OUTETTS_MODEL_DIR`: a converted OuteTTS directory (experimental path).
    static var outeTtsModelDirectory: URL? {
        value("VECTORSPACE_OUTETTS_MODEL_DIR").map { URL(fileURLWithPath: $0, isDirectory: true) }
    }

    /// `VECTORSPACE_OUTETTS_SPEAKER_JSON`: an OuteTTS speaker profile (not shipped).
    static var outeTtsSpeakerJSON: URL? {
        value("VECTORSPACE_OUTETTS_SPEAKER_JSON").map { URL(fileURLWithPath: $0) }
    }

    static let modelSkipMessage: Comment =
        "Skipped: set VECTORSPACE_MODEL_DIR to a converted model directory to run this test (see runtime/README.md)."
    static let prefillSkipMessage: Comment =
        "Skipped: set VECTORSPACE_MODEL_DIR and VECTORSPACE_COMPILE_PREFILLS=1 to run this test (see runtime/README.md)."
    static let pythonSkipMessage: Comment =
        "Skipped: set VECTORSPACE_PYTHON (an interpreter that has `transformers`) and VECTORSPACE_TOKENIZER_DIR to run this test (see runtime/Tests/python/README.md)."
    static let outeTtsSkipMessage: Comment =
        "Skipped: set VECTORSPACE_OUTETTS_MODEL_DIR and VECTORSPACE_OUTETTS_SPEAKER_JSON to run this test (experimental OuteTTS path)."
    static let outeTtsPythonSkipMessage: Comment =
        "Skipped: set VECTORSPACE_PYTHON (an interpreter that has `outetts`), VECTORSPACE_OUTETTS_MODEL_DIR and VECTORSPACE_OUTETTS_SPEAKER_JSON to run this test (see runtime/Tests/python/README.md)."
}
