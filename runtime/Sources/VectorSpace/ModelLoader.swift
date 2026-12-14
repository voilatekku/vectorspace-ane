// Copyright 2025-2026 VoilaTech K.K.
// SPDX-License-Identifier: Apache-2.0
//
//  ModelLoader.swift
//  VectorSpace
//
//  Loading of the Core ML sub-models that together make up one language model.
//

import Foundation
import CoreML
import os.log

/// Abstraction over "where the sub-models come from". `ModelLoaderDefault` reads precompiled
/// `.mlmodelc` bundles from one directory; tests substitute their own loader.
@available(macOS 15.0, iOS 18.0, *)
protocol ModelLoader {
    func loadEmb() throws -> MLModel
    func loadHead() throws -> MLModel
    func loadRotaryEmb() throws -> MLModel
    func loadMaskPrefill64() throws -> MLModel
    func loadMaskPrefill() throws -> MLModel
    /// Loads `decoderPrefill{number}` (the fixed-shape, whole-prompt "prefill" chunk).
    func loadDecoder(_ number: Int) throws -> MLModel
    /// Loads `decoderExt{number}` (the single-token "ext"/decode chunk).
    func loadDecoderExt(_ number: Int) throws -> MLModel
    func loadPrefillCache(_ number: Int) throws -> MLModel
    func loadExtCache(_ number: Int) throws -> MLModel
    func loadTokenizer() async throws -> Tokenizer
    func compileDecoders(forCount count: Int) -> AsyncThrowingStream<Double, Error>
    func compilePrefills(forCount count: Int) -> AsyncThrowingStream<Double, Error>
    func checkRequiredFilesExist() throws
}

/// Loads sub-models from a directory of precompiled `.mlmodelc` bundles.
///
/// ## Expected directory layout (N = `VSModelMeta.decoderCount`, i = 0 ..< N)
///
/// | File | Role | Compute units requested |
/// |---|---|---|
/// | `emb.mlmodelc` | token embedding lookup (`inputIds` → `hiddenStates`) | `.cpuOnly` |
/// | `maskPrefill64.mlmodelc` | attention-mask generator for the 64-token bucket (`seq_len`, `index` → `mask`) | `.cpuOnly` |
/// | `maskPrefill.mlmodelc` | attention-mask generator for the larger buckets | `.cpuOnly` |
/// | `decoderExt{i}.mlmodelc` | decode ("ext") chunk: one token per call; also prefills the 64 bucket | `.cpuAndNeuralEngine` |
/// | `decoderPrefill{i}.mlmodelc` | prefill chunk: whole prompt per call, buckets > 64 | `.cpuAndNeuralEngine` |
/// | `prefillCache{i}.mlmodelc` | cache writer: stores a prefill pass's `kvs` into the chunk's state | `.cpuAndNeuralEngine` |
/// | `extCache{i}.mlmodelc` | cache writer: stores one token's `kvs` at `position` | `.cpuAndNeuralEngine` |
/// | `head.mlmodelc` | LM head, only when `VSModelMeta.integratedHead == false` | `.cpuAndNeuralEngine` |
/// | `rotaryEmb.mlmodelc` | loadable, but never called by the pipeline | Core ML default |
/// | `tokenizer.json`, `tokenizer_config.json` | Hugging Face tokenizer files | — |
///
/// The GPU is never requested. `.cpuAndNeuralEngine` is a request: Core ML decides per
/// operation whether it actually runs on the Neural Engine.
///
/// ## Compile-by-load
/// There is no explicit `MLModel.compileModel` step and no ahead-of-time Neural Engine
/// compilation API. The first `MLModel(contentsOf:configuration:)` of a bundle on a device
/// makes Core ML specialise it for the Neural Engine and cache the result; later loads are
/// fast. `compileDecoders(forCount:)` and `compilePrefills(forCount:)` therefore simply load
/// each model once, sequentially, and discard the instance.
@available(macOS 15.0, iOS 18.0, *)
class ModelLoaderDefault: ModelLoader {


    let modelDirectory: URL
    let meta: VSModelMeta
    let logger = Logger(subsystem: "kk.voila.VectorSpace", category: "VSLanguageModel")

    init(modelDirectory: URL, meta: VSModelMeta) {
        self.modelDirectory = modelDirectory
        self.meta = meta
    }

    /// Loads `<name>.mlmodelc` from the model directory.
    ///
    /// - Parameters:
    ///   - computeUnits: compute units to request; `nil` leaves `MLModelConfiguration`'s default.
    ///   - compilationError: the typed error to throw when the load fails with the Core ML
    ///     "compilation" signature (see `checkIsCompilationError14(error:)`).
    private func loadSubModel(_ name: String, computeUnits: MLComputeUnits?, compilationError: VSCompilationError) throws -> MLModel {
        logger.debug("loading \(name)")
        let config = MLModelConfiguration()
        if let computeUnits {
            config.computeUnits = computeUnits
        }
        let subModelURL = modelDirectory.appending(component: name + ".mlmodelc", directoryHint: .isDirectory)
        do {
            let model = try MLModel(contentsOf: subModelURL, configuration: config)
            logger.debug("loaded \(name)")
            return model
        } catch let error as NSError {
            if checkIsCompilationError14(error: error) {
                throw compilationError
            }
            else {
                throw error
            }
        }
    }

    // MARK: Shared models (CPU)

    func loadEmb() throws -> MLModel {
        try loadSubModel("emb", computeUnits: .cpuOnly, compilationError: .emb)
    }

    func loadMaskPrefill() throws -> MLModel {
        try loadSubModel("maskPrefill", computeUnits: .cpuOnly, compilationError: .maskePrefill)
    }

    func loadMaskPrefill64() throws -> MLModel {
        try loadSubModel("maskPrefill64", computeUnits: .cpuOnly, compilationError: .maskePrefill64)
    }

    // MARK: Neural Engine models

    func loadHead() throws -> MLModel {
        try loadSubModel("head", computeUnits: .cpuAndNeuralEngine, compilationError: .head)
    }

    /// Prefill chunk `decoderPrefill{number}`.
    func loadDecoder(_ number: Int) throws -> MLModel {
        try loadSubModel("decoderPrefill\(number)", computeUnits: .cpuAndNeuralEngine, compilationError: .decoder(number))
    }

    /// Decode chunk `decoderExt{number}`.
    func loadDecoderExt(_ number: Int) throws -> MLModel {
        try loadSubModel("decoderExt\(number)", computeUnits: .cpuAndNeuralEngine, compilationError: .decoderExt(number))
    }

    /// Cache writer for prefill passes, `prefillCache{number}`.
    func loadPrefillCache(_ number: Int) throws -> MLModel {
        try loadSubModel("prefillCache\(number)", computeUnits: .cpuAndNeuralEngine, compilationError: .prefillCache)
    }

    /// Cache writer for single decode steps, `extCache{number}`.
    func loadExtCache(_ number: Int) throws -> MLModel {
        try loadSubModel("extCache\(number)", computeUnits: .cpuAndNeuralEngine, compilationError: .extCache(number))
    }

    // MARK: Unused

    /// Not called by the pipeline (position information reaches the decoder chunks through
    /// their `posIds` input). Loaded with Core ML's default compute units.
    func loadRotaryEmb() throws -> MLModel {
        try loadSubModel("rotaryEmb", computeUnits: nil, compilationError: .rotaryEmb)
    }

    // MARK: Tokenizer

    func loadTokenizer() async throws -> Tokenizer {
        return try await Tokenizer(folderURL: modelDirectory, modelType: meta.architecture)
    }

    // MARK: Compile-by-load

    /// "Compiles" the decode-side models by loading each one once and discarding it:
    /// every `decoderExt{i}` (progress is reported per chunk), then every `prefillCache{i}`
    /// and `extCache{i}`. Sequential on purpose.
    func compileDecoders(forCount count: Int) -> AsyncThrowingStream<Double, Error> {
        return AsyncThrowingStream { continuation in
            Task {
                do {
                    var completedCount = 0
                    continuation.yield(0.0)
                    for i in 0..<count {
                        _ = try loadDecoderExt(i)
                        completedCount += 1
                        let progress = Double(completedCount) / Double(count)
                        continuation.yield(progress)
                    }
                    for i in 0..<count {
                        _ = try self.loadPrefillCache(i)
                        _ = try self.loadExtCache(i)
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
        }
    }

    /// "Compiles" the prefill chunks (`decoderPrefill{i}`) by loading each one once and
    /// discarding it. A separate, later step because it is the slowest part of first-run setup.
    func compilePrefills(forCount count: Int) -> AsyncThrowingStream<Double, Error> {
        return AsyncThrowingStream { continuation in
            Task {
                do {
                    var completedCount = 0
                    continuation.yield(0.0)
                    for i in 0..<count {
                        _ = try loadDecoder(i)
                        completedCount += 1
                        let progress = Double(completedCount) / Double(count)
                        continuation.yield(progress)
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
        }
    }

    /// Intentionally a no-op: the original implementation returned before performing any
    /// check (the file list it would have checked predates the current layout). Missing files
    /// surface as Core ML load errors instead.
    func checkRequiredFilesExist() throws {
        return
    }

    /// `true` when a Core ML load error looks like a failed on-device (Neural Engine)
    /// compilation: domain `com.apple.CoreML` and a description containing `error code: -14`
    /// or "Couldn’t communicate with a helper application. (11)".
    func checkIsCompilationError14(error: NSError) -> Bool {
        guard error.domain == "com.apple.CoreML" else {
            return false
        }
        if error.description.contains("error code: -14") {
            return true
        }
        if error.description.contains("Couldn’t communicate with a helper application. (11)") {
            return true
        }
        return false
    }
}
