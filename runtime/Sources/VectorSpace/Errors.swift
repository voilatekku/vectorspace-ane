// Copyright 2025-2026 VoilaTech K.K.
// SPDX-License-Identifier: Apache-2.0
//
//  Errors.swift
//  VectorSpace
//
//  Error types thrown by the runtime.
//

import Foundation

/// Errors raised while preparing or running a generation.
public enum VSError: Error {
    case tokenizerError(String)
    /// The consumer called `cancel()` on the model while a stream was running.
    case predictionCancelled
    /// `VSResponseConfig.maxNewTokens` was reached.
    case predictionMaxLengthExceeded
    /// The sequence filled the largest context bucket (see `TokenStream.expandExtContextWindow()`),
    /// or `slidingContextWindow == false` and the current bucket is full.
    case predictionMaxSequenceLengthExceeded
    case fileMissing(String)
    case modelDownloadFailed(String)
    case unzipFailed(String)
    /// A prompt needs a bucket larger than 64 tokens, but only the ext decoders have been
    /// compiled so far (`VSModel.compiledState == .extOnly`). Run `VSModel.compilePrefills()` first.
    case prefillNotCompiled
}

/// Typed "first load / on-device compilation failed" errors, one case per sub-model.
///
/// `ModelLoaderDefault` maps Core ML load failures whose description contains
/// `error code: -14` (or the "helper application (11)" variant) to these cases so that an
/// application can tell *which* sub-model failed to compile for the Neural Engine.
public enum VSCompilationError: Error {
    case emb
    case head
    /// Retained for source compatibility; `rotaryEmb` is loadable but never called by the pipeline.
    case rotaryEmb
    case maskePrefill
    case maskePrefill64
    /// `decoderPrefill{n}`
    case decoder(Int)
    /// `decoderExt{n}`
    case decoderExt(Int)
    case prefillCache
    case extCache(Int)
}
