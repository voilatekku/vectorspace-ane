// Copyright 2025-2026 VoilaTech K.K.
// SPDX-License-Identifier: Apache-2.0
//
//  extensions.swift
//  VectorSpace
//
//  Sendable conformances.
//
//  The pipeline hands Core ML objects (models, the per-chunk `MLState`, tensors) to
//  unstructured `Task`s: KV-cache writes and background model loads run concurrently with the
//  critical path. Core ML does not declare these types `Sendable`, so they are force-declared
//  `@unchecked Sendable` here. Correctness relies on the pipeline's own ordering (each task
//  that touches a chunk's state is awaited before the next prediction on that chunk), not on
//  compiler checking.
//

import Foundation
import CoreML
import Tokenizers

extension MLModel: @unchecked @retroactive Sendable {}
// Newer SDKs (Xcode 26) already declare `MLState` Sendable; restating it there only produces
// a redundant-conformance warning.
#if compiler(<6.2)
@available(macOS 15.0, iOS 18.0, *)
extension MLState: @unchecked Sendable {}
#endif
@available(macOS 15.0, iOS 18.0, *)
extension MLTask: @unchecked @retroactive Sendable {}
@available(macOS 15.0, iOS 18.0, *)
extension MLMultiArray: @unchecked @retroactive Sendable {}
