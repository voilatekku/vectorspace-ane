// Copyright 2025-2026 VoilaTech K.K.
// SPDX-License-Identifier: Apache-2.0
//
//  PipelineHelpers.swift
//  VectorSpace
//
//  The pure (model-free) arithmetic of the inference pipeline, factored out of `VSModel` and
//  `TokenStream` so that it can be unit-tested without converted models. Each function is a
//  verbatim extraction of logic that used to be inline at its single call site.
//

import Foundation

enum PipelineHelpers {

    // MARK: Context-bucket selection

    /// Bucket selection policy: the index of the **first bucket strictly larger than the
    /// prompt** (`contextWindows.firstIndex { $0 > tokenCount }`), or the last (largest)
    /// bucket when no bucket is larger (the prompt is then truncated to fit).
    ///
    /// "Strictly larger" leaves room for at least one generated token in the chosen bucket.
    /// - Parameters:
    ///   - tokenCount: length of the templated prompt, including the generation prompt.
    ///   - contextWindows: the converted buckets in ascending order, 64 first.
    static func selectContextWindowIndex(tokenCount: Int, contextWindows: [Int]) -> Int {
        if let appropriateWindowIndex = contextWindows.firstIndex(where: { $0 > tokenCount }) {
            return appropriateWindowIndex
        } else {
            return contextWindows.count - 1
        }
    }

    // MARK: Prefill inputs (the "swap to slot 0" trick)

    /// Input IDs for a prefill pass: `tokenIds` zero-padded to `targetLength`, with slot 0 and
    /// slot `lastIndex` (the last real token) exchanged.
    ///
    /// Together with `swappedPositionIds(lastIndex:contextWindow:)` this makes the *last real
    /// token* of a prompt of any length sit in slot 0 of the fixed-shape prefill graph, so the
    /// next-token logits can always be read at the constant output index 0. The matching
    /// attention mask is produced by the `maskPrefill*` models from (`seq_len`, `index`).
    static func paddedSwappedInputIds(tokenIds: [Int], targetLength: Int, lastIndex: Int) -> [Int32] {
        var result = tokenIds
        if tokenIds.count < targetLength {
            let paddingCount = targetLength - tokenIds.count
            result.append(contentsOf: Array(repeating: 0, count: paddingCount))
        }
        var int32Scalars = result.map { Int32($0) }
        int32Scalars.swapAt(0, lastIndex)
        return int32Scalars
    }

    /// Position IDs for a prefill pass: the identity `0 ..< contextWindow` with the entries of
    /// slot 0 and slot `n` exchanged (slot 0 carries position `n`, slot `n` carries position 0),
    /// mirroring the token swap of `paddedSwappedInputIds`.
    static func swappedPositionIds(lastIndex n: Int, contextWindow s: Int) -> [Float16] {
        let scalars = (0..<s).map { i -> Float16 in
            switch i {
            case 0: return Float16(n)
            case n: return Float16(0)
            default: return Float16(i)
            }
        }
        return scalars
    }

    // MARK: Decode ("ext") attention mask

    /// Additive attention mask for one decode step, flattened from shape `[1, 1, 1, seqLen]`.
    ///
    /// Slot `j < currentPos` (a cached key/value of an earlier position) is visible (`0`);
    /// slots `currentPos ..< seqLen - 1` are masked (`-inf`); the **last slot** `seqLen - 1` is
    /// always visible (`0`). The last slot is where the ext decoder attends to the key/value of
    /// the token being decoded (which is not in the cache yet).
    static func extMaskScalars(seqLen: Int, currentPos: Int) -> [Float16] {
        var values = [Float16](repeating: 0.0, count: seqLen)

        for pos in 0..<seqLen {
            let index = pos
            if pos == seqLen-1 {}
            else if pos > currentPos-1 {
                values[index] = -Float16.infinity
            }
        }
        return values
    }
}
