// Copyright 2025-2026 VoilaTech K.K.
// SPDX-License-Identifier: Apache-2.0
//
//  PipelineHelpersTests.swift
//  VectorSpaceTests
//
//  Pure-logic tests of the pipeline arithmetic: context-bucket selection, prefill padding
//  with the "swap to slot 0" trick, position IDs, and the decode-step attention mask.
//  No converted models are needed.
//

import Foundation
import CoreML
import Testing
@testable import VectorSpace

@Suite("Context-bucket selection")
struct BucketSelectionTests {

    @Test("Chooses the first bucket strictly larger than the prompt",
          arguments: [
            (0, 0), (1, 0), (10, 0), (63, 0),
            (64, 1),            // a 64-token prompt does NOT fit the 64 bucket: no room to generate
            (65, 1), (299, 1),
            (300, 2), (1999, 2),
            (2000, 2),          // nothing is strictly larger: largest bucket, prompt gets truncated
            (5000, 2),
          ])
    func policy(tokenCount: Int, expectedIndex: Int) {
        let windows = [64, 300, 2000]
        #expect(PipelineHelpers.selectContextWindowIndex(tokenCount: tokenCount, contextWindows: windows) == expectedIndex)
    }

    @Test("With a single bucket every prompt maps to it")
    func singleBucket() {
        for tokenCount in [0, 63, 64, 1000] {
            #expect(PipelineHelpers.selectContextWindowIndex(tokenCount: tokenCount, contextWindows: [64]) == 0)
        }
    }

    @Test("Selection is monotone in the prompt length and never skips a fitting bucket")
    func monotone() {
        let windows = [64, 500, 1000, 2000, 4000]
        var previous = 0
        for tokenCount in 0...4500 {
            let index = PipelineHelpers.selectContextWindowIndex(tokenCount: tokenCount, contextWindows: windows)
            #expect(index >= previous)
            if tokenCount < windows.last! {
                #expect(windows[index] > tokenCount)
                if index > 0 { #expect(windows[index - 1] <= tokenCount) }
            } else {
                #expect(index == windows.count - 1)
            }
            previous = index
        }
    }
}

@Suite("Prefill inputs: padding and the swap to slot 0")
struct PrefillInputTests {

    @Test("Token IDs are zero-padded and the last real token is swapped into slot 0")
    func padding() {
        let ids = PipelineHelpers.paddedSwappedInputIds(tokenIds: [10, 11, 12], targetLength: 8, lastIndex: 2)
        #expect(ids == [12, 11, 10, 0, 0, 0, 0, 0])
    }

    @Test("A single-token prompt is only padded")
    func singleToken() {
        let ids = PipelineHelpers.paddedSwappedInputIds(tokenIds: [42], targetLength: 4, lastIndex: 0)
        #expect(ids == [42, 0, 0, 0])
    }

    @Test("A prompt that fills the bucket is only swapped")
    func fullBucket() {
        let ids = PipelineHelpers.paddedSwappedInputIds(tokenIds: [1, 2, 3, 4], targetLength: 4, lastIndex: 3)
        #expect(ids == [4, 2, 3, 1])
    }

    @Test("Position IDs carry the same swap")
    func positionIds() {
        #expect(PipelineHelpers.swappedPositionIds(lastIndex: 2, contextWindow: 8) == [2, 1, 0, 3, 4, 5, 6, 7])
        #expect(PipelineHelpers.swappedPositionIds(lastIndex: 0, contextWindow: 4) == [0, 1, 2, 3])
        #expect(PipelineHelpers.swappedPositionIds(lastIndex: 3, contextWindow: 4) == [3, 1, 2, 0])
    }

    @Test("Every slot's position ID is the original position of the token in that slot")
    func tokensAndPositionsStayPaired() {
        for (length, bucket) in [(1, 64), (2, 64), (37, 64), (63, 64), (64, 64), (65, 300), (299, 300), (1234, 2000)] {
            let tokens = (0..<length).map { 1000 + $0 }          // distinct, non-zero
            let lastIndex = length - 1
            let ids = PipelineHelpers.paddedSwappedInputIds(tokenIds: tokens, targetLength: bucket, lastIndex: lastIndex)
            let positions = PipelineHelpers.swappedPositionIds(lastIndex: lastIndex, contextWindow: bucket)

            #expect(ids.count == bucket && positions.count == bucket)
            #expect(Int(ids[0]) == tokens[lastIndex], "slot 0 holds the last real token")
            #expect(Int(positions[0]) == lastIndex, "slot 0 carries the last real position")
            for slot in 0..<length {
                #expect(Int(ids[slot]) == tokens[Int(positions[slot])])
            }
            // The position IDs are a permutation of 0 ..< bucket.
            #expect(Set(positions.map { Int($0) }) == Set(0..<bucket))
            // Padding slots hold token 0.
            #expect(ids[length...].allSatisfy { $0 == 0 })
        }
    }
}

@Suite("Decode-step attention mask")
struct ExtMaskTests {
    private let negInf = -Float16.infinity

    @Test("Cached positions before the current one and the final slot are visible")
    func layout() {
        #expect(PipelineHelpers.extMaskScalars(seqLen: 8, currentPos: 3) == [0, 0, 0, negInf, negInf, negInf, negInf, 0])
    }

    @Test("First position: only the final slot (the token itself) is visible")
    func firstPosition() {
        #expect(PipelineHelpers.extMaskScalars(seqLen: 4, currentPos: 0) == [negInf, negInf, negInf, 0])
    }

    @Test("Last position of the bucket: everything is visible")
    func lastPosition() {
        #expect(PipelineHelpers.extMaskScalars(seqLen: 4, currentPos: 3) == [0, 0, 0, 0])
    }

    @Test("Exactly currentPos + 1 slots are visible for every position of every bucket")
    func visibleCount() {
        for seqLen in [64, 300, 2000] {
            for currentPos in stride(from: 0, to: seqLen, by: max(1, seqLen / 50)) {
                let mask = PipelineHelpers.extMaskScalars(seqLen: seqLen, currentPos: currentPos)
                #expect(mask.count == seqLen)
                #expect(mask.filter { $0 == 0 }.count == min(currentPos + 1, seqLen))
                #expect(mask[..<min(currentPos, seqLen)].allSatisfy { $0 == 0 })
                #expect(mask[seqLen - 1] == 0)
            }
        }
    }
}
