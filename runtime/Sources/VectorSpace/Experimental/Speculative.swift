// Copyright 2025-2026 VoilaTech K.K.
// SPDX-License-Identifier: Apache-2.0
//
//  Speculative.swift
//  VectorSpace
//
//  EXPERIMENTAL - NOT WIRED IN.
//
//  The accept/reject step of speculative (assisted) decoding, written against `MLTensor`.
//  Nothing in the runtime calls this function: there is no draft-model loop, and
//  `VSModel.speculatorModel` is never read. It is kept so that it keeps compiling and can
//  serve as a starting point; it has no tests against a reference implementation and no
//  recorded measurements.
//
//  KNOWN DEFECT (left as is, the code is unchanged from the original): with inputs shaped as
//  documented below the function traps inside MLTensor ("Input shapes incompatible for
//  broadcasting"). `q.gathering(atIndices: ids, alongAxis: -1)` with `[1, n]` indices yields
//  `[1, n, 1, n]` rather than one probability per position, and `p` has `n + 1` positions
//  where `q` has `n`. The reference implementation indexes `p[:, arange(n), ids]` instead.
//  See the disabled test in runtime/Tests/VectorSpaceTests/ExperimentalTests.swift.
//
//  Derived work: this is a Swift port of `_speculative_sampling` from Hugging Face
//  Transformers (`src/transformers/generation/utils.py`), which carries the following notice:
//
//      Copyright 2020 The Google AI Language Team Authors, Facebook AI Research authors and
//      The HuggingFace Inc. team.
//      Copyright (c) 2020, NVIDIA CORPORATION.  All rights reserved.
//
//      Licensed under the Apache License, Version 2.0 (the "License");
//      you may not use this file except in compliance with the License.
//      You may obtain a copy of the License at
//
//          http://www.apache.org/licenses/LICENSE-2.0
//
//      Unless required by applicable law or agreed to in writing, software
//      distributed under the License is distributed on an "AS IS" BASIS,
//      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//      See the License for the specific language governing permissions and
//      limitations under the License.
//
//  See runtime/THIRD_PARTY.md.
//

import Foundation
import CoreML

/// EXPERIMENTAL, not wired in. One verification step of speculative decoding
/// (Leviathan et al., "Fast Inference from Transformers via Speculative Decoding", 2023).
///
/// Given the draft model's logits for `candidateLength` proposed tokens and the main model's
/// logits for the same positions (plus one), accepts each proposed token with probability
/// `min(1, p/q)`, stops at the first rejection, and samples the next token from the residual
/// distribution `max(0, p - q)` (or from `p` if every proposal was accepted).
///
/// - Parameters:
///   - newCandidateInputIds: the proposed token IDs, shape `[1, candidateLength]`.
///   - candidateLogits: draft-model logits, shape `[1, candidateLength, vocab]`.
///   - candidateLength: number of proposed tokens.
///   - newLogits: main-model logits, shape `[1, candidateLength + 1, vocab]`.
///   - isDoneCandidate: whether the proposal ended with an end-of-sequence token.
/// - Returns: the accepted tokens followed by one newly sampled token, and the number of
///   accepted proposals.
@available(macOS 15.0, iOS 18.0, *)
public func speculativeSampling(
    newCandidateInputIds: MLTensor,
    candidateLogits: MLTensor,
    candidateLength: Int,
    newLogits: MLTensor,
    isDoneCandidate: Bool
) async -> (validTokens: MLTensor, nMatches: Int) {
    // Get probabilities from logits using softmax
    let q = candidateLogits.softmax(alongAxis: -1)
    let p = newLogits.softmax(alongAxis: -1)
    
    
    // Extract probabilities for selected tokens
    // q_i: assistant probabilities for candidate tokens
    let qIndices = q.gathering(atIndices: newCandidateInputIds, alongAxis: -1)
    let qI = qIndices.squeezingShape()
    
    // p_i: model probabilities for candidate tokens  
    let pIndices = p.gathering(atIndices: newCandidateInputIds, alongAxis: -1)
    let pI = pIndices.squeezingShape()
    
    // Calculate probability ratio p_i / q_i
    let probabilityRatio = pI / qI
    
    // Generate random values for acceptance decision
    let rI = MLTensor(randomUniform: probabilityRatio.shape, in: 0.0..<1.0, seed: nil, scalarType: Float.self)
    
    // Determine which tokens are accepted (r_i <= probability_ratio)
    let isAccepted = rI .<= probabilityRatio
    
    // Calculate number of matches - count tokens until first rejection
    let notAccepted = .!isAccepted
    let cumulativeSum = notAccepted.cast(to: Int32.self).cumulativeSum(alongAxis: -1)
    let lessThanOne = cumulativeSum .< MLTensor(1, scalarType: Int32.self)
    let nMatches = lessThanOne.cast(to: Int32.self).sum(keepRank: false)
    
    // Extract scalar value from nMatches tensor
    let nMatchesValue = await nMatches.shapedArray(of: Int32.self).scalars.first!
    let nMatchesInt = Int(nMatchesValue)
    
    let validTokens: MLTensor
    
    // Handle end-of-sequence case
    if isDoneCandidate && nMatchesInt == candidateLength {
        // Fix n_matches to avoid generating beyond EOS
        let adjustedNMatches = nMatchesInt - 1
        validTokens = newCandidateInputIds[nil, 0...(adjustedNMatches)]
    } else {
        // Next token selection with distribution adjustment
        let gamma = candidateLogits.shape[1]
        let pNPlus1 = p[nil, nMatchesInt, nil]
        
        let validTokensResult: MLTensor
        if nMatchesInt < gamma {
            let qNPlus1 = q[nil, nMatchesInt, nil]
            let pPrime = (pNPlus1 - qNPlus1).clamped(to: 0.0...)
            let pPrimeSum = pPrime.sum(keepRank: true)
            let pPrimeNormalized = pPrime / pPrimeSum
            
            // Sample from adjusted distribution
            // Note: MLTensor doesn't have multinomial, so we use a simplified sampling approach
            let cumulativeProbs = pPrimeNormalized.cumulativeSum(alongAxis: -1)
            let randomSample = MLTensor(randomUniform: [1], in: 0.0..<1.0, seed: nil, scalarType: Float.self)
            let sampledIndex = (cumulativeProbs .>= randomSample).cast(to: Int32.self).argmax(alongAxis: -1, keepRank: true)
            
            if nMatchesInt > 0 {
                validTokensResult = newCandidateInputIds[nil, 0..<nMatchesInt].concatenated(with: sampledIndex, alongAxis: -1)
            } else {
                validTokensResult = sampledIndex
            }
        } else {
            // Use original distribution for sampling
            let cumulativeProbs = pNPlus1.cumulativeSum(alongAxis: -1)
            let randomSample = MLTensor(randomUniform: [1], in: 0.0..<1.0, seed: nil, scalarType: Float.self)
            let sampledIndex = (cumulativeProbs .>= randomSample).cast(to: Int32.self).argmax(alongAxis: -1, keepRank: true)
            
            if nMatchesInt > 0 {
                validTokensResult = newCandidateInputIds[nil, 0..<nMatchesInt].concatenated(with: sampledIndex, alongAxis: -1)
            } else {
                validTokensResult = sampledIndex
            }
        }
        
        validTokens = validTokensResult
    }
    
    return (validTokens: validTokens, nMatches: nMatchesInt)
}
