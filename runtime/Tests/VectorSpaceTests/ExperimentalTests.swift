// Copyright 2025-2026 VoilaTech K.K.
// SPDX-License-Identifier: Apache-2.0
//
//  ExperimentalTests.swift
//  VectorSpaceTests
//
//  Tests of the EXPERIMENTAL code (OuteTTS path, speculative sampling). Only the model-free
//  parts are exercised here; the end-to-end OuteTTS test is opt-in (ModelIntegrationTests).
//

import Foundation
import CoreML
import AVFoundation
import Testing
@testable import VectorSpace

@Suite("Experimental: OuteTTS text chunker")
struct OuteTtsChunkerTests {

    private func words(_ count: Int) -> String {
        (1...count).map { "word\($0)" }.joined(separator: " ")
    }

    @Test("Empty and whitespace-only input produce no chunks")
    func empty() {
        #expect(OuteTtsChunker().chunkText("").isEmpty)
        #expect(OuteTtsChunker().chunkText("  \n\t ").isEmpty)
    }

    @Test("A short sentence is a single chunk")
    func short() {
        #expect(OuteTtsChunker().chunkText("Hello there, how are you?") == ["Hello there, how are you?"])
    }

    @Test("Sentences are packed into chunks of at most maxWords words")
    func packing() {
        // Three sentences of 4 words each, maxWords 10: the first two share a chunk.
        let text = "One two three four. Five six seven eight. Nine ten eleven twelve."
        let chunks = OuteTtsChunker(minWords: 1, maxWords: 10).chunkText(text)
        #expect(chunks == ["One two three four. Five six seven eight.", "Nine ten eleven twelve."])
    }

    @Test("A sentence longer than maxWords is split into runs of maxWords words")
    func longSentence() {
        let chunks = OuteTtsChunker(minWords: 5, maxWords: 10).chunkText(words(25))
        #expect(chunks.count == 3)
        #expect(chunks.map { $0.split(separator: " ").count } == [10, 10, 5])
        #expect(chunks.joined(separator: " ") == words(25))
    }

    @Test("A trailing chunk shorter than minWords is merged into the previous one when it fits")
    func trailingMerge() {
        // A 12-word sentence is split into 10 + 2 words; the following 2-word sentence forms a
        // third chunk, which is shorter than minWords and fits into the previous one (2 + 2 <= 10).
        let merged = OuteTtsChunker(minWords: 5, maxWords: 10).chunkText(words(12) + ". Tail end.")
        #expect(merged == [words(10), "word11 word12 Tail end."])

        // No merge when the two chunks together would exceed maxWords (10 + 2 > 10) …
        #expect(OuteTtsChunker(minWords: 5, maxWords: 10).chunkText(words(12)) == [words(10), "word11 word12"])
        // … or when the trailing chunk already has minWords words.
        let apart = OuteTtsChunker(minWords: 3, maxWords: 6).chunkText("One two three four. Five six seven.")
        #expect(apart == ["One two three four.", "Five six seven."])
    }

    @Test("CJK text is chunked without inserting spaces")
    func cjk() {
        let chunks = OuteTtsChunker().chunkText("今日は良い天気ですね。散歩に行きましょう。")
        #expect(!chunks.isEmpty)
        #expect(chunks.joined() == "今日は良い天気ですね。散歩に行きましょう。")
    }
}

@Suite("Experimental: OuteTTS audio helpers")
struct OuteTtsAudioTests {

    @Test("Linear resampling from 24 kHz to 44.1 kHz")
    func resample() {
        let input = [Float](repeating: 0.25, count: 2400)
        let output = OuteTtsAudioDecoder.resampleAudio(input: input, fromSampleRate: 24000, toSampleRate: 44100)
        #expect(output.count == 4410)
        #expect(output.allSatisfy { abs($0 - 0.25) < 1e-6 })

        // A linear ramp stays a linear ramp.
        let ramp = (0..<240).map { Float($0) }
        let resampled = OuteTtsAudioDecoder.resampleAudio(input: ramp, fromSampleRate: 24000, toSampleRate: 48000)
        #expect(resampled.count == 480)
        #expect(abs(resampled[100] - 50) < 1e-3)
        #expect(abs(resampled[101] - 50.5) < 1e-3)
    }

    @Test("WAV output is 16-bit mono at the requested sample rate")
    func wav() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("vectorspace-test-\(UUID().uuidString).wav")
        defer { try? FileManager.default.removeItem(at: url) }
        let samples = (0..<4410).map { Float(sin(Double($0) * 2 * .pi * 440 / 44100)) * 0.5 }
        try OuteTtsAudioDecoder.saveAudioToWAV(samples: samples, url: url)

        let file = try AVAudioFile(forReading: url)
        #expect(file.fileFormat.sampleRate == 44100)
        #expect(file.fileFormat.channelCount == 1)
        #expect(file.length == 4410)
        #expect(file.fileFormat.streamDescription.pointee.mBitsPerChannel == 16)
    }
}

@Suite("Experimental: OuteTTS prompt processor (synthetic tokenizer, synthetic speaker)")
struct OuteTtsPromptTests {

    /// A made-up two-word speaker profile in the OuteTTS v3 JSON layout. Not a real voice.
    /// It is parsed with `JSONSerialization`, exactly as `OuteTts` loads a speaker file.
    private var syntheticSpeaker: [String: Any] {
        let json = """
        {
          "text": "Hello world",
          "words": [
            {"word": "Hello", "duration": 0.2, "c1": [5, 7], "c2": [6, 8],
             "features": {"energy": 1, "spectral_centroid": 2, "pitch": 3}},
            {"word": "world", "duration": 0.35, "c1": [9], "c2": [10],
             "features": {"energy": 4, "spectral_centroid": 5, "pitch": 6}}
          ],
          "global_features": {"energy": 13, "spectral_centroid": 20, "pitch": 28},
          "interface_version": 3
        }
        """
        return try! JSONSerialization.jsonObject(with: Data(json.utf8)) as! [String: Any]
    }

    private func makeProcessor() async throws -> PromptProcessor {
        try await PromptProcessor(tokenizerPath: Fixtures.tinyTokenizerDirectory)
    }

    @Test("Completion prompt without a speaker")
    func promptWithoutSpeaker() async throws {
        let processor = try await makeProcessor()
        let prompt = processor.getCompletionPrompt("Hi  there !")
        #expect(prompt == "<|im_start|>\n<|text_start|>Hi there!<|text_end|>\n<|audio_start|>\n")
    }

    @Test("Completion prompt with a speaker: merged text, word codes, open word")
    func promptWithSpeaker() async throws {
        let processor = try await makeProcessor()
        let prompt = processor.getCompletionPrompt("Good morning.", speaker: syntheticSpeaker)
        let expected = "<|im_start|>\n<|text_start|>Hello world. Good morning.<|text_end|>\n<|audio_start|>\n"
            + "<|word_start|>Hello<|features|><|t_0.20|><|energy_1|><|spectral_centroid_2|><|pitch_3|><|code|><|c1_5|><|c2_6|><|c1_7|><|c2_8|><|word_end|>\n"
            + "<|word_start|>world.<|features|><|t_0.35|><|energy_4|><|spectral_centroid_5|><|pitch_6|><|code|><|c1_9|><|c2_10|><|word_end|>\n"
            + "<|word_start|>"
        #expect(prompt == expected)
    }

    @Test("Training prompt layout")
    func trainingPrompt() async throws {
        let processor = try await makeProcessor()
        let prompt = processor.getTrainingPrompt(syntheticSpeaker)
        #expect(prompt.hasPrefix("<|im_start|>\n<|text_start|>Hello world<|text_end|>\n<|audio_start|>\n<|global_features_start|><|energy_13|><|spectral_centroid_20|><|pitch_28|><|global_features_end|>\n<|word_start|>Hello"))
        #expect(prompt.hasSuffix("<|word_end|>\n<|audio_end|>\n<|im_end|>\n"))
    }

    @Test("Speaker text and input text are joined with the right separator")
    func mergeSpeakerText() async throws {
        let processor = try await makeProcessor()
        #expect(processor.mergeSpeakerText("Hi there", "Hello world") == ("Hello world. Hi there", "."))
        #expect(processor.mergeSpeakerText("Hi there", "Hello world.") == ("Hello world. Hi there", ""))
        #expect(processor.mergeSpeakerText("Hi there", "  Really?  ") == ("Really? Hi there", ""))
        #expect(processor.mergeSpeakerText("元気ですか", "こんにちは") == ("こんにちは。元気ですか", "。"))
        #expect(processor.mergeSpeakerText("元気ですか", "こんにちは。") == ("こんにちは。元気ですか", ""))
        #expect(processor.mergeSpeakerText("Hi", "") == ("Hi", ""))
    }

    @Test("Audio-code tokens are mapped back to two aligned codebooks")
    func extractAudio() async throws {
        let processor = try await makeProcessor()
        // Replace the tokenizer-derived maps with known ones: token id -> code.
        processor.c1 = [100: 0, 101: 1, 102: 2]
        processor.c2 = [200: 0, 201: 1, 202: 2]
        // Other tokens are ignored; the longer codebook is cut to the shorter one.
        let codes = processor.extractAudioFromTokens([7, 100, 200, 102, 201, 999, 101])
        #expect(codes == [[0, 2], [0, 1]])
        #expect(processor.extractAudioFromTokens([]) == [[], []])
    }
}

@Suite("Experimental: speculative sampling")
struct SpeculativeSamplingTests {

    @Test("speculativeSampling with reference-shaped inputs",
          .disabled("""
          KNOWN DEFECT, documented and left as is: Speculative.swift is experimental and not wired in. \
          With inputs shaped like the reference algorithm (draft logits [1, n, vocab], main-model logits \
          [1, n + 1, vocab], candidate ids [1, n]) it traps inside MLTensor with a broadcasting error, \
          because gathering along the vocabulary axis with [1, n] indices yields [1, n, 1, n] instead of \
          one probability per position. A trap cannot be caught, so this test is disabled; see runtime/README.md.
          """))
    func referenceShapes() async {
        let vocab = 4
        func logits(_ rows: [[Float]]) -> MLTensor {
            MLTensor(shape: [1, rows.count, vocab], scalars: rows.flatMap { $0 }.map { Foundation.log($0) }, scalarType: Float.self)
        }
        let draft = logits([[0.7, 0.1, 0.1, 0.1], [0.1, 0.7, 0.1, 0.1]])
        let main = logits([[0.7, 0.1, 0.1, 0.1], [0.1, 0.7, 0.1, 0.1], [0.01, 0.01, 0.97, 0.01]])
        let candidates = MLTensor(shape: [1, 2], scalars: [Int32(0), Int32(1)], scalarType: Int32.self)
        // Identical distributions: both candidates must be accepted, one more token sampled.
        let result = await speculativeSampling(newCandidateInputIds: candidates, candidateLogits: draft, candidateLength: 2, newLogits: main, isDoneCandidate: false)
        #expect(result.nMatches == 2)
        #expect(result.validTokens.shape == [1, 3])
    }
}
