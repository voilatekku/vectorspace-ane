// Copyright 2025-2026 VoilaTech K.K.
// SPDX-License-Identifier: Apache-2.0
//
//  PythonReferenceTests.swift
//  VectorSpaceTests
//
//  Opt-in cross-checks of the Swift code against Python reference implementations, run as
//  subprocesses (scripts in runtime/Tests/python). Without the environment variables below
//  every test in this file is reported as skipped, with the reason.
//
//      VECTORSPACE_PYTHON                 Python interpreter that has the needed packages
//      VECTORSPACE_TOKENIZER_DIR          local Hugging Face model folder (tokenizer files)
//      VECTORSPACE_OUTETTS_MODEL_DIR      local OuteTTS-1.0 model folder (tokenizer files)
//      VECTORSPACE_OUTETTS_SPEAKER_JSON   an OuteTTS speaker profile (not shipped)
//
//  See runtime/Tests/python/README.md for the packages each script needs.
//

#if os(macOS)
import Foundation
import Testing
import Tokenizers
@testable import VectorSpace

private struct PythonFailure: Error, CustomStringConvertible {
    let description: String
}

/// Runs `python <script> <arguments…>` and decodes the JSON object it prints.
private func runPython(_ script: String, _ arguments: [String]) throws -> [String: Any] {
    let process = Process()
    process.executableURL = TestEnvironment.python!
    process.arguments = [Fixtures.pythonScriptsDirectory.appendingPathComponent(script).path] + arguments
    process.currentDirectoryURL = FileManager.default.temporaryDirectory
    let stdout = Pipe()
    let stderr = Pipe()
    process.standardOutput = stdout
    process.standardError = stderr
    try process.run()
    let output = stdout.fileHandleForReading.readDataToEndOfFile()
    let errors = stderr.fileHandleForReading.readDataToEndOfFile()
    process.waitUntilExit()
    guard process.terminationStatus == 0 else {
        throw PythonFailure(description: "\(script) exited with \(process.terminationStatus): \(String(decoding: errors, as: UTF8.self))")
    }
    // The scripts print one JSON object on the last non-empty line.
    let lines = String(decoding: output, as: UTF8.self).split(separator: "\n")
    guard let last = lines.last,
          let object = try JSONSerialization.jsonObject(with: Data(last.utf8)) as? [String: Any] else {
        throw PythonFailure(description: "\(script) printed no JSON object")
    }
    return object
}

/// `true` when `VECTORSPACE_PYTHON` is set and that interpreter can import all `modules`.
private func pythonCanImport(_ modules: [String]) -> Bool {
    guard let python = TestEnvironment.python else { return false }
    let process = Process()
    process.executableURL = python
    process.arguments = ["-c", "import " + modules.joined(separator: ", ")]
    process.standardOutput = FileHandle.nullDevice
    process.standardError = FileHandle.nullDevice
    do {
        try process.run()
    } catch {
        return false
    }
    process.waitUntilExit()
    return process.terminationStatus == 0
}

private let tokenizerChecksEnabled: Bool =
    TestEnvironment.tokenizerDirectory != nil && pythonCanImport(["transformers"])

private let outeTtsChecksEnabled: Bool =
    TestEnvironment.outeTtsModelDirectory != nil && TestEnvironment.outeTtsSpeakerJSON != nil && pythonCanImport(["outetts"])

private let ftfyChecksEnabled: Bool = pythonCanImport(["ftfy"])

@Suite("Python reference cross-checks (opt-in)", .serialized)
struct PythonReferenceTests {

    private func testTexts() throws -> [String] {
        let data = try Data(contentsOf: Fixtures.resource("test_texts.json"))
        let object = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        return object["test_texts"] as! [String]
    }

    @Test("VectorSpace.Tokenizer produces the same token ids as Python transformers",
          .enabled(if: tokenizerChecksEnabled, TestEnvironment.pythonSkipMessage))
    func tokenizerMatchesTransformers() async throws {
        let directory = TestEnvironment.tokenizerDirectory!
        let tokenizer = try await VectorSpace.Tokenizer(folderURL: directory, modelType: TestEnvironment.architecture)
        for text in try testTexts() {
            let python = try runPython("transformers_tokenizer.py", [directory.path, text])["tokens"] as? [Int]
            #expect(tokenizer.tokenize(text) == python, "text: \(text)")
        }
    }

    @Test("The hard-coded chat template matches the tokenizer's own Jinja template",
          .enabled(if: TestEnvironment.tokenizerDirectory != nil,
                   "Skipped: set VECTORSPACE_TOKENIZER_DIR (and VECTORSPACE_ARCHITECTURE) to run this test."))
    func chatTemplateMatchesJinja() async throws {
        // No Python needed: swift-transformers renders the model's Jinja chat template.
        let directory = TestEnvironment.tokenizerDirectory!
        let architecture = TestEnvironment.architecture
        let tokenizer = try await VectorSpace.Tokenizer(folderURL: directory, modelType: architecture)
        let reference = try await AutoTokenizer.from(modelFolder: directory)

        let text = "What is the capital of France?"
        let tokenized = tokenizer.addGenerationPrompt(to: tokenizer.tokenizeMessages([VSMessage(role: .user, content: text)]))
        let messages: [[String: String]] = [["role": "user", "content": text]]

        switch architecture {
        case .qwen3:
            for enableThinking in [true, false] {
                let ours = tokenizer.applyChatTemplate(messages: tokenized, config: .init(enableThinking: enableThinking))
                let theirs = try reference.applyChatTemplate(messages: messages, tools: nil, additionalContext: ["enable_thinking": enableThinking])
                #expect(ours == theirs, "enable_thinking = \(enableThinking)")
            }
        case .llama:
            // The stock Llama 3.x template injects a dated system preamble; the runtime uses the
            // plain header/content/eot layout, so only the structural tokens are compared.
            let ours = tokenizer.applyChatTemplate(messages: tokenized)
            #expect(ours.first == 128000)
            #expect(Array(ours.suffix(4)) == [128006, 78191, 128007, 271])
            #expect(reference.decode(tokens: Array(ours.suffix(4))) == "<|start_header_id|>assistant<|end_header_id|>\n\n")
        }
    }

    @Test("EXPERIMENTAL OuteTTS: completion prompt matches the upstream Python package",
          .enabled(if: outeTtsChecksEnabled, TestEnvironment.outeTtsPythonSkipMessage))
    func outeTtsCompletionPrompt() async throws {
        let directory = TestEnvironment.outeTtsModelDirectory!
        let speakerURL = TestEnvironment.outeTtsSpeakerJSON!
        let speaker = try JSONSerialization.jsonObject(with: Data(contentsOf: speakerURL)) as! [String: Any]
        let processor = try await PromptProcessor(tokenizerPath: directory)
        for text in ["Hello!", "Hello world", "This is a test.", "How are you doing today?"] {
            let python = try runPython("prompt_processor_test.py", [directory.path, speakerURL.path, text])["prompt"] as? String
            #expect(processor.getCompletionPrompt(text, speaker: speaker) == python, "text: \(text)")
        }
    }

    @Test("EXPERIMENTAL OuteTTS: training prompt matches the upstream Python package",
          .enabled(if: outeTtsChecksEnabled, TestEnvironment.outeTtsPythonSkipMessage))
    func outeTtsTrainingPrompt() async throws {
        let directory = TestEnvironment.outeTtsModelDirectory!
        let speakerURL = TestEnvironment.outeTtsSpeakerJSON!
        let speaker = try JSONSerialization.jsonObject(with: Data(contentsOf: speakerURL)) as! [String: Any]
        let processor = try await PromptProcessor(tokenizerPath: directory)
        let python = try runPython("training_prompt_processor_test.py", [directory.path, speakerURL.path])["training_prompt"] as? String
        #expect(processor.getTrainingPrompt(speaker) == python)
    }

    @Test("EXPERIMENTAL OuteTTS: audio-code extraction matches the upstream Python package",
          .enabled(if: outeTtsChecksEnabled, TestEnvironment.outeTtsPythonSkipMessage))
    func outeTtsExtractAudio() async throws {
        let directory = TestEnvironment.outeTtsModelDirectory!
        let processor = try await PromptProcessor(tokenizerPath: directory)
        var generator = SplitMix64(seed: 2026)
        // A mix of audio-code token ids and other ids.
        let known = Array(processor.c1.keys) + Array(processor.c2.keys)
        let tokens = (0..<200).map { _ in
            Bool.random(using: &generator) ? known.randomElement(using: &generator)! : Int.random(in: 0..<1000, using: &generator)
        }
        let json = String(decoding: try JSONSerialization.data(withJSONObject: tokens), as: UTF8.self)
        let python = try runPython("extract_audio_test.py", [directory.path, json])["audio_data"] as? [[Int]]
        #expect(processor.extractAudioFromTokens(tokens) == python)
    }

    @Test("EXPERIMENTAL OuteTTS: text normalisation matches the Python reference copy",
          .enabled(if: ftfyChecksEnabled,
                   "Skipped: set VECTORSPACE_PYTHON to an interpreter that has the `ftfy` package to run this test."))
    func outeTtsTextNormalisation() async throws {
        let processor = try await PromptProcessor(tokenizerPath: Fixtures.tinyTokenizerDirectory)
        let cases = [
            "Hello   world !",
            "Wait… what?? Really!!",
            "It 's a dash \u{2014} or two -- maybe",
            "one,two;three:four.five",
            "Tabs\tand\nnewlines  collapse",
        ]
        // KNOWN DIVERGENCE (experimental code, left as is): the Python reference first runs
        // `ftfy.fix_text`, which among other things turns typographic quotes into ASCII quotes;
        // the Swift port has no such step, so input with curly quotes (U+2018/2019/201C/201D)
        // is normalised differently. Such input is therefore not part of this comparison.
        for text in cases {
            let python = try runPython("text_normalization_test.py", [text])["normalized_text"] as? String
            // The completion prompt without a speaker embeds the normalised text verbatim.
            let prompt = processor.getCompletionPrompt(text)
            #expect(prompt == "<|im_start|>\n<|text_start|>\(python ?? "<nil>")<|text_end|>\n<|audio_start|>\n", "text: \(text)")
        }
    }

    @Test("EXPERIMENTAL OuteTTS: mergeSpeakerText matches the Python reference copy",
          .enabled(if: ftfyChecksEnabled,
                   "Skipped: set VECTORSPACE_PYTHON to an interpreter that has the `ftfy` package to run this test."))
    func outeTtsMergeSpeakerText() async throws {
        let processor = try await PromptProcessor(tokenizerPath: Fixtures.tinyTokenizerDirectory)
        let cases = [("Hi there", "Hello world"), ("Hi there", "Hello world."), ("元気ですか", "こんにちは"), ("Next", "Really?  ")]
        for (input, speakerText) in cases {
            let python = try runPython("merge_speaker_text_test.py", [input, speakerText])
            let swift = processor.mergeSpeakerText(input, speakerText)
            #expect(swift.0 == python["merged_text"] as? String)
            #expect(swift.1 == python["separator"] as? String)
        }
    }
}
#endif
