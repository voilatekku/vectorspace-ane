// Copyright 2025-2026 VoilaTech K.K.
// SPDX-License-Identifier: Apache-2.0
//
//  OuteTts.swift
//  VectorSpace
//
//  EXPERIMENTAL - NOT PART OF THE PUBLIC API, NOT USED BY THE LLM RUNTIME.
//
//  An OuteTTS-1.0 text-to-speech pipeline on top of `VSHelperLM`:
//  text chunker -> prompt -> LM (audio-code tokens, Neural Engine) -> quantizer (CPU)
//  -> DAC audio decoder -> 24 kHz to 44.1 kHz linear resampling -> 16-bit mono WAV.
//
//  Status: the code compiles and its pure-logic parts are unit-tested, but the end-to-end
//  text-to-speech path has no recorded output, timing or quality measurement, and no voice
//  profile ("speaker dictionary") ships with this repository. See runtime/README.md.
//

import Foundation
import CoreML
import Accelerate
import AVFoundation
import os

class OuteTts {
    private let modelPath: URL
    private let speakerDictPath: URL
    private let promptProcessor: PromptProcessor
    private let vsModel: VSHelperLM
    private let quantizer: OuteTtsQuantizer
    private let audioDecoder: OuteTtsAudioDecoder
    private let chunker: OuteTtsChunker
    private let speakerDict: [String: Any]
    
    let logger = Logger(subsystem: "VectorSpace", category: "OuteTts")
    
    init(modelPath: URL, speakerDictPath: URL) async throws {
        self.modelPath = modelPath
        self.speakerDictPath = speakerDictPath
        
        // Initialize prompt processor
        self.promptProcessor = try await PromptProcessor(tokenizerPath: modelPath)
        
        // Load speaker dictionary
        let speakerDictData = try Data(contentsOf: speakerDictPath)
        self.speakerDict = try JSONSerialization.jsonObject(with: speakerDictData) as! [String: Any]
        
        // Initialize VSHelperLM model
        let outeMeta = VSModelMeta(contextWindows: [64, 2000, 3000, 4000], decoderCount: 1, numHiddenLayers: 28, cacheSize: 1024, architecture: .qwen3, integratedHead: true)
        self.vsModel = try await VSHelperLM.fromDirectory(modelPath, meta: outeMeta)
        let stream = vsModel.loadModel()
        for try await _ in stream {}
//        vsModel.compilePrefills()
        vsModel.meta.contextWindowIndex = 1
        
        // Initialize quantizer and audio decoder
        // Note: These paths are assumed based on the test structure
        let quantizerPath = modelPath.appendingPathComponent("quantizer.mlmodelc")
        let decoderPath = modelPath.appendingPathComponent("decoderNE.mlmodelc")
        
        self.quantizer = try OuteTtsQuantizer(modelPath: quantizerPath)
        self.audioDecoder = try OuteTtsAudioDecoder(modelPath: decoderPath)
        self.chunker = OuteTtsChunker()
    }
    
    func generateAudio(for text: String, outputURL: URL) async throws -> URL {
        // Step 1: Chunk input text
        logger.debug("generateAudio")
        let chunks = chunker.chunkText(text)
        let textChunks = chunks.isEmpty ? [text] : chunks
        logger.debug("chunks \(textChunks)")
        
        // Step 2: Generate audio tokens using the language model per chunk
        var config = VSResponseConfig()
        config.samplingStrategy = .init(type: .sample, temperature: 0.4, topK: 40, topP: 0.9, minP: 0.05, repetitionPenalty: 1.1, repetitionPenaltyType: .tts)
        assert(config.validate())
        
        var combinedAudioTokens: [[Int]] = [[], []]
        for (index, chunk) in textChunks.enumerated() {
            let prompt = promptProcessor.getCompletionPrompt(chunk, speaker: speakerDict)
            logger.debug("prompt \(index + 1)")
            
            let tokenIds = promptProcessor.tokenizer.encode(text: prompt, addSpecialTokens: false)
            logger.debug("tokenIds \(index + 1)")
            
            let stream = try await vsModel.generate(fromTokenIds: tokenIds, config: config)
            var generatedTokenIds = [Int]()
            for try await tokenId in stream {
                generatedTokenIds.append(tokenId)
                logger.debug("\(generatedTokenIds.count)")
            }
            
            let audioTokens = promptProcessor.extractAudioFromTokens(generatedTokenIds)
            combinedAudioTokens[0].append(contentsOf: audioTokens[0])
            combinedAudioTokens[1].append(contentsOf: audioTokens[1])
        }
        logger.debug("combinedAudioTokens")
        
        // Step 3: Quantize audio tokens
        let quantizedTokens = try await quantizer.predict(inputIds: combinedAudioTokens)
        logger.debug("quantizedTokens")
        
        // Step 4: Decode to audio
        let audioTensor = try await audioDecoder.predict(input: quantizedTokens)
        logger.debug("audioTensor")
        
        // Step 5: Convert tensor to audio samples
        let flatTensor = audioTensor.squeezingShape()
        let shapedArray = await flatTensor.shapedArray(of: Float16.self)
        let audioSamples = Array(shapedArray.scalars).map { Float($0) }
        
        // Step 6: Resample audio from 24kHz to 44.1kHz
        let resampledAudio = OuteTtsAudioDecoder.resampleAudio(input: audioSamples, fromSampleRate: 24000, toSampleRate: 44100)
        logger.debug("resampleAudio")
        
        // Step 7: Save as WAV file
        try OuteTtsAudioDecoder.saveAudioToWAV(samples: resampledAudio, url: outputURL)
        logger.debug("saveAudioToWAV")
        
        return outputURL
    }
}

class OuteTtsAudioDecoder {
    let maxSeqLen = 2048
    private let model: MLModel
    
    public init(modelPath: URL) throws {
        self.model = try MLModel(contentsOf: modelPath)
    }
    
    func prepareInput(input: MLTensor) -> MLTensor {
        let currentShape = input.shape
        let seqLen = currentShape[2]
        
        let squeezed = input.expandingShape(at: 2)
        
        guard seqLen <= maxSeqLen else {
            fatalError("Sequence length \(seqLen) exceeds maxSeqLen \(maxSeqLen)")
        }
        
        if seqLen == maxSeqLen {
            return squeezed
        }
        
        let paddingSize = maxSeqLen - seqLen
        let paddingShape = [currentShape[0], currentShape[1], 1, paddingSize]
        let padding = MLTensor(zeros: paddingShape, scalarType: Float16.self)
        
        return MLTensor(concatenating: [squeezed, padding], alongAxis: 3)
    }
    
    func predict(input: MLTensor) async throws -> MLTensor {
        let seqLen = input.shape[2]
        let paddedInput = prepareInput(input: input)
        let inputDict = ["input": paddedInput]
        let output = try await model.prediction(from: inputDict)
        
        var outputTensors: [MLTensor] = []
        for i in 1...64 {
            let outputKey = "output\(i)"
            if let tensor = output[outputKey] {
                outputTensors.append(tensor)
            }
        }
        
        let outputTensor = MLTensor(concatenating: outputTensors, alongAxis: 3)
        let outSeqLen = seqLen * 320 - 8
        return obtainValidOutput(tensor: outputTensor, seqLen: outSeqLen)
    }
    
    func obtainValidOutput(tensor: MLTensor, seqLen: Int) -> MLTensor {
        return tensor[0..., 0..., 0..., 0..<seqLen]
    }
    
    func saveTensorToJson(tensor: MLTensor, filePath: URL) async throws {
        let flatTensor = tensor.squeezingShape()
        let shapedArray = await flatTensor.shapedArray(of: Float16.self)
        let intArray = Array(shapedArray.scalars).map { Float($0) }
        
        let jsonData = try JSONSerialization.data(withJSONObject: intArray)
        try jsonData.write(to: filePath)
    }
    
    
    static func resampleAudio(input: [Float],
                              fromSampleRate: Double,
                              toSampleRate: Double) -> [Float] {
               
               let ratio = toSampleRate / fromSampleRate
               let outputLength = Int(Double(input.count) * ratio)
               var output = [Float](repeating: 0, count: outputLength)
               
               // Simple linear interpolation resampling
               for i in 0..<outputLength {
                   let sourceIndex = Double(i) / ratio
                   let index = Int(sourceIndex)
                   let fraction = Float(sourceIndex - Double(index))
                   
                   if index < input.count - 1 {
                       // Linear interpolation between two samples
                       output[i] = input[index] * (1 - fraction) + input[index + 1] * fraction
                   } else if index < input.count {
                       output[i] = input[index]
                   }
               }
               
               return output
           }
    


    static func saveAudioToWAV(samples: [Float], url: URL, sampleRate: Double = 44100.0) throws {
        // Convert Float array to Int16 array (PCM_S 16-bit)
        let int16Samples = samples.map { sample -> Int16 in
            let clamped = max(-1.0, min(1.0, sample))
            return Int16(clamped * Float(Int16.max))
        }
        
        // Create audio format
        let audioFormat = AVAudioFormat(
            commonFormat: .pcmFormatInt16,
            sampleRate: sampleRate,
            channels: 1,
            interleaved: false
        )!
        
        // Create audio buffer
        let frameCapacity = UInt32(int16Samples.count)
        guard let buffer = AVAudioPCMBuffer(
            pcmFormat: audioFormat,
            frameCapacity: frameCapacity
        ) else {
            throw NSError(domain: "AudioError", code: -1, userInfo: [NSLocalizedDescriptionKey: "Failed to create audio buffer"])
        }
        
        buffer.frameLength = frameCapacity
        
        // Copy samples to buffer
        let channelData = buffer.int16ChannelData![0]
        for (index, sample) in int16Samples.enumerated() {
            channelData[index] = sample
        }
        
        // Create audio file
        let audioFile = try AVAudioFile(
            forWriting: url,
            settings: audioFormat.settings,
            commonFormat: .pcmFormatInt16,
            interleaved: false
        )
        
        // Write buffer to file
        try audioFile.write(from: buffer)
    }

    
}

class OuteTtsQuantizer {
    let maxSeqLen = 2048
    private let model: MLModel
    
    init(modelPath: URL) throws {
        let config = MLModelConfiguration()
        config.computeUnits = .cpuOnly
        self.model = try MLModel(contentsOf: modelPath, configuration: config)
    }
    
    func prepareInput(inputIds: [[Int]]) -> MLTensor {
        guard inputIds.count == 2 else {
            fatalError("Expected exactly 2 arrays")
        }
        
        guard let firstLen = inputIds.first?.count,
              let secondLen = inputIds.last?.count,
              firstLen == secondLen,
              firstLen <= maxSeqLen else {
            fatalError("Arrays must have equal length and be <= \(maxSeqLen)")
        }
        
        let seqLen = firstLen
        var paddedData: [Float16] = []
        
        for array in inputIds {
            let floats = array.map { Float16($0) }
            paddedData.append(contentsOf: floats)
            
            let paddingCount = maxSeqLen - seqLen
            for _ in 0..<paddingCount {
                paddedData.append(Float16(0))
            }
        }
        
        return MLTensor(paddedData, scalarType: Float16.self).reshaped(to: [1, 2, maxSeqLen])
    }
    
    func obtainValidOutput(tensor: MLTensor, seqLen: Int) -> MLTensor {
        return tensor[0..., 0..., 0..<seqLen]
    }
    
    func predict(inputIds: [[Int]]) async throws -> MLTensor {
        let inputTensor = prepareInput(inputIds: inputIds)
        let seqLen = inputIds.first?.count ?? 0
        let inputDict = ["input": inputTensor]
        let output = try await model.prediction(from: inputDict)
        let outputTensor = output["output"]!
        return obtainValidOutput(tensor: outputTensor, seqLen: seqLen)
    }
}
