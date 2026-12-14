//
//  PromptProcessor.swift
//  VectorSpace
//
//  EXPERIMENTAL - NOT PART OF THE PUBLIC API, NOT USED BY THE LLM RUNTIME.
//
//  Builds OuteTTS-1.0 prompts and maps audio-code tokens back to codebook indices.
//
//  Status: the code compiles and its pure-logic parts are unit-tested, but the end-to-end
//  text-to-speech path has no recorded output, timing or quality measurement, and no voice
//  profile ("speaker dictionary") ships with this repository. See runtime/README.md.
//
//  Derived work: Swift port of `outetts/version/v3/prompt_processor.py` from OuteTTS
//  (https://github.com/edwko/OuteTTS, Apache License 2.0). See runtime/THIRD_PARTY.md.
//

import Foundation
import Tokenizers

class PromptProcessor {
    private let specialTokens = OuteTTSSpecialTokens()
    public var tokenizer: Tokenizers.Tokenizer
    var c1: [Int: Int] = [:]
    var c2: [Int: Int] = [:]
    private let inputPrompt = "{bos}\n{text_start}{text}{text_end}\n{audio_start}\n"
    private let globalFeatures = "{fs}{codes}{fe}\n"
    
    init(tokenizerPath: URL) async throws {
        tokenizer = try await AutoTokenizer.from(modelFolder: tokenizerPath)
        await getAudioTokenMap()
    }
    
    private func getAudioTokenMapSync() {
        var tempC1: [(Int, Int)] = []
        var tempC2: [(Int, Int)] = []
        
        for i in 0..<1025 {
            let c1Token = OuteTTSSpecialTokens.c1.replacingOccurrences(of: "{}", with: String(i))
            let c2Token = OuteTTSSpecialTokens.c2.replacingOccurrences(of: "{}", with: String(i))
            
            let c1Encoded = tokenizer.encode(text: c1Token, addSpecialTokens: false)
            let c2Encoded = tokenizer.encode(text: c2Token, addSpecialTokens: false)
            
            if !c1Encoded.isEmpty {
                tempC1.append((c1Encoded[0], i))
            }
            if !c2Encoded.isEmpty {
                tempC2.append((c2Encoded[0], i))
            }
        }
        
        
        c1 = Dictionary(tempC1, uniquingKeysWith: { first, _ in first })
        c2 = Dictionary(tempC2, uniquingKeysWith: { first, _ in first })
    }
    
    private func getAudioTokenMap(numberOfThreads: Int = 4) async {
        let totalRange = 0..<1025
        let chunkSize = (totalRange.count + numberOfThreads - 1) / numberOfThreads
        
        async let (tempC1, tempC2) = await withTaskGroup(of: ([(Int, Int)], [(Int, Int)]).self) { group in
            for threadIndex in 0..<numberOfThreads {
                let start = threadIndex * chunkSize
                let end = min(start + chunkSize, totalRange.count)
                
                group.addTask { [weak self] in
                    guard let self = self else { return ([], []) }
                    
                    var localC1: [(Int, Int)] = []
                    var localC2: [(Int, Int)] = []
                    
                    for i in start..<end {
                        let c1Token = OuteTTSSpecialTokens.c1.replacingOccurrences(of: "{}", with: String(i))
                        let c2Token = OuteTTSSpecialTokens.c2.replacingOccurrences(of: "{}", with: String(i))
                        
                        let c1Encoded = self.tokenizer.encode(text: c1Token, addSpecialTokens: false)
                        let c2Encoded = self.tokenizer.encode(text: c2Token, addSpecialTokens: false)
                        
                        if !c1Encoded.isEmpty {
                            localC1.append((c1Encoded[0], i))
                        }
                        if !c2Encoded.isEmpty {
                            localC2.append((c2Encoded[0], i))
                        }
                    }
                    
                    return (localC1, localC2)
                }
            }
            
            var combinedC1: [(Int, Int)] = []
            var combinedC2: [(Int, Int)] = []
            
            for await (partialC1, partialC2) in group {
                combinedC1.append(contentsOf: partialC1)
                combinedC2.append(contentsOf: partialC2)
            }
            
            return (combinedC1, combinedC2)
        }
        
        c1 = await Dictionary(tempC1, uniquingKeysWith: { first, _ in first })
        c2 = await Dictionary(tempC2, uniquingKeysWith: { first, _ in first })
    }
    
    private func getFeatures(_ features: [String: Any]) -> [String] {
        let energy = features["energy"] as? Double ?? 0
        let spectralCentroid = features["spectral_centroid"] as? Double ?? 0
        let pitch = features["pitch"] as? Double ?? 0
        
        // Format as int if it has no fractional part
        let energyString = energy.truncatingRemainder(dividingBy: 1) == 0 ?
            String(Int(energy)) : String(energy)
        
        let spectralCentroidString = spectralCentroid.truncatingRemainder(dividingBy: 1) == 0 ?
            String(Int(spectralCentroid)) : String(spectralCentroid)
        
        let pitchString = pitch.truncatingRemainder(dividingBy: 1) == 0 ?
            String(Int(pitch)) : String(pitch)
        
        return [
            "<|energy_\(energyString)|>",
            "<|spectral_centroid_\(spectralCentroidString)|>",
            "<|pitch_\(pitchString)|>"
        ]
    }
    
    private func getGlobalFeatures(_ features: [String: Any]) -> String {
        return globalFeatures.replacingOccurrences(of: "{fs}", with: OuteTTSSpecialTokens.globalFeaturesStart)
            .replacingOccurrences(of: "{codes}", with: getFeatures(features).joined())
            .replacingOccurrences(of: "{fe}", with: OuteTTSSpecialTokens.globalFeaturesEnd)
    }
    
    private func createCodes(_ words: [[String: Any]]) -> String {
        var codes: [String] = []
        
        for word in words {
            guard let wordText = word["word"] as? String,
                  let duration = word["duration"] as? Double,
                  let features = word["features"] as? [String: Any],
                  let c1Array = word["c1"] as? [Int],
                  let c2Array = word["c2"] as? [Int] else {
                continue
            }
            
            var wordString = wordText + OuteTTSSpecialTokens.features + OuteTTSSpecialTokens.time.replacingOccurrences(of: "{:.2f}", with: String(format: "%.2f", duration))
            wordString += getFeatures(features).joined()
            
            var pairs: [String] = []
            let minLength = min(c1Array.count, c2Array.count)
            
            for idx in 0..<minLength {
                let c1Token = OuteTTSSpecialTokens.c1.replacingOccurrences(of: "{}", with: String(c1Array[idx]))
                let c2Token = OuteTTSSpecialTokens.c2.replacingOccurrences(of: "{}", with: String(c2Array[idx]))
                pairs.append(c1Token + c2Token)
            }
            
            wordString += OuteTTSSpecialTokens.code + pairs.joined()
            codes.append(OuteTTSSpecialTokens.wordStart + wordString + OuteTTSSpecialTokens.wordEnd)
        }
        return codes.joined(separator: "\n")
    }
    
    private func initPrompt(_ text: String) -> String {
        return inputPrompt.replacingOccurrences(of: "{bos}", with: OuteTTSSpecialTokens.bos)
            .replacingOccurrences(of: "{text_start}", with: OuteTTSSpecialTokens.textStart)
            .replacingOccurrences(of: "{text}", with: text)
            .replacingOccurrences(of: "{text_end}", with: OuteTTSSpecialTokens.textEnd)
            .replacingOccurrences(of: "{audio_start}", with: OuteTTSSpecialTokens.audioStart)
    }
    
    private func getSeparator(_ text: String) -> String {
        let hasHiragana = text.unicodeScalars.contains { $0.value >= 0x3040 && $0.value <= 0x309f }
        let hasKatakana = text.unicodeScalars.contains { $0.value >= 0x30a0 && $0.value <= 0x30ff }
        let hasHan = text.unicodeScalars.contains { $0.value >= 0x4e00 && $0.value <= 0x9fff }
        let hasHangul = text.unicodeScalars.contains { $0.value >= 0xac00 && $0.value <= 0xd7af }
        
        if hasHiragana || hasKatakana || hasHan {
            return "。"
        } else if hasHangul {
            return ". "
        } else {
            return ". "
        }
    }
    
    func mergeSpeakerText(_ inputText: String, _ speakerText: String) -> (String, String) {
        let trimmedSpeakerText = speakerText.trimmingCharacters(in: .whitespacesAndNewlines)
        let separator = getSeparator(trimmedSpeakerText)
        
        let allowedEnds: [String]
        if separator == "。" {
            allowedEnds = ["。", "？", "！", "?", "!"]
        } else {
            allowedEnds = [".", "?", "!"]
        }
        
        var rs = ""
        if !trimmedSpeakerText.isEmpty {
            let lastChar = String(trimmedSpeakerText.suffix(1))
            if !allowedEnds.contains(lastChar) {
                rs = separator
            } else {
                if separator != "。" {
                    rs = " "
                }
            }
        }
        
        let output = trimmedSpeakerText + rs + inputText.trimmingCharacters(in: .whitespacesAndNewlines)
        return (output, rs.trimmingCharacters(in: .whitespacesAndNewlines))
    }
    
    private func textNormalizations(_ text: String) -> String {
        var normalizedText = text
        
        normalizedText = normalizedText.precomposedStringWithCanonicalMapping
        
        normalizedText = normalizedText.replacingOccurrences(of: "…", with: "...")
        normalizedText = normalizedText.replacingOccurrences(of: #"\.{2,}"#, with: "...", options: .regularExpression)
        
        normalizedText = normalizedText.replacingOccurrences(of: #"[""„‟«»]"#, with: "\"", options: .regularExpression)
        normalizedText = normalizedText.replacingOccurrences(of: #"[''‛‹›`´]"#, with: "'", options: .regularExpression)
        
        normalizedText = normalizedText.replacingOccurrences(of: #"[–—―−‐]"#, with: "-", options: .regularExpression)
        normalizedText = normalizedText.replacingOccurrences(of: #"-{2,}"#, with: "-", options: .regularExpression)
        
        normalizedText = normalizedText.replacingOccurrences(of: #"[\x00-\x1F\x7F-\x9F\u00AD\u200B-\u200D\uFEFF]"#, with: "", options: .regularExpression)
        
        normalizedText = normalizedText.replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
        
        normalizedText = normalizedText.replacingOccurrences(of: #"\s+([,.?!:;])"#, with: "$1", options: .regularExpression)
        normalizedText = normalizedText.replacingOccurrences(of: #"([,.?!:;])(?=[^\s,.?!:;])"#, with: "$1 ", options: .regularExpression)
        normalizedText = normalizedText.replacingOccurrences(of: #"(\w)\s+'\s*(\w)"#, with: "$1'$2", options: .regularExpression)
        normalizedText = normalizedText.replacingOccurrences(of: #"(\w)\s+'\s*([,.?!:;\s]|$)"#, with: "$1'$2", options: .regularExpression)
        
        normalizedText = normalizedText.replacingOccurrences(of: #"(\w)\s*'\s*([tsdmreSNTDMRE])\b"#, with: "$1'$2", options: [.regularExpression, .caseInsensitive])
        
        normalizedText = normalizedText.replacingOccurrences(of: #"([?!])\1+"#, with: "$1", options: .regularExpression)
        
        normalizedText = normalizedText.replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
        normalizedText = normalizedText.replacingOccurrences(of: "\"", with: "").trimmingCharacters(in: .whitespacesAndNewlines)
        
        return normalizedText
    }
    
    func getCompletionPrompt(_ text: String, speaker: [String: Any]? = nil) -> String {
        let normalizedText = textNormalizations(text)
        var finalText = normalizedText
        var codes = ""
        
        if let speaker = speaker {
            let speakerText = speaker["text"] as? String ?? ""
            let (mergedText, separator) =  mergeSpeakerText(normalizedText, speakerText)
            finalText = mergedText
            
            if var words = speaker["words"] as? [[String: Any]], !words.isEmpty {
                words[words.count - 1]["word"] = (words[words.count - 1]["word"] as? String ?? "") + separator
                codes = createCodes(words)
            }
        }
        
        var prompt = initPrompt(finalText)
        
        if speaker != nil {
            prompt += codes + "\n" + OuteTTSSpecialTokens.wordStart
        }
        
        return prompt
    }
    
    func getTrainingPrompt(_ speaker: [String: Any]) -> String {
        let speakerText = speaker["text"] as? String ?? ""
        let normalizedText = textNormalizations(speakerText)
        let words = speaker["words"] as? [[String: Any]] ?? []
        let globalFeatures = speaker["global_features"] as? [String: Any] ?? [:]
        
        var prompt = initPrompt(normalizedText)
        prompt += getGlobalFeatures(globalFeatures)
        prompt += createCodes(words)
        prompt += "\n" + OuteTTSSpecialTokens.audioEnd + "\n" + OuteTTSSpecialTokens.eos + "\n"
        
        return prompt
    }
    
    public func extractAudioFromTokens(_ tokens: [Int]) -> [[Int]] {
        let codebook1 = tokens.compactMap { c1[$0] }
        let codebook2 = tokens.compactMap { c2[$0] }
        let minLength = min(codebook1.count, codebook2.count)
        
        return [
            Array(codebook1.prefix(minLength)),
            Array(codebook2.prefix(minLength))
        ]
    }
}
