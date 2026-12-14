//
//  SpecialTokens.swift
//  VectorSpace
//
//  EXPERIMENTAL - NOT PART OF THE PUBLIC API, NOT USED BY THE LLM RUNTIME.
//
//  The special-token strings of the OuteTTS-1.0 prompt format.
//
//  Status: the code compiles and its pure-logic parts are unit-tested, but the end-to-end
//  text-to-speech path has no recorded output, timing or quality measurement, and no voice
//  profile ("speaker dictionary") ships with this repository. See runtime/README.md.
//
//  Derived work: Swift port of the `SpecialTokens` dataclass of OuteTTS
//  (https://github.com/edwko/OuteTTS, `outetts/version/v3/tokens.py`, Apache License 2.0).
//  See runtime/THIRD_PARTY.md.
//

import Foundation

struct OuteTTSSpecialTokens {
    static let bos = "<|im_start|>"
    static let eos = "<|im_end|>"
    static let c1 = "<|c1_{}|>"
    static let c2 = "<|c2_{}|>"
    static let textStart = "<|text_start|>"
    static let textEnd = "<|text_end|>"
    static let voiceCharacteristicStart = "<|voice_characteristic_start|>"
    static let voiceCharacteristicEnd = "<|voice_characteristic_end|>"
    static let emotionStart = "<|emotion_start|>"
    static let emotionEnd = "<|emotion_end|>"
    static let audioStart = "<|audio_start|>"
    static let audioEnd = "<|audio_end|>"
    static let time = "<|t_{:.2f}|>"
    static let code = "<|code|>"
    static let energy = "<|energy_{}|>"
    static let spectralCentroid = "<|spectral_centroid_{}|>"
    static let pitch = "<|pitch_{}|>"
    static let wordStart = "<|word_start|>"
    static let wordEnd = "<|word_end|>"
    static let features = "<|features|>"
    static let globalFeaturesStart = "<|global_features_start|>"
    static let globalFeaturesEnd = "<|global_features_end|>"
    
    static func toDictionary() -> [String: String] {
        return [
            "bos": bos,
            "eos": eos,
            "c1": c1,
            "c2": c2,
            "textStart": textStart,
            "textEnd": textEnd,
            "voiceCharacteristicStart": voiceCharacteristicStart,
            "voiceCharacteristicEnd": voiceCharacteristicEnd,
            "emotionStart": emotionStart,
            "emotionEnd": emotionEnd,
            "audioStart": audioStart,
            "audioEnd": audioEnd,
            "time": time,
            "code": code,
            "energy": energy,
            "spectralCentroid": spectralCentroid,
            "pitch": pitch,
            "wordStart": wordStart,
            "wordEnd": wordEnd,
            "features": features,
            "globalFeaturesStart": globalFeaturesStart,
            "globalFeaturesEnd": globalFeaturesEnd
        ]
    }
}