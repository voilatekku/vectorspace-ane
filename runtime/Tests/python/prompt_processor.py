#!/usr/bin/env python3
# Dependency-light reference copy of the OuteTTS v3 prompt processor, used by
# merge_speaker_text_test.py and text_normalization_test.py to cross-check the Swift port
# (runtime/Sources/VectorSpace/Experimental/OuteTts/PromptProcessor.swift).
#
# Derived from OuteTTS (https://github.com/edwko/OuteTTS), files
# `outetts/version/v3/prompt_processor.py` and `outetts/version/v3/tokens.py`,
# licensed under the Apache License, Version 2.0. The upstream files carry no licence header.
# Modifications relative to upstream: the tokenizer-dependent parts are removed, the
# `SpecialTokens` dataclass is inlined, `save_codes_to_json` (a debugging aid) and a
# command-line entry point are added. See runtime/THIRD_PARTY.md.
import sys
import json
import re
import unicodedata
import ftfy
from dataclasses import dataclass, asdict
from typing import Dict

@dataclass
class SpecialTokens:
    """
    Dataclass containing special tokens used for text and audio processing.
    """
    bos: str = "<|im_start|>"
    eos: str = "<|im_end|>"
    c1: str = "<|c1_{}|>"
    c2: str = "<|c2_{}|>"
    text_start: str = "<|text_start|>"
    text_end: str = "<|text_end|>"
    voice_characteristic_start: str = "<|voice_characteristic_start|>"
    voice_characteristic_end: str = "<|voice_characteristic_end|>"
    emotion_start: str = "<|emotion_start|>"
    emotion_end: str = "<|emotion_end|>"
    audio_start: str = "<|audio_start|>"
    audio_end: str = "<|audio_end|>"
    time: str = "<|t_{:.2f}|>"
    code: str = "<|code|>"
    energy: str = "<|energy_{}|>"
    spectral_centroid: str = "<|spectral_centroid_{}|>"
    pitch: str = "<|pitch_{}|>"
    word_start: str = "<|word_start|>"
    word_end: str = "<|word_end|>"
    features: str = "<|features|>"
    global_features_start: str = "<|global_features_start|>"
    global_features_end: str = "<|global_features_end|>"

    def to_dict(self) -> Dict[str, str]:
        """Convert the dataclass instance to a dictionary using asdict."""
        return asdict(self)

class PromptProcessor:
    def __init__(self, tokenizer_path: str = None):
        self.special_tokens = SpecialTokens()
        self.input_prompt = "{bos}\n{text_start}{text}{text_end}\n{audio_start}\n"
        self.global_features = "{fs}{codes}{fe}\n"

    def get_features(self, f: dict):
        features = {
            "energy": f.get("energy", 0),
            "spectral_centroid": f.get("spectral_centroid", 0),
            "pitch": f.get("pitch", 0)
        }
        return [f"<|{k}_{v}|>" for k,v in features.items()]
    
    def get_global_features(self, f: dict):
        return self.global_features.format(
            fs=self.special_tokens.global_features_start,
            codes="".join(self.get_features(f)),
            fe=self.special_tokens.global_features_end
        )

    def create_codes(self, words: dict):
        codes = []
        for i in words:
            word = i['word'] + self.special_tokens.features + self.special_tokens.time.format(i['duration'])
            word += "".join(self.get_features(i['features']))
            pairs = []

            for idx in range(len(i['c1'])):
                c1 = self.special_tokens.c1.format(i['c1'][idx])
                c2 = self.special_tokens.c2.format(i['c2'][idx])
                pairs.append(
                    f"{c1}{c2}"
                )

            word += self.special_tokens.code + "".join(pairs) 
            codes.append(self.special_tokens.word_start + word + self.special_tokens.word_end)

        return "\n".join(codes)

    def save_codes_to_json(self, codes: str, filename: str = "codes_output.json"):
        data = {
            "codes": codes,
            "timestamp": json.dumps(None)
        }
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _init_prompt(self, text):
        return self.input_prompt.format(
            bos=self.special_tokens.bos,
            text_start=self.special_tokens.text_start,
            text=text,
            text_end=self.special_tokens.text_end,
            audio_start=self.special_tokens.audio_start
        )

    def _get_separator(self, text: str) -> str:
        has_hiragana = any('\u3040' <= c <= '\u309f' for c in text)
        has_katakana = any('\u30a0' <= c <= '\u30ff' for c in text)
        has_han = any('\u4e00' <= c <= '\u9fff' for c in text)
        has_hangul = any('\uac00' <= c <= '\ud7af' for c in text)
        
        if has_hiragana or has_katakana or has_han:
            return "。"
        elif has_hangul:
            return ". "
        else:
            return ". "
    
    def merge_speaker_text(self, input_text: str, speaker_text: str) -> tuple:
        speaker_text = speaker_text.strip()
        separator = self._get_separator(speaker_text)
        
        # Determine allowed endings based on the separator
        if separator == "。":
            allowed_ends = ['。', '？', '！', '?', '!']
        else:
            allowed_ends = ['.', '?', '!']

        rs = ""
        if speaker_text:
            last_char = speaker_text[-1]
            if last_char not in allowed_ends:
                rs = separator
            else:
                if separator != "。":
                    rs = " "

        output = speaker_text.strip() + rs + input_text.strip()
        
        return output, rs.strip()
    
    def text_normalizations(self, text: str) -> str:
        if not isinstance(text, str):
            return str(text) if text is not None else ""

        text = ftfy.fix_text(text)
        text = unicodedata.normalize('NFKC', text)
        text = text.replace("…", "...")
        text = re.sub(r'\.{2,}', '...', text)
        text = re.sub(r'[""„‟«»]', '"', text)
        text = re.sub(r"[''‛‹›`´]", "'", text)
        text = re.sub(r'[–—―−‐]', '-', text)
        text = re.sub(r'-{2,}', '-', text)
        text = re.sub(r'[\x00-\x1F\x7F-\x9F\u00AD\u200B-\u200D\uFEFF]', '', text)
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\s+([,.?!:;])', r'\1', text)
        text = re.sub(r'([,.?!:;])(?=[^\s,.?!:;])', r'\1 ', text)
        text = re.sub(r"(\w)\s+'\s*(\w)", r"\1'\2", text)
        text = re.sub(r"(\w)\s+'\s*([,.?!:;\s]|$)", r"\1'\2", text)
        text = re.sub(r"(\w)\s*'\s*([tsdmreSNTDMRE])\b", r"\1'\2", text, flags=re.IGNORECASE)
        text = re.sub(r'([?!])\1+', r'\1', text)
        text = re.sub(r'\s+', ' ', text)
        text = text.replace('"',"").strip()
        return text

    def get_completion_prompt(self, text: str, speaker: dict = None):
        text = self.text_normalizations(text)
        
        if speaker is not None:
            text, separator = self.merge_speaker_text(text, speaker["text"])
            speaker["words"][-1]['word'] += separator
            codes = self.create_codes(speaker["words"])
            self.save_codes_to_json(codes)
        
        prompt = self._init_prompt(text)

        if speaker is not None:
            prompt += codes + "\n" + self.special_tokens.word_start

        return prompt

def main():
    if len(sys.argv) != 3:
        print("Usage: python prompt_processor.py <text> <speaker_json>")
        sys.exit(1)
    
    text = sys.argv[1]
    speaker_json = sys.argv[2]
    
    # Parse speaker data if provided
    speaker = None
    if speaker_json != "null":
        try:
            speaker = json.loads(speaker_json)
        except json.JSONDecodeError:
            print(f"Error: Invalid JSON in speaker data: {speaker_json}")
            sys.exit(1)
    
    processor = PromptProcessor()
    prompt = processor.get_completion_prompt(text, speaker)
    
    result = {
        "prompt": prompt
    }
    
    print(json.dumps(result))

if __name__ == "__main__":
    main()