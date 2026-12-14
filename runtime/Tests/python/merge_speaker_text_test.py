#!/usr/bin/env python3
# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
import sys
import json
from prompt_processor import PromptProcessor

def main():
    if len(sys.argv) != 3:
        print("Usage: python merge_speaker_text_test.py <input_text> <speaker_text>")
        sys.exit(1)
    
    input_text = sys.argv[1]
    speaker_text = sys.argv[2]
    
    processor = PromptProcessor()
    merged_text, separator = processor.merge_speaker_text(input_text, speaker_text)
    
    result = {
        "merged_text": merged_text,
        "separator": separator
    }
    
    print(json.dumps(result))

if __name__ == "__main__":
    main()