#!/usr/bin/env python3
# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0

import sys
import json
from prompt_processor import PromptProcessor

def main():
    if len(sys.argv) != 2:
        print("Usage: python text_normalization_test.py <text>")
        sys.exit(1)
    
    text = sys.argv[1]
    
    processor = PromptProcessor()
    normalized_text = processor.text_normalizations(text)
    
    result = {
        "normalized_text": normalized_text
    }
    
    print(json.dumps(result))

if __name__ == "__main__":
    main()