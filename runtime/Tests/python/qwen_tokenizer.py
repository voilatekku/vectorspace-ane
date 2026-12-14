#!/usr/bin/env python3
# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0

import sys
import json
import os
from transformers import Qwen2Tokenizer

def main():
    if len(sys.argv) != 3:
        print("Usage: python qwen_tokenizer.py <tokenizer_json_path> <text>", file=sys.stderr)
        sys.exit(1)
    
    tokenizer_path = sys.argv[1]
    text = sys.argv[2]
    tokenizer = Qwen2Tokenizer.from_pretrained(tokenizer_path)
    
    # Tokenize the text
    tokens = tokenizer.encode(text, add_special_tokens=False)
    
    # Output tokens as JSON
    result = {
        "tokens": tokens,
        "text": text
    }
    
    print(json.dumps(result))


if __name__ == "__main__":
    main()