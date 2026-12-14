#!/usr/bin/env python3
# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
import json
import sys
import os
from outetts.version.v3.prompt_processor import PromptProcessor

def main():
    if len(sys.argv) != 3:
        print("Usage: python extract_audio_test.py <model_path> <tokens_json>")
        sys.exit(1)
    
    model_path = sys.argv[1]
    tokens_json = sys.argv[2]
    
    try:
        # Parse the tokens from JSON string
        tokens = json.loads(tokens_json)
        
        # Initialize the processor
        processor = PromptProcessor(model_path)
        
        # Extract audio from tokens
        result = processor.extract_audio_from_tokens(tokens)
        
        # Return the result as JSON
        output = {
            "audio_data": result,
            "input_tokens_count": len(tokens),
            "success": True
        }
        
        print(json.dumps(output))
        
    except Exception as e:
        error_output = {
            "error": str(e),
            "success": False
        }
        print(json.dumps(error_output))
        sys.exit(1)

if __name__ == "__main__":
    main()