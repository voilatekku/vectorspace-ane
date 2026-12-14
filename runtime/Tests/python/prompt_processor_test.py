#!/usr/bin/env python3
# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
import json
import sys
import os
from outetts.version.v3.prompt_processor import PromptProcessor

def main():
    if len(sys.argv) != 4:
        print("Usage: python prompt_processor_test.py <model_path> <speaker_dict_path> <input_text>")
        sys.exit(1)
    
    model_path = sys.argv[1]
    speaker_dict_path = sys.argv[2]
    input_text = sys.argv[3]
    
    try:
        # Load the speaker dictionary from the JSON file
        with open(speaker_dict_path, 'r') as f:
            speaker_dict = json.load(f)
        
        # Initialize the processor
        processor = PromptProcessor(model_path)
        
        # Get the completion prompt
        result = processor.get_completion_prompt(input_text, speaker=speaker_dict)
        
        # Return the result as JSON
        output = {
            "prompt": result,
            "input_text": input_text,
            "success": True
        }
        
        print(json.dumps(output))
        
    except Exception as e:
        error_output = {
            "error": str(e),
            "input_text": input_text,
            "success": False
        }
        print(json.dumps(error_output))
        sys.exit(1)

if __name__ == "__main__":
    main()