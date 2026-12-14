#!/usr/bin/env python3
# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
import json
import sys
import os
from outetts.version.v3.prompt_processor import PromptProcessor

def main():
    if len(sys.argv) != 3:
        print("Usage: python training_prompt_processor_test.py <model_path> <speaker_dict_path>")
        sys.exit(1)
    
    model_path = sys.argv[1]
    speaker_dict_path = sys.argv[2]
    
    try:
        # Load the speaker dictionary from the JSON file
        with open(speaker_dict_path, 'r') as f:
            speaker_dict = json.load(f)
        
        # Initialize the processor
        processor = PromptProcessor(model_path)
        
        # Get the training prompt
        result = processor.get_training_prompt(speaker=speaker_dict)
        
        # Return the result as JSON
        output = {
            "training_prompt": result,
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