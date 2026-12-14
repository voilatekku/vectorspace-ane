#!/usr/bin/env python3
import argparse
import sys
import os
import warnings
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr
import io

# Suppress all warnings
warnings.filterwarnings("ignore")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['PYTHONWARNINGS'] = 'ignore'

# Suppress stderr and stdout at file descriptor level
def suppress_output():
    # Save original file descriptors
    old_stdout = os.dup(1)
    old_stderr = os.dup(2)
    
    # Open null device
    devnull = os.open(os.devnull, os.O_WRONLY)
    
    # Redirect stdout and stderr to null
    os.dup2(devnull, 1)
    os.dup2(devnull, 2)
    
    # Close the null device file descriptor
    os.close(devnull)
    
    return old_stdout, old_stderr

def restore_output(old_stdout, old_stderr):
    # Restore original file descriptors
    os.dup2(old_stdout, 1)
    os.dup2(old_stderr, 2)
    
    # Close the saved descriptors
    os.close(old_stdout)
    os.close(old_stderr)

def main():
    parser = argparse.ArgumentParser(description='Convert model using Converter utility')
    parser.add_argument('save_path',
                        help='Path where the converted model will be saved')
    parser.add_argument('llama_path',
                        help='Path to the llama model')
    parser.add_argument('convert_model',
                        help='Model type to convert to (e.g., qwen3)')
    parser.add_argument('divide_to',
                        type=int,
                        help='Division parameter (integer)')
    
    args = parser.parse_args()
    
    # Validate paths exist if needed
    if not Path(args.llama_path).exists():
        print(f"Error: llama_path '{args.llama_path}' does not exist", file=sys.stderr)
        sys.exit(1)
    
    # Create save directory if it doesn't exist
    Path(args.save_path).parent.mkdir(parents=True, exist_ok=True)
    
    # Suppress all output at OS level
    old_stdout, old_stderr = suppress_output()
    
    try:
        # Import after suppressing output to avoid import warnings
        import logging
        logging.disable(logging.CRITICAL)
        
        from converter import Converter
        
        converter = Converter(args.save_path, args.llama_path,
                              convertModel=args.convert_model,
                              divideTo=args.divide_to)
        converter.toMLModelCs()
        
        # Restore output before printing final message
        restore_output(old_stdout, old_stderr)
        print("VSDone")
        
    except Exception as e:
        restore_output(old_stdout, old_stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()