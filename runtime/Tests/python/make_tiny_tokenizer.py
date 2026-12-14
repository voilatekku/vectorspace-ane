#!/usr/bin/env python3
# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""Generate the synthetic tokenizer fixture used by the Swift unit tests.

The fixture is a minimal byte-level BPE tokenizer in the Hugging Face `tokenizers`
JSON format: one special token, the 256 byte symbols, and a handful of merges.
It is NOT the tokenizer of any real model; it only lets the tests exercise
`VectorSpace.Tokenizer` (which wraps swift-transformers) without network access
and without model files.

Usage (standard library only):

    python3 make_tiny_tokenizer.py ../VectorSpaceTests/Fixtures/TinyTokenizer
"""
import json
import os
import sys


def bytes_to_unicode():
    """Byte -> printable unicode symbol table of byte-level BPE.

    Bytes that are printable, non-space characters map to themselves; all other
    bytes map to the code points 256, 257, ... in ascending byte order.
    """
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(0xA1, 0xAC + 1))
        + list(range(0xAE, 0xFF + 1))
    )
    table = {}
    extra = 0
    for b in range(256):
        if b in printable:
            table[b] = chr(b)
        else:
            table[b] = chr(256 + extra)
            extra += 1
    return table


def main(out_dir):
    table = bytes_to_unicode()
    space = table[ord(" ")]  # "Ġ"

    vocab = {"<|endoftext|>": 0}
    for b in range(256):
        vocab[table[b]] = len(vocab)

    # A few merges so that the tests see multi-byte tokens as well as single bytes.
    merges = [
        ("h", "e"),
        ("l", "l"),
        ("he", "ll"),
        ("hell", "o"),
        (space, "w"),
        ("o", "r"),
        (space + "w", "or"),
        (space + "wor", "l"),
        (space + "worl", "d"),
    ]
    for a, b in merges:
        vocab[a + b] = len(vocab)

    tokenizer = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": 0,
                "content": "<|endoftext|>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
        ],
        "normalizer": None,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": True,
        },
        "post_processor": {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": False,
            "use_regex": True,
        },
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": True,
            "use_regex": True,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": False,
            "byte_fallback": False,
            "vocab": vocab,
            "merges": [f"{a} {b}" for a, b in merges],
        },
    }
    config = {
        "add_prefix_space": False,
        "bos_token": "<|endoftext|>",
        "eos_token": "<|endoftext|>",
        "unk_token": "<|endoftext|>",
        "clean_up_tokenization_spaces": False,
        "model_max_length": 1024,
        "tokenizer_class": "GPT2Tokenizer",
    }

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "tokenizer.json"), "w", encoding="utf-8") as f:
        json.dump(tokenizer, f, ensure_ascii=False, indent=1)
        f.write("\n")
    with open(os.path.join(out_dir, "tokenizer_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"wrote {out_dir}/tokenizer.json ({len(vocab)} tokens, {len(merges)} merges)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1])
