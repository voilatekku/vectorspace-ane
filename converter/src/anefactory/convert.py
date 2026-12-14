# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""Command line front end for ``Converter`` (new in this release).

The original code had no CLI: conversions were started from notebook cells
with machine-specific absolute paths.  Example (the author's OuteTTS
configuration, ``condSeq.ipynb``)::

    python -m anefactory.convert --model <checkpoint_dir> --out <dir> \\
        --arch qwen3 --seq-lens 64 2500 4500 --split 28 \\
        --integrated-head --palettize 8 --compile

With the release defaults this exports the exact causal mask and the cache
writer chosen by the ``auto`` probe; add ``--reproduce-2025`` for the
author's exact graph choices (original mask, ``slice_update`` writer).
``--model`` and ``--out`` fall back to ``$ANEFACTORY_MODEL`` and
``$ANEFACTORY_OUT``.  The tokenizer files the Swift runtime needs are copied
from the checkpoint into the output directory.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional

STEPS = ("emb", "decoders", "caches", "masks", "head")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m anefactory.convert",
        description="Convert a Hugging Face decoder-only LLM checkpoint into the VectorSpace Core ML "
                    "artifact set (multi-bucket prefill/decode models with a read-only state KV cache).",
    )
    p.add_argument("--model", default=os.environ.get("ANEFACTORY_MODEL"),
                   help="Hugging Face checkpoint directory (config.json + *.safetensors). Env: ANEFACTORY_MODEL")
    p.add_argument("--out", default=os.environ.get("ANEFACTORY_OUT"),
                   help="output directory for the .mlpackage files. Env: ANEFACTORY_OUT")
    p.add_argument("--arch", default="qwen3", choices=["qwen3", "gemma3"],
                   help="architecture (gemma3 is experimental and was never converted by the author)")
    p.add_argument("--seq-lens", type=int, nargs="+", default=[64], metavar="N",
                   help="context buckets; the first must be 64, all distinct (default: 64)")
    p.add_argument("--split", type=int, nargs="+", default=None, metavar="LAYERS",
                   help="layers per decoder chunk, must sum to num_hidden_layers "
                        "(default: one chunk with all layers)")
    p.add_argument("--integrated-head", action="store_true",
                   help="put final norm + 3-way LM head into the last decoder chunk (no separate head model)")
    p.add_argument("--palettize", default="pre", metavar="{N,pre,none}",
                   help="weight compression: an integer N = k-means LUT palettization with N bits after "
                        "conversion (original ptq=True; the author's last runs used 8); 'pre' = the checkpoint "
                        "is already palettized on the PyTorch side (original ptq=False, the default); "
                        "'none' = dense fp16 weights")
    p.add_argument("--mask-variant", default=None, choices=["permuted", "original"],
                   help="prefill mask generator: 'permuted' (exact permutation of the causal mask, default) or "
                        "'original' (the author's 2025 generator, not an exact permutation; see README "
                        "'Known numerical risks')")
    p.add_argument("--ext-cache-variant", default=None, choices=["auto", "slice_update", "where"],
                   help="per-token cache writer: 'auto' (default: probe the author's 'slice_update' writer on "
                        "this machine and use it if it writes the requested slots, else 'where'), "
                        "'slice_update' (the author's) or 'where' (workaround for the macOS 26.5 state-update "
                        "defect); see README 'Known limitations'")
    p.add_argument("--precision", default=None, choices=["float16", "float32"],
                   help="compute precision (default float16; float32 is a debugging aid and does not run on the ANE)")
    p.add_argument("--reproduce-2025", action="store_true",
                   help="export the author's 2025 graph choices (original mask, slice_update writer, float16) "
                        "for faithful reproduction; prints a warning about their known defects. Cannot be "
                        "combined with a different --mask-variant / --ext-cache-variant / --precision")
    p.add_argument("--only", nargs="+", choices=STEPS, default=None,
                   help="convert only these parts (default: everything)")
    p.add_argument("--compile", action="store_true",
                   help="also compile every .mlpackage to .mlmodelc with `xcrun coremlcompiler` (needs Xcode)")
    p.add_argument("--print-meta", action="store_true", help="print the artifact description and exit")
    return p


def _compression(value: str):
    """--palettize -> (ptq, compression, nbits)"""
    if value in ("pre", "none"):
        return False, value, 8
    try:
        nbits = int(value)
    except ValueError:
        raise SystemExit(f"--palettize must be an integer, 'pre' or 'none', got {value!r}")
    if not 1 <= nbits <= 8:
        raise SystemExit("--palettize N: N must be between 1 and 8")
    return True, "ptq", nbits


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.model:
        raise SystemExit("--model (or $ANEFACTORY_MODEL) is required")
    if not args.out:
        raise SystemExit("--out (or $ANEFACTORY_OUT) is required")
    ptq, compression, nbits = _compression(args.palettize)

    from .converter import Converter
    from .model_loader import load_config

    split = args.split
    if split is None:
        split = [load_config(args.arch, args.model).num_hidden_layers]

    try:
        converter = Converter(
            args.out, args.model, args.arch,
            seqLens=args.seq_lens, splitLayerSizes=split, integrateHead=args.integrated_head, ptq=ptq,
            nbits=nbits, compression=compression, maskVariant=args.mask_variant,
            extCacheVariant=args.ext_cache_variant, computePrecision=args.precision,
            reproduce2025=args.reproduce_2025,
        )
    except ValueError as e:
        raise SystemExit(f"error: {e}")
    if args.print_meta:
        json.dump(converter.meta(), sys.stdout, indent=2)
        print()
        return 0

    if args.only is None:
        converter.convertAll()
    else:
        if "emb" in args.only:
            converter.convertEmb()
        if "decoders" in args.only:
            converter.convertDecoders(True)
            converter.convertDecoders(False)
        if "caches" in args.only:
            converter.convertCaches()
        if "masks" in args.only:
            converter.convertMask(True)
            converter.convertMask(False)
        if "head" in args.only:
            if args.integrated_head:
                raise SystemExit("--only head: there is no separate head model with --integrated-head")
            converter.convertHead()
        converter.copyTokenizerFiles()
        converter.writeMeta()
    if args.compile:
        converter.compile()
    print(f"artifact set written to {args.out}")
    print(f"maskVariant={converter.maskVariant} extCacheVariant={converter.extCacheVariant} "
          f"({converter.extCacheSelection or 'no cache writer converted in this run'})"
          + (" [reproduce-2025]" if converter.reproduce2025 else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
