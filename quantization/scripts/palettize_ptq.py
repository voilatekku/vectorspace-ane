#!/usr/bin/env python3
# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""Data-free (plain k-means) palettization of a Qwen3-architecture checkpoint.

Script form of ``notebooks/ptq.ipynb`` (run on 2025-08-19 against an OuteTTS 1.0 0.6B
checkpoint, which uses the Qwen3 architecture). The defaults are the notebook's values:
6-bit look-up tables, one LUT per group of 32 output channels, with the token
embedding and all LM-head modules left uncompressed.

No calibration data is involved, so only the transformers patch (three-way head) is
required; the coremltools patch does not change this code path apart from its debug
prints.

    python scripts/apply_patches.py apply
    python scripts/palettize_ptq.py --model <checkpoint dir> --output <output dir>
"""

from __future__ import annotations

import argparse

from coremltools.optimize.torch.palettization import (
    ModulePostTrainingPalettizerConfig,
    PostTrainingPalettizer,
    PostTrainingPalettizerConfig,
)
from transformers import Qwen3ForCausalLM


def loadHeadsweight(model):
    """Copy the rows of ``lm_head`` into the three head pieces added by the patch."""
    original_weight = model.lm_head.weight.clone()
    config = model.config
    vocab_per_head = config.vocab_size // 3
    head1_weight = original_weight[:vocab_per_head]
    head2_weight = original_weight[vocab_per_head : 2 * vocab_per_head]
    head3_weight = original_weight[2 * vocab_per_head :]
    model.lm_head_1.weight.data = head1_weight.clone()
    model.lm_head_2.weight.data = head2_weight.clone()
    model.lm_head_3.weight.data = head3_weight.clone()


def build_palettization_config(n_bits=6, group_size=32):
    globalConfig = ModulePostTrainingPalettizerConfig(
        n_bits=n_bits,
        granularity="per_grouped_channel",
        group_size=group_size,
    )
    # The notebook also built ``headConfig = ModulePostTrainingPalettizerConfig(n_bits=6)``
    # but never used it: embedding and heads are excluded below.
    mnConfig = {
        "model.embed_tokens": None,
        "lm_head": None,
        "lm_head_1": None,
        "lm_head_2": None,
        "lm_head_3": None,
    }
    return PostTrainingPalettizerConfig(global_config=globalConfig, module_name_configs=mnConfig)


def palettize_model(model_path, n_bits=6, group_size=32, device_map="cpu"):
    torch_model = Qwen3ForCausalLM.from_pretrained(model_path, device_map=device_map)
    if not hasattr(torch_model, "lm_head_1"):
        raise SystemExit(
            "transformers' modeling_qwen3.py is not patched (no lm_head_1). "
            "Run: python scripts/apply_patches.py apply"
        )
    loadHeadsweight(torch_model)
    config = build_palettization_config(n_bits, group_size)
    ptpalettizer = PostTrainingPalettizer(torch_model, config)
    return ptpalettizer.compress()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Hugging Face model id or local checkpoint directory (Qwen3 architecture)")
    parser.add_argument("--output", required=True, help="directory for the palettized checkpoint (save_pretrained, safetensors)")
    parser.add_argument("--n-bits", type=int, default=6, help="LUT bit width (default: 6)")
    parser.add_argument("--group-size", type=int, default=32, help="output channels per LUT (default: 32)")
    parser.add_argument("--device-map", default="cpu", help="passed to from_pretrained (default: cpu)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    palettized_model = palettize_model(args.model, args.n_bits, args.group_size, args.device_map)
    palettized_model.save_pretrained(args.output, safe_serialization=True)
    print(f"Saved palettized checkpoint to {args.output}")


if __name__ == "__main__":
    main()
