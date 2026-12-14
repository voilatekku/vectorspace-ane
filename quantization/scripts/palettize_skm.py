#!/usr/bin/env python3
# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""Sensitive k-means (SKM) palettization of a Qwen3 checkpoint, on the PyTorch side.

Script form of the experiment notebook ``notebooks/w8a8New.ipynb`` (cells 2, 4 and 6).
The defaults are the values in the last committed version of that notebook
(2025-09-05): 4-bit look-up tables, one LUT per group of 32 output channels, the three
LM-head pieces with group sizes 35 / 35 / 46, 512 calibration conversations.

It needs both library patches installed first::

    python scripts/apply_patches.py apply
    python scripts/palettize_skm.py --model Qwen/Qwen3-0.6B --output ./Qwen3-0.6B-P4G32

The output directory is an ordinary ``save_pretrained`` checkpoint whose
``model.safetensors`` carries, next to every palettized ``<module>.weight``, the buffers
``<module>._COREML_/weight/lut`` and ``<module>._COREML_/weight/compression_type``.
The converter's loader re-attaches those buffers so that ``coremltools.convert`` emits
palettized weights directly (see ../README.md, "How this connects to converter/").

The code below is deliberately kept close to the notebook, including behaviour that is
questionable. Each such place is marked ``NOTE(as-run)`` and explained in ../README.md.
"""

from __future__ import annotations

import argparse
import inspect
import sys

import torch
import torch.nn.functional as F
from coremltools.optimize.torch.palettization import (
    ModuleSKMPalettizerConfig,
    SKMPalettizer,
    SKMPalettizerConfig,
)
from datasets import load_dataset
from transformers import Qwen2Tokenizer, Qwen3ForCausalLM

CALIBRATION_DATASET = "neuralmagic/LLM_compression_calibration"

# Group sizes used for lm_head_1 / lm_head_2 / lm_head_3. They are specific to a
# 151,936-token vocabulary: 151936 // 3 = 50645 = 35 * 1447 and 50646 = 46 * 1101.
DEFAULT_HEAD_GROUP_SIZES = (35, 35, 46)

_KMEANS_PATCH_MARKER = "Add fast k-means mode support similar to the elif block"


def loadHeadsweight(model):
    """Copy the rows of ``lm_head`` into the three head pieces added by the patch."""
    original_weight = model.lm_head.weight
    config = model.config
    vocab_per_head = config.vocab_size // 3
    head1_weight = original_weight[:vocab_per_head]
    head2_weight = original_weight[vocab_per_head : 2 * vocab_per_head]
    head3_weight = original_weight[2 * vocab_per_head :]
    # NOTE(as-run): these are views of lm_head.weight, not copies (ptq.ipynb clones them).
    model.lm_head_1.weight.data = head1_weight
    model.lm_head_2.weight.data = head2_weight
    model.lm_head_3.weight.data = head3_weight


def loadAttentionHeadWeight(attentionSubModel):
    """Split q/k/v_proj into the per-head projections of the ``per-head-qkv`` variant.

    Only meaningful with ``vendor/transformers/modeling_qwen3_ext.py`` installed. In
    the notebook the call to this helper was commented out on 2025-09-03.
    """
    original_query_weight: torch.Tensor = attentionSubModel.q_proj.weight
    original_key_weight = attentionSubModel.k_proj.weight
    original_value_weight = attentionSubModel.v_proj.weight
    q_weights = original_query_weight.split(attentionSubModel.head_dim, 0)
    k_weights = original_key_weight.split(attentionSubModel.head_dim, 0)
    v_weights = original_value_weight.split(attentionSubModel.head_dim, 0)
    for head_idx in range(attentionSubModel.config.num_attention_heads):
        attentionSubModel.q_heads_proj[head_idx].weight.data = q_weights[head_idx]
        attentionSubModel.q_proj = None
    for kv_idx in range(attentionSubModel.config.num_key_value_heads):
        attentionSubModel.k_heads_proj[kv_idx].weight.data = k_weights[kv_idx]
        attentionSubModel.v_heads_proj[kv_idx].weight.data = v_weights[kv_idx]
        attentionSubModel.k_proj = None
        attentionSubModel.v_proj = None


class DecoderDataIterator:
    """Turns chat conversations into ``{"input_ids", "labels"}`` calibration items."""

    def __init__(self, dataset, tokenizer: Qwen2Tokenizer, max_length):
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __iter__(self):
        for item in self.dataset:
            messages = item["messages"]
            messages.append({"role": "user", "content": ""})
            # NOTE(as-run): the keyword is ``think``; the Qwen3 chat template's switch is
            # ``enable_thinking`` (which is what the perplexity evaluator passes).
            tokens = self.tokenizer.apply_chat_template(
                messages,
                return_tensors="pt",
                tokenize=True,
                add_generation_prompt=True,
                think=False,
            )

            tokens = tokens[:, :-13]
            all_input_ids = tokens[:, :-1]
            all_labels = tokens[:, 1:]

            # NOTE(as-run): ``all_input_ids`` has shape [1, T], so ``len()`` is 1 and this
            # truncation never triggers; conversations are used at full length.
            if len(all_input_ids) > self.max_length:
                all_input_ids = all_input_ids[:, : self.max_length]
                all_labels = all_labels[:, : self.max_length]

            yield {
                "input_ids": torch.tensor(all_input_ids),
                "labels": torch.tensor(all_labels),
            }

    def __len__(self):
        return len(self.dataset)


def create_dataloader(tokenizer_path, num_samples=16, max_seq_len=512, dataset_name=CALIBRATION_DATASET):
    dataset = load_dataset(dataset_name, split=f"train[:{num_samples}]")
    tokenizer = Qwen2Tokenizer.from_pretrained(tokenizer_path)
    return DecoderDataIterator(dataset, tokenizer, max_seq_len)


def loss_fn(model, datum):
    """Causal-LM loss of the model on one calibration item (used for the sensitivities)."""
    device = next(model.parameters()).device
    input_ids = datum["input_ids"].to(device)
    labels = datum["labels"].to(device)

    # NOTE(as-run): ``labels`` were already shifted by one position in the iterator and
    # the Hugging Face loss shifts them again, so position t is scored against token
    # t+2. ``is_causual`` is not a model argument; it is swallowed by **kwargs.
    outputs = model(
        input_ids=input_ids,
        labels=labels,
        use_cache=False,
        is_causual=True,
    )

    return outputs.loss


def corrected_loss_fn(model, datum):
    """Next-token cross-entropy with the alignment written out (no second shift).

    Not what the experiments ran; selected with ``--corrected-calibration``.
    """
    device = next(model.parameters()).device
    input_ids = datum["input_ids"].to(device)
    labels = datum["labels"].to(device)
    logits = model(input_ids=input_ids, use_cache=False).logits
    return F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1))


AS_RUN_NOTICE = (
    "NOTE: running the calibration exactly as in the experiments. In this mode the loss "
    "targets are shifted twice and, with the three-way-head model file, the model attends "
    "to future tokens (see README.md, 'Known issues in the as-run pipeline'). Pass "
    "--corrected-calibration for a causal next-token loss."
)


def build_palettization_config(n_bits, group_size, head_group_sizes, calibration_nsamples):
    global_config = ModuleSKMPalettizerConfig(
        n_bits=n_bits,
        granularity="per_grouped_channel",
        group_size=group_size,
    )
    head_configs = [
        ModuleSKMPalettizerConfig(
            n_bits=n_bits,
            granularity="per_grouped_channel",
            group_size=head_group_size,
        )
        for head_group_size in head_group_sizes
    ]
    module_name_configs = {
        # the un-split head is not used by the patched forward(); leave it alone
        "lm_head": None,
        "lm_head_1": head_configs[0],
        "lm_head_2": head_configs[1],
        "lm_head_3": head_configs[2],
    }
    return SKMPalettizerConfig(
        global_config=global_config,
        calibration_nsamples=calibration_nsamples,
        module_name_configs=module_name_configs,
    )


def check_patches(torch_model, allow_unpatched_kmeans=False):
    """Fail early when a library patch is missing instead of silently diverging."""
    if not hasattr(torch_model, "lm_head_1"):
        raise SystemExit(
            "transformers' modeling_qwen3.py is not patched (no lm_head_1). "
            "Run: python scripts/apply_patches.py apply"
        )
    from coremltools.optimize.torch._utils import k_means

    if _KMEANS_PATCH_MARKER not in inspect.getsource(k_means):
        message = (
            "coremltools' k_means.py is not patched: sensitive k-means would take the slow "
            "upstream path, which also clusters un-rounded weights (different result)."
        )
        if not allow_unpatched_kmeans:
            raise SystemExit(message + " Run: python scripts/apply_patches.py apply")
        print("WARNING: " + message)


def palettize_model(
    model_path,
    n_bits=4,
    group_size=32,
    head_group_sizes=DEFAULT_HEAD_GROUP_SIZES,
    calibration_nsamples=512,
    max_seq_len=512,
    num_sensitivity_workers=1,
    num_kmeans_workers=10,
    device_map="auto",
    per_head_qkv=False,
    calibration_data=None,
    allow_unpatched_kmeans=False,
    corrected_calibration=False,
):
    """Load ``model_path``, split the head, run ``SKMPalettizer`` and return the model.

    ``calibration_data`` may be any iterable of ``{"input_ids", "labels"}`` items; by
    default the first ``calibration_nsamples`` conversations of the calibration dataset
    are used.

    ``corrected_calibration=False`` (default) reproduces the experiments. ``True`` loads
    the model with ``attn_implementation="eager"`` (so that an explicit causal mask is
    built) and uses ``corrected_loss_fn``.
    """
    if corrected_calibration:
        torch_model = Qwen3ForCausalLM.from_pretrained(model_path, device_map=device_map, attn_implementation="eager")
    else:
        print(AS_RUN_NOTICE, file=sys.stderr)
        torch_model = Qwen3ForCausalLM.from_pretrained(model_path, device_map=device_map)
    check_patches(torch_model, allow_unpatched_kmeans)
    loadHeadsweight(torch_model)
    if per_head_qkv:
        for layer in torch_model.model.layers:
            loadAttentionHeadWeight(layer.self_attn)

    palettization_config = build_palettization_config(n_bits, group_size, head_group_sizes, calibration_nsamples)

    if calibration_data is None:
        calibration_data = create_dataloader(model_path, num_samples=calibration_nsamples, max_seq_len=max_seq_len)
    palettizer = SKMPalettizer(torch_model, palettization_config)
    palettized_torch_model = palettizer.compress(
        dataloader=calibration_data,
        loss_fn=corrected_loss_fn if corrected_calibration else loss_fn,
        num_sensitivity_workers=num_sensitivity_workers,
        num_kmeans_workers=num_kmeans_workers,
    )
    return palettized_torch_model


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Hugging Face model id or local checkpoint directory (Qwen3 architecture)")
    parser.add_argument("--output", required=True, help="directory for the palettized checkpoint (save_pretrained, safetensors)")
    parser.add_argument("--n-bits", type=int, default=4, help="LUT bit width (default: 4)")
    parser.add_argument("--group-size", type=int, default=32, help="output channels per LUT (default: 32)")
    parser.add_argument(
        "--head-group-sizes",
        type=int,
        nargs=3,
        default=list(DEFAULT_HEAD_GROUP_SIZES),
        metavar=("H1", "H2", "H3"),
        help="group sizes for lm_head_1/2/3; each must divide that piece's row count (default: 35 35 46)",
    )
    parser.add_argument("--calibration-samples", type=int, default=512, help="number of calibration conversations (default: 512)")
    parser.add_argument("--max-seq-len", type=int, default=512, help="kept for fidelity; has no effect, see README (default: 512)")
    parser.add_argument("--sensitivity-workers", type=int, default=1, help="default: 1")
    parser.add_argument("--kmeans-workers", type=int, default=10, help="spawned k-means worker processes (default: 10)")
    parser.add_argument("--device-map", default="auto", help="passed to from_pretrained (default: auto)")
    parser.add_argument(
        "--per-head-qkv",
        action="store_true",
        help="experimental: populate per-head Q/K/V projections (needs apply_patches.py --qwen3-variant per-head-qkv)",
    )
    parser.add_argument("--allow-unpatched-kmeans", action="store_true", help="run even if coremltools' k_means.py is not patched")
    parser.add_argument(
        "--corrected-calibration",
        action="store_true",
        help="NOT what the experiments ran: causal attention mask and a next-token loss without the double shift",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    palettized_torch_model = palettize_model(
        args.model,
        n_bits=args.n_bits,
        group_size=args.group_size,
        head_group_sizes=tuple(args.head_group_sizes),
        calibration_nsamples=args.calibration_samples,
        max_seq_len=args.max_seq_len,
        num_sensitivity_workers=args.sensitivity_workers,
        num_kmeans_workers=args.kmeans_workers,
        device_map=args.device_map,
        per_head_qkv=args.per_head_qkv,
        allow_unpatched_kmeans=args.allow_unpatched_kmeans,
        corrected_calibration=args.corrected_calibration,
    )
    palettized_torch_model.save_pretrained(args.output, safe_serialization=True)
    print(f"Saved palettized checkpoint to {args.output}")


if __name__ == "__main__":
    # k-means workers are started with the "spawn" method, hence the guard.
    main()
