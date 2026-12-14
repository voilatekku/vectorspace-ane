# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""Gemma 3 (experimental): PyTorch-only equivalence check on a tiny random model.

Scope is deliberately narrow and stated in ``gemma3ne.py``: the NE Gemma
modules have ONE RoPE frequency set and no sliding-window mask.  The first
test therefore uses a configuration in which that is sufficient (every layer
global: ``layer_types`` all ``"full_attention"``).  The second test documents
what happens with Gemma's default layer pattern (local layers with their own
RoPE base): the NE modules are then NOT equivalent to the reference.

Core ML conversion of Gemma is not tested (never recorded by the author
either).
"""
from __future__ import annotations

import os

import numpy as np
import pytest
import torch

from conftest import make_prompt, record, run_stream

GEMMA = dict(
    vocab_size=331, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
    num_attention_heads=4, num_key_value_heads=2, head_dim=32, max_position_embeddings=512,
    query_pre_attn_scalar=32, sliding_window=512, initializer_range=0.2,
    pad_token_id=0, eos_token_id=1, bos_token_id=2,
)


def _build(path, **over):
    from transformers import Gemma3ForCausalLM, Gemma3TextConfig

    cfg = dict(GEMMA)
    cfg.update(over)
    torch.manual_seed(0)
    model = Gemma3ForCausalLM(Gemma3TextConfig(**cfg)).eval()
    # default-initialised norm weights are 0 -> scale (1 + 0); randomise them so
    # that the (1 + weight) convention is actually exercised
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight") or "layernorm" in name:
                p.copy_(torch.rand_like(p) * 0.5)
    model.save_pretrained(path)
    return model


def _compare(model_dir, hf, n_tokens, steps=6):
    from anefactory.inference import TorchBackend

    prompt = make_prompt(n_tokens)
    ids = list(prompt)
    ref = []
    with torch.no_grad():
        for _ in range(steps):
            lg = hf(torch.tensor([ids])).logits[0, -1].numpy()
            ref.append(lg)
            ids.append(int(lg.argmax()))
    forced = ids[n_tokens:]
    backend = TorchBackend(model_dir, "gemma3", [64, 128, 256], [2, 2], True, maskVariant="permuted")
    tokens, logits, _ = run_stream(backend, prompt, steps, forced=forced)
    return float(np.abs(logits - np.stack(ref)).max()), sum(int(a == b) for a, b in zip(tokens, forced)), steps


def test_gemma3_all_global_layers_matches_huggingface(tmp_path):
    path = os.path.join(tmp_path, "tiny_gemma3_global")
    hf = _build(path, layer_types=["full_attention"] * 4)
    for n in (5, 70):
        err, agree, steps = _compare(path, hf, n)
        record(test="gemma3_torch_emulation_vs_hf", layers="all full_attention", prompt_tokens=n,
               max_abs_logit_err=round(err, 4), forced_token_agreement=f"{agree}/{steps}")
        assert err < 0.1


def test_gemma3_default_layer_pattern_is_not_equivalent(tmp_path):
    """Characterisation of the documented limitation (local-attention layers)."""
    path = os.path.join(tmp_path, "tiny_gemma3_default")
    hf = _build(path, num_hidden_layers=6)   # default pattern: 5 local layers, then 1 global
    assert "sliding_attention" in hf.config.layer_types
    from anefactory.inference import TorchBackend  # noqa: F401

    prompt = make_prompt(20)
    with torch.no_grad():
        ref = hf(torch.tensor([prompt])).logits[0, -1].numpy()
    backend = TorchBackend(path, "gemma3", [64, 128, 256], [3, 3], True, maskVariant="permuted")
    _, logits, _ = run_stream(backend, prompt, 1)
    err = float(np.abs(logits[0] - ref).max())
    record(test="gemma3_torch_emulation_vs_hf", layers="default (local + global)", prompt_tokens=20,
           max_abs_logit_err=round(err, 4))
    assert err > 0.1, "the NE Gemma modules unexpectedly match a model with local-RoPE layers"
