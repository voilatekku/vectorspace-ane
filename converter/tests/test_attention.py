# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""Attention variants: "stack" (ext model) vs per-head split (prefill model).

The two formulations are different graphs for the same mathematics.  They are
exported for different phases (reasons in ``ne_models.NeAttention``), so the
release must show that they agree with each other and with the Hugging Face
Qwen3 attention they replace.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch
from transformers import Qwen3Config

from anefactory.ne_models import NeRotaryEmbedding
from anefactory.qwen3ne import Qwen3NEAttention

from conftest import TINY, record


def _config(**over):
    cfg = dict(TINY)
    cfg.update(over)
    return Qwen3Config(**cfg)


def _pair(config, seed=0):
    """A stack-variant and a split-variant module with identical weights."""
    torch.manual_seed(seed)
    stack = Qwen3NEAttention(config, layer_idx=0, inPrefill=False).eval()
    split = Qwen3NEAttention(config, layer_idx=0, inPrefill=True).eval()
    split.load_state_dict(stack.state_dict())
    return stack, split


def _cos_sin(config, positions):
    rot = NeRotaryEmbedding(config)
    cos, sin = rot(torch.as_tensor(positions, dtype=torch.float32))
    return cos.transpose(1, 3), sin.transpose(1, 3)


def _causal(n):
    return torch.triu(torch.full((n, n), float("-inf")), diagonal=1).view(1, 1, n, n)


@pytest.mark.parametrize("heads,kv_heads", [(4, 2), (4, 4), (4, 1), (8, 2)])
@pytest.mark.parametrize("seq", [1, 7, 64])
def test_stack_equals_per_head_split(heads, kv_heads, seq):
    config = _config(num_attention_heads=heads, num_key_value_heads=kv_heads)
    stack, split = _pair(config)
    torch.manual_seed(1)
    x = torch.randn(1, seq, config.hidden_size)
    cos, sin = _cos_sin(config, np.arange(seq))
    mask = _causal(seq)
    # stack variant with an empty cache read (shapeDiff = 0): same inputs as split
    cache = torch.zeros(2, 1, 8, kv_heads, config.head_dim)
    with torch.no_grad():
        out_stack, kv_stack = stack(x, cos, sin, mask, cache, seq, seq, 0)
        out_split, kv_split = split(x, cos, sin, mask, None, seq, None, None)
    assert kv_stack.shape == kv_split.shape == (2, 1, seq, kv_heads, config.head_dim)
    assert torch.equal(kv_stack, kv_split)
    err = float((out_stack - out_split).abs().max())
    record(test="attention_stack_vs_split", heads=heads, kv_heads=kv_heads, seq=seq, max_abs_diff=f"{err:.2e}")
    assert err < 1e-5


def test_stack_with_cache_equals_split_over_full_sequence():
    """Decode step: the stack variant reads P cached K/V and adds one token.
    Its output must equal the last row of the split variant run on P+1 tokens."""
    config = _config()
    stack, split = _pair(config)
    torch.manual_seed(2)
    P = 9
    x = torch.randn(1, P + 1, config.hidden_size)
    cos, sin = _cos_sin(config, np.arange(P + 1))
    with torch.no_grad():
        full, kv_full = split(x, cos, sin, _causal(P + 1), None, P + 1, None, None)
        # cache layout (2, layers, slots, nKv, headDim); 16 slots, P used
        cache = torch.zeros(2, 1, 16, config.num_key_value_heads, config.head_dim)
        cache[:, :, :P] = kv_full[:, :, :P]
        step, kv_step = stack(x[:, P:], cos[:, P:], sin[:, P:], torch.zeros(1, 1, 1, P + 1), cache, 1, P + 1, P)
    assert torch.allclose(kv_step, kv_full[:, :, P:], atol=1e-6)
    assert float((step - full[:, P:]).abs().max()) < 1e-5


def test_matches_huggingface_qwen3_attention():
    """Both variants reproduce ``transformers`` Qwen3Attention (float32).

    The only intended numerical difference is the fp16 ``inv_freq`` of
    ``NeRotaryEmbedding`` (kept; README "Known numerical risks"), which is why
    the tolerance is 1e-3 rather than 1e-5."""
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention, Qwen3RotaryEmbedding

    config = _config()
    torch.manual_seed(3)
    hf = Qwen3Attention(config, layer_idx=0).eval()
    stack, split = _pair(config)
    missing, unexpected = split.load_state_dict(hf.state_dict(), strict=True), None
    stack.load_state_dict(hf.state_dict(), strict=True)

    seq = 20
    x = torch.randn(1, seq, config.hidden_size)
    position_ids = torch.arange(seq).unsqueeze(0)
    hf_cos_sin = Qwen3RotaryEmbedding(config)(x, position_ids)
    with torch.no_grad():
        want = hf(x, position_embeddings=hf_cos_sin, attention_mask=_causal(seq))[0]
        cos, sin = _cos_sin(config, np.arange(seq))
        got_split, _ = split(x, cos, sin, _causal(seq), None, seq, None, None)
        cache = torch.zeros(2, 1, 4, config.num_key_value_heads, config.head_dim)
        got_stack, _ = stack(x, cos, sin, _causal(seq), cache, seq, seq, 0)
    e_split = float((got_split - want).abs().max())
    e_stack = float((got_stack - want).abs().max())
    record(test="attention_vs_huggingface", seq=seq, split_max_abs_diff=f"{e_split:.2e}",
           stack_max_abs_diff=f"{e_stack:.2e}")
    assert e_split < 1e-3 and e_stack < 1e-3


def test_permuted_slots_give_permuted_outputs():
    """The slot-0 swap relies on attention being permutation-equivariant once
    positions travel with the tokens (``posIds``) and the mask is permuted
    consistently.  Swap slots 0 and i: outputs must swap too."""
    from anefactory.masks import reference_permuted_causal_mask, swapped_position_ids

    config = _config()
    _, split = _pair(config)
    torch.manual_seed(4)
    n, i = 12, 7
    x = torch.randn(1, n, config.hidden_size)
    cos, sin = _cos_sin(config, np.arange(n))
    perm = list(range(n))
    perm[0], perm[i] = perm[i], perm[0]
    pos = swapped_position_ids(n, i).reshape(-1)
    assert pos.tolist() == [float(p) for p in perm]
    cos_p, sin_p = _cos_sin(config, pos)
    mask_p = torch.from_numpy(reference_permuted_causal_mask(n, i)).view(1, 1, n, n)
    with torch.no_grad():
        base, _ = split(x, cos, sin, _causal(n), None, n, None, None)
        swapped, _ = split(x[:, perm], cos_p, sin_p, mask_p, None, n, None, None)
    assert float((swapped - base[:, perm]).abs().max()) < 1e-5
