# THIRD-PARTY NOTICE (added for the public release): the functions and the
# class in this file were copied by the author from Hugging Face transformers,
# ``src/transformers/models/llama/modeling_llama.py`` ("ORIGINALS", kept next
# to the re-implementation for comparison).  Upstream header:
#
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
from torch import nn
from typing import Tuple, Optional
import copy

# ORIGINALS 

def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        position_ids (`torch.Tensor`, *optional*):
            Deprecated and unused.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    # module.debugDict["key_repeated"] = key_states
    # print("key_states", key_states[0, 0, 0, :4])
    value_states = repeat_kv(value, module.num_key_value_groups)
    # module.debugDict["value_repeated"] = value_states
    # (batch, num_attention_heads, seqlen, head_dim)
    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    # (batch, nHead, queryS, keyS)
    # module.debugDict["QVs"] = attn_weights
    if attention_mask is not None:

        # attention_mask believed to be (batch_size, 1, query_length, key_value_length)
        # key_states.shape[-2] is seq_length
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        attn_weights = attn_weights + causal_mask

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    # module.debugDict["softmaxed"] = attn_weights
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    # [1, 32, seqlen, seqlen]

    attn_output = torch.matmul(attn_weights, value_states)
    # (B, nHead, S, D/dV)
    module.debugDict["QKV"] = attn_output
    # print("ori attn_output", attn_output[0,10,1,:4])
    attn_output = attn_output.transpose(1, 2).contiguous()
    # (B, S, nHead, dHead/dV)

    return attn_output, attn_weights


class LlamaAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        self.debugDict = {}

        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        # (batch_size, seq_length, hidden_size)
        # self.debugDict["hidden_states"] = copy.deepcopy(hidden_states)
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim) # (batch_size, seq_length, -1, head_dim)

        # after proj:(batch_size, seq_length, num_attention_heads * head_dim)
        # after view: (batch_size, seq_length, num_attention_heads, head_dim)
        # after transpose (batch_size, num_attention_heads, seq_length, head_dim)
        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        # self.debugDict["query_projected"] = copy.deepcopy(query_states)
        # print("ori query_states", query_states[0, 0, 0, :4])
        # num_key_value_heads instead of num_attention_heads
        key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        # self.debugDict["key_projected"] = copy.deepcopy(key_states)
        # print("ori key_states before trans", key_states[0, 0, 0, :4])
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        # self.debugDict["value_projected"] = copy.deepcopy(value_states)
        # print("ori value_states", value_states[0, 0, 0, :4])

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        # self.debugDict["query_positioned"] = copy.deepcopy(query_states)
        # self.debugDict["key_positioned"] = copy.deepcopy(key_states)
        # print("ori query_states", query_states[0, 0, 0, :4])
        # print("ori key_states before trans", key_states[0, 0, 0, :4])

        attn_output, attn_weights = eager_attention_forward(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
        )
        # attn_output: (batch, seqlen, n head, d head)
        # .reshape( [batch_size, seq_length, -1] )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        # self.debugDict["out_projected"] = attn_output
        return attn_output, attn_weights