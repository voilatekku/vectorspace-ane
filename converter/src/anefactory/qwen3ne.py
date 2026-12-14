# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""Qwen3 on the NE building blocks.

Origin: ``AneFactory/qwen3ne.py``.  Qwen3 specifics: RMSNorm on q and k over
``head_dim`` (``q_norm`` / ``k_norm``) before RoPE, bias-free projections,
SwiGLU MLP, pre-norm blocks.  OuteTTS-1.0-0.6B uses the same architecture and
was converted with ``convertModel="qwen3"`` (author's last recorded run).

Removed relative to the original file (dead code, see CHANGES.md): the
per-head projection modules ``q_heads_proj`` / ``k_heads_proj`` /
``v_heads_proj`` and the ``elif False:`` branch that used them.  They were
constructed and their weights were split by the loader, but no forward path
reached them, so the traced/exported graphs are unchanged.  The original file
is preserved in ``legacy/anefactory-final-original/``.
"""
from __future__ import annotations

import torch
from torch import nn

from .ne_models import (
    NeAttention,
    NeDecoderLayer,
    NeHead,
    NeMlp,
    NeModel,
    NeRmsNorm,
)


class Qwen3NERMSNorm(NeRmsNorm):
    pass


class Qwen3NEAttention(NeAttention):
    def __init__(self, config, layer_idx, inPrefill=False):
        super().__init__(config, layer_idx, inPrefill)
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias)
        self.q_norm = Qwen3NERMSNorm(self.head_dim, eps=config.rms_norm_eps, use_log=True)
        self.k_norm = Qwen3NERMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.attention_head_group_size = config.num_attention_heads // config.num_key_value_heads

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos,
        sin,
        attention_mask: torch.Tensor,
        kvCache: torch.Tensor,
        shape2: torch.Tensor,
        shape3: torch.Tensor,
        shapeDiff: torch.Tensor,
    ):
        if not self.inPrefill:
            # ext / decode model: "stack" formulation in NeAttention.rest_of_attention
            q = self.q_proj(hidden_states)
            q = q.reshape(1, shape2, self.config.num_attention_heads, self.head_dim)
            q = self.q_norm(q)

            k = self.k_proj(hidden_states)
            k = k.reshape(1, shape2, self.config.num_key_value_heads, self.head_dim)
            k = self.k_norm(k)
            position_embeddings = (cos, sin)
            result = self.rest_of_attention(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                kvCache=kvCache,
                attention_mask=attention_mask,
                q=q,
                k=k,
                shape2=shape2,
                shape3=shape3,
                shapeDiff=shapeDiff,
            )

            return result
        else:
            # prefill model: per-head split formulation (written out here in
            # the original; identical to the `else` branch of
            # NeAttention.rest_of_attention).
            q = self.q_proj(hidden_states)
            q = q.reshape(1, shape2, self.config.num_attention_heads, self.head_dim)
            q = self.q_norm(q)

            k = self.k_proj(hidden_states)
            k = k.reshape(1, shape2, self.config.num_key_value_heads, self.head_dim)
            k = self.k_norm(k)
            v = self.v_proj(hidden_states)  # (B, SeqLen, nKvHead * dHead)

            q = self.apply_rotary_pos_emb(q, cos, sin)
            q = q.transpose(1, 2)
            k = self.apply_rotary_pos_emb(k, cos, sin)
            v = v.reshape(1, shape2, self.config.num_key_value_heads, self.head_dim)
            kv = torch.concat([k, v], dim=0).unsqueeze(1)
            key: torch.Tensor = k.permute(0, 2, 3, 1)
            value: torch.Tensor = v.transpose(1, 2)
            qss = q.split(1, dim=1)
            kss = key.split(1, dim=1)
            vss = value.split(1, dim=1)
            ass = [torch.matmul(qss[idx], kss[idx // self.num_key_value_groups]) * self.scaling + attention_mask
                   for idx in range(self.config.num_attention_heads)]
            ass = [nn.functional.softmax(ass[idx], dim=-1)
                   for idx in range(self.config.num_attention_heads)]
            ass = [torch.matmul(ass[idx], vss[idx // self.num_key_value_groups])
                   for idx in range(self.config.num_attention_heads)]
            attn_output = torch.concat(ass, dim=1)
            attn_output = attn_output.transpose(1, 2).reshape(1, shape2, self.config.num_attention_heads * self.config.head_dim)
            attn_output = self.o_proj(attn_output)

            return attn_output, kv


class Qwen3NEMLP(NeMlp):
    def __init__(self, config):
        super().__init__(config)
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)


class Qwen3NEDecoderLayer(NeDecoderLayer):
    def __init__(self, config, layer_idx, inPrefill):
        super().__init__(config, layer_idx)
        self.self_attn = Qwen3NEAttention(config=config, layer_idx=layer_idx, inPrefill=inPrefill)
        self.mlp = Qwen3NEMLP(config)
        self.input_layernorm = Qwen3NERMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3NERMSNorm(config.hidden_size, eps=config.rms_norm_eps)


class Qwen3NEModel(NeModel):
    """``config.num_hidden_layers`` here is the number of layers *in this chunk*.

    ``seqLen`` is the largest context bucket; it fixes the size of the
    ``kvCache`` buffer that becomes the Core ML state of the ext model
    ``(2, layersInChunk, seqLen, nKvHeads, headDim)``.  The prefill model has
    no state at all (``kvCache = None``): it returns its K/V as the ordinary
    output ``kvs`` and the ``prefillCache`` writer model stores them.
    """

    def __init__(self, config, outputMode, seqLen, inPrefill):
        super().__init__(config, outputMode, inPrefill)
        self.layers = nn.ModuleList(
            [Qwen3NEDecoderLayer(config, layer_idx, inPrefill) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Qwen3NERMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.head = NeHead(config)
        if not self.inPrefill:
            kvCache = torch.zeros(2, config.num_hidden_layers, seqLen, config.num_key_value_heads, config.head_dim)
            self.register_buffer("kvCache", kvCache, persistent=False)
        else:
            self.kvCache = None
