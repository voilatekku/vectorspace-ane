# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""Gemma 3 (text) on the same NE building blocks.  EXPERIMENTAL.

Origin: ``AneFactory/gemma3ne.py`` (added 2025-09-06, last changed
2025-09-09).  The code below is the author's, unchanged apart from imports
and whitespace.

Status (see ``experiments/README.md``):

* The only functional evidence in the original repository is a PyTorch greedy
  decode of gemma-3-270m-it through these modules (``gemma.ipynb``).  No Core
  ML conversion of a Gemma model is recorded.
* In this release a tiny random Gemma 3 text model is compared with the
  Hugging Face implementation in PyTorch (``tests/test_gemma3_torch.py``);
  the Core ML path is not tested for Gemma.

Differences from the Qwen3 modules, all taken from the Gemma 3 architecture:

* RMSNorm scale is ``(1 + weight)`` (same log-domain evaluation).
* Attention scale is ``query_pre_attn_scalar ** -0.5``.
* Four norms per block: the attention and MLP outputs are normalised *before*
  the residual add.
* Word embeddings are multiplied by ``sqrt(hidden_size)``.

NOT handled (limitations of the original code, kept): Gemma 3 uses a sliding
attention window with a separate local RoPE base on most layers
(``sliding_window``, ``rope_local_base_freq``, ``layer_types``).  This file
has a single global ``NeRotaryEmbedding`` and no sliding-window mask, so it
can only be equivalent to the reference when the two RoPE bases coincide and
the sequence is shorter than the sliding window.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
from transformers.activations import ACT2FN

from .ne_models import NeAttention, NeRotaryEmbedding, OutputMode


class Gemma3NeRmsNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.hidden_size_log = torch.tensor([math.log(hidden_size)])
        self.variance_epsilon_log = torch.tensor([math.log(eps)])
        self.weight = nn.Parameter(torch.rand(hidden_size))
        self.variance_epsilon = eps
        self.max_clip = 3e2

    def logsumexpCoreml(self, hidden_states):
        max_vals, _ = hidden_states.max(dim=-1, keepdim=True)
        stable_exp = hidden_states - max_vals
        stable_exp = torch.logsumexp(stable_exp, dim=-1, keepdim=True)
        res = max_vals + stable_exp
        return res

    def forward(
        self,
        hidden_states: torch.Tensor,
        # Used for compressions
        **kwargs,
        ):
        hidden_states = hidden_states
        signs = torch.sign(hidden_states)
        log = hidden_states.abs().clamp(min=1e-5)
        log = log.log()
        log_squared = 2 * log
        log_variance = self.logsumexpCoreml(log_squared)
        log_variance = log_variance - self.hidden_size_log
        log_rms = log - 0.5 * log_variance
        # log_rms = torch.clamp(log_rms, min=-11, max=11)
        hidden_states = signs * torch.exp(log_rms)
        weights = self.weight.view(1, 1, -1)
        hidden_states = (1.0 + weights) * hidden_states
        return hidden_states

class Gemma3NeAttention(NeAttention):
    def __init__(self, config, layer_idx, inPrefill=False):
        super().__init__(config, layer_idx, inPrefill)
        self.scaling = config.query_pre_attn_scalar**-0.5
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias)
        self.q_norm = Gemma3NeRmsNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Gemma3NeRmsNorm(self.head_dim, eps=config.rms_norm_eps)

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
        # **kwargs
    ):
        if not self.inPrefill:
            q = self.q_proj(hidden_states)
            q = q.reshape(1, shape2, self.config.num_attention_heads, self.head_dim)
            q = self.q_norm(q)

            k = self.k_proj(hidden_states)
            k = k.reshape(1, shape2, self.config.num_key_value_heads, self.head_dim)
            k = self.k_norm(k)
            v = self.v_proj(hidden_states)

            q = self.apply_rotary_pos_emb(q, cos, sin)
            q = q.transpose(1,2)
            k = self.apply_rotary_pos_emb(k, cos, sin)
            v = v.reshape(1, shape2, self.config.num_key_value_heads, self.head_dim)
            kv = torch.concat([k, v], dim=0).unsqueeze(1)

            key = kvCache[0:1, self.layer_idx:self.layer_idx+1, :shapeDiff, :, :]
            key = torch.concat([key, k.unsqueeze(0)], dim=2)
            value = kvCache[1:2, self.layer_idx:self.layer_idx+1, :shapeDiff, :, :]
            value = torch.concat([value, v.unsqueeze(0)], dim=2)
            key = key.squeeze(0).permute(0, 2, 3, 1)
            value = value.squeeze(0)
            keyss = [key for _ in range(self.num_key_value_groups)]
            key = torch.stack(keyss, dim=2)
            key = key.reshape(1, self.config.num_attention_heads, self.head_dim, shape3)
            attn_weights = torch.matmul(q, key) * self.scaling
            attn_weights = attn_weights + attention_mask
            attn_weights = nn.functional.softmax(attn_weights, dim=-1)
            valuess = [value for _ in range(self.num_key_value_groups)]
            value = torch.stack(valuess, dim=3)
            value = value.reshape(1, shape3, self.config.num_attention_heads, self.head_dim)
            value = value.transpose(1,2)
            attn_output = torch.matmul(attn_weights, value)
            attn_output = attn_output.transpose(1,2).reshape(1, shape2, self.config.num_attention_heads*self.config.head_dim)
            attn_output = self.o_proj(attn_output)

            return attn_output, kv
        else:
            q = self.q_proj(hidden_states)
            q = q.reshape(1, shape2, self.config.num_attention_heads, self.head_dim)
            q = self.q_norm(q)

            k = self.k_proj(hidden_states)
            k = k.reshape(1, shape2, self.config.num_key_value_heads, self.head_dim)
            k = self.k_norm(k)
            v = self.v_proj(hidden_states)  # (B, SeqLen, nKvHead * dHead)

            q = self.apply_rotary_pos_emb(q, cos, sin)
            q = q.transpose(1,2)
            k = self.apply_rotary_pos_emb(k, cos, sin)
            v = v.reshape(1, shape2, self.config.num_key_value_heads, self.head_dim)
            kv = torch.concat([k, v], dim=0).unsqueeze(1)
            key: torch.Tensor = k.permute(0, 2, 3, 1)
            value: torch.Tensor = v.transpose(1,2)
            qss = q.split(1, dim=1)
            kss = key.split(1, dim=1, )
            vss = value.split(1, dim=1)
            ass = [torch.matmul(qss[idx], kss[idx//self.num_key_value_groups]) * self.scaling + attention_mask
                    for idx in range((self.config.num_attention_heads))]
            ass = [nn.functional.softmax(ass[idx], dim=-1)
                    for idx in range((self.config.num_attention_heads))]
            ass = [torch.matmul(ass[idx], vss[idx//self.num_key_value_groups])
                    for idx in range((self.config.num_attention_heads))]
            attn_output = torch.concat(ass, dim=1)
            attn_output = attn_output.transpose(1,2).reshape(1, shape2, self.config.num_attention_heads*self.config.head_dim)
            attn_output = self.o_proj(attn_output)

            return attn_output, kv

class Gemma3NeMlp(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_activation]

    def forward(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj

class Gemma3NeDecoderLayer(nn.Module):
    def __init__(self, config, layer_idx: int, inPrefill):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.layer_idx = layer_idx
        self.self_attn = Gemma3NeAttention(config=config, layer_idx=layer_idx, inPrefill=inPrefill)
        self.mlp = Gemma3NeMlp(config)
        self.input_layernorm = Gemma3NeRmsNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Gemma3NeRmsNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.pre_feedforward_layernorm = Gemma3NeRmsNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.post_feedforward_layernorm = Gemma3NeRmsNorm(self.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: torch.Tensor,
        kvCache: torch.Tensor,
        shape2: torch.Tensor,
        shape3: torch.Tensor,
        shapeDiff: torch.Tensor,
    ) -> torch.Tensor:

        r = x
        x = self.input_layernorm(x)
        x, kv = self.self_attn.forward(x, cos, sin, mask, kvCache, shape2, shape3, shapeDiff)
        x = self.post_attention_layernorm(x)
        x = r + x
        r = x
        x = self.pre_feedforward_layernorm(x)
        x = self.mlp.forward(x)
        x = self.post_feedforward_layernorm(x)
        x = r + x

        return x, kv

class Gemma3NeTextModel(nn.Module):

    def __init__(self, config, outputMode, seqLen, inPrefill):
        super().__init__()
        self.config = config
        self.inPrefill = inPrefill
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.outputMode = outputMode
        self.rot = NeRotaryEmbedding(config)
        self.layers = nn.ModuleList(
            [Gemma3NeDecoderLayer(config, layer_idx, inPrefill) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Gemma3NeRmsNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.head = Gemma3NeHead(config)
        if not self.inPrefill:
            kvCache = torch.zeros(2, config.num_hidden_layers, seqLen, config.num_key_value_heads, config.head_dim)
            self.register_buffer("kvCache", kvCache, persistent=False)
        else:
            self.kvCache = None


    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        posIds: torch.Tensor,
    ) -> torch.Tensor:
        if not self.inPrefill:
            posIds = posIds[:, 0:1]
            x = x[:, :, 0:self.config.hidden_size]
        posIds = posIds.squeeze(1)
        shape3=mask.shape[3] if not self.inPrefill else None
        shape2=mask.shape[2]
        shapeDiff = shape3-shape2 if not self.inPrefill else None

        cos, sin = self.rot(posIds)
        cos = cos.transpose(1,3)
        sin = sin.transpose(1,3)

        kvs = []
        for layer in self.layers:
            x, kv = layer(x, cos, sin, mask, self.kvCache, shape2, shape3, shapeDiff)
            kvs.append(kv)
        kvs = torch.concat(kvs, dim=1)

        if self.outputMode == OutputMode.INTERMEDIATE:
            return x, kvs,

        if self.inPrefill:
            x = x[:,0:64,:]
        else:
            x = x[:,0:1,:]
        x = self.norm(x)

        if self.outputMode == OutputMode.LAST:
            return x, kvs
        elif self.outputMode == OutputMode.INTEGRATED_HEAD:
            logitsTuple = self.head(x)
            return logitsTuple, kvs

class Gemma3NeHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        vocab_per_head = config.vocab_size // 3
        vocab_remainder = config.vocab_size % 3
        self.lm_head_1 = nn.Linear(config.hidden_size, vocab_per_head, bias=False)
        self.lm_head_2 = nn.Linear(config.hidden_size, vocab_per_head, bias=False)
        self.lm_head_3 = nn.Linear(config.hidden_size, vocab_per_head + vocab_remainder, bias=False)

    def forward(self, last_embed: torch.Tensor):
        logits_1 = self.lm_head_1(last_embed)
        logits_2 = self.lm_head_2(last_embed)
        logits_3 = self.lm_head_3(last_embed)
        return logits_1, logits_2, logits_3


class Gemma3NeTextScaledWordEmbedding(nn.Embedding):

    def __init__(self, num_embeddings: int, embedding_dim: int, padding_idx: int, embed_scale: float = 1.0):
        super().__init__(num_embeddings, embedding_dim, padding_idx)
        self.embed_scale = torch.tensor(embed_scale)

    def forward(self, input_ids: torch.Tensor):
        return super().forward(input_ids) * self.embed_scale

class Gemma3NeWordEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed_tokens = Gemma3NeTextScaledWordEmbedding(config.vocab_size, config.hidden_size, config.pad_token_id, embed_scale=config.hidden_size**0.5)

    def forward(
        self,
        # (B, S)
        input_ids: torch.LongTensor
        ) -> torch.Tensor:
        # before shape manipulations: (B, S, D)
        inputs_embeds = self.embed_tokens(input_ids)

        return inputs_embeds
