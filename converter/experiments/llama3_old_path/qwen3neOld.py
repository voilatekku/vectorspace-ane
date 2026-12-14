# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
from llama3ne.attention import *
from transformers.activations import ACT2FN
from transformers.models.qwen3 import modeling_qwen3
import math
from NEModels import *


class Qwen3NERMSNorm(NeRmsNorm):
    pass
        
class Qwen3NEAttention(NeAttention):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.q_proj = nn.Conv2d(config.hidden_size, config.num_attention_heads * self.head_dim, 1, bias=config.attention_bias)
        self.v_proj = nn.Conv2d(config.hidden_size, config.num_key_value_heads * self.head_dim, 1, bias=config.attention_bias)
        self.k_proj = nn.Conv2d(config.hidden_size, config.num_key_value_heads * self.head_dim, 1, bias=config.attention_bias)
        self.o_proj = nn.Conv2d(config.num_attention_heads * self.head_dim, config.hidden_size, 1, bias=config.attention_bias)
        self.q_norm = Qwen3NERMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3NERMSNorm(self.head_dim, eps=config.rms_norm_eps)
        
    def forward(
        self,
        hidden_states: torch.Tensor,
        cos,
        sin,
        attention_mask: torch.Tensor, # need to be given in (B, Sv, 1, Sq),
        keyCache: torch.Tensor = None,
        valueCache: torch.Tensor = None,
        **kwargs
    ):
        query: torch.Tensor = self.q_proj(hidden_states)
        mq = query.split(self.config.head_dim, dim=1)
        mq = [self.q_norm(q) for q in mq]
        
        key = self.k_proj(hidden_states)
        mk = key.split(self.config.head_dim, dim=1)
        mk = [self.k_norm(k) for k in mk]
        position_embeddings = (cos, sin)
        attn_output, singleKey, singleValue = self.rest_of_attention(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            keyCache=keyCache,
            valueCache=valueCache,
            attention_mask=attention_mask,
            mh_q=mq,
            mh_k=mk
        )
        
        return attn_output, singleKey, singleValue
    
class Qwen3NEMLP(NeMlp):
    def __init__(self, config):
        super().__init__(config)
        self.gate_proj = nn.Conv2d(self.hidden_size, self.intermediate_size, 1, bias=False)
        self.up_proj = nn.Conv2d(self.hidden_size, self.intermediate_size, 1, bias=False)
        self.down_proj = nn.Conv2d(self.intermediate_size, self.hidden_size, 1, bias=False)

class Qwen3NEDecoderLayer(NeDecoderLayer):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.self_attn = Qwen3NEAttention(config=config, layer_idx=layer_idx)
        self.mlp = Qwen3NEMLP(config)
        self.input_layernorm = Qwen3NERMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3NERMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        

class Qwen3NEModel(NeModel):
    def __init__(self, config, shouldNorm):
        super().__init__(config, shouldNorm)
        self.layers = NeSequential(
            *[Qwen3NEDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Qwen3NERMSNorm(config.hidden_size, eps=config.rms_norm_eps)
    