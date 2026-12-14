# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
from typing import Protocol
import torch
from torch import nn
import torch.fx.proxy
from transformers.models.llama import modeling_llama
from typing import Tuple, Optional
import copy
from constants import Constants
import math
from NEModels import *

EXTEND_SEQ_LEN = 1


class Llama3RotaryEmbedding(NeRotaryEmbedding):
    pass

    
class Llama3Attention(NeAttention):

    def __init__(self, config: modeling_llama.LlamaConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.q_proj = nn.Conv2d(config.hidden_size, config.num_attention_heads * self.head_dim, 1, bias=config.attention_bias)
        self.v_proj = nn.Conv2d(config.hidden_size, config.num_key_value_heads * self.head_dim, 1, bias=config.attention_bias)
        self.k_proj = nn.Conv2d(config.hidden_size, config.num_key_value_heads * self.head_dim, 1, bias=config.attention_bias)
        self.o_proj = nn.Conv2d(config.num_attention_heads * self.head_dim, config.hidden_size, 1, bias=config.attention_bias)
        
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor, # need to be given in (B, Sv, 1, Sq),
        keyCache: torch.Tensor,
        valueCache: torch.Tensor,
    ):
        # hidden_states： (B, Dhidden, 1, S)
        # self.debugDict["hidden_states"] = copy.deepcopy(hidden_states)
        query = self.q_proj(hidden_states) # (B, nHead * dHead, 1, S)
        # self.debugDict["query_projected"] = copy.deepcopy(query)
        key = self.k_proj(hidden_states) # (B, nKvHead * dHead, 1, S)
        # self.debugDict["key_projected"] = copy.deepcopy(key)

        mh_q = query.split(self.head_dim, dim=1) # n_head * (batch_size, head_dim, 1, S)
        mh_k = key.split(
            self.head_dim, dim=1)  # ! because llama uses group attention, this is 
        #  self.num_key_value_heads * (batch_size, headDim, 1, S)

        attn_output, singleKey, singleValue = self.rest_of_attention(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            keyCache=keyCache,
            valueCache=valueCache,
            attention_mask=attention_mask,
            mh_q=mh_q,
            mh_k=mh_k,
        )
        return attn_output, singleKey, singleValue


class Llama3MLP(NeMlp):
    def __init__(self, config):
        super().__init__(config)
        self.gate_proj = nn.Conv2d(self.hidden_size, self.intermediate_size, 1, bias=config.mlp_bias)
        self.up_proj = nn.Conv2d(self.hidden_size, self.intermediate_size, 1, bias=config.mlp_bias)
        self.down_proj = nn.Conv2d(self.intermediate_size, self.hidden_size, 1, bias=config.mlp_bias)

class Llama3RMSNorm(NeRmsNorm):
    pass


class Llama3DecoderLayer(NeDecoderLayer):
    def __init__(self, config, layer_idx: int):
        super().__init__(config, layer_idx)
        self.self_attn = Llama3Attention(config=config, layer_idx=layer_idx)
        self.mlp = Llama3MLP(config)
        self.input_layernorm = Llama3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Llama3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)


class Llama3WordEmbedding(NeWordEmbedding):
    pass


class Llama3Model(NeModel):

    def __init__(self, config, shouldNorm):
        super().__init__(config, shouldNorm)
        self.layers = NeSequential(
            *[Llama3DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Llama3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)


class Llama3Head(NeHead):
    pass
     
class Llama3Cache(nn.Module):
    def __init__(self, seqLen, config):
        super().__init__()
        self.seqLen = seqLen
        self.cacheDim = config.num_key_value_heads * config.head_dim
        numLayers = config.num_hidden_layers
        self.keyCacheShape = (1, seqLen-1, numLayers, self.cacheDim)
        self.valueCacheShape = (1, self.cacheDim, numLayers, seqLen-1)
        self.register_buffer("keyCache", torch.zeros(size=self.keyCacheShape))
        # SPECIAL NOTE: Should stateful model be resumed later, valueCache must have the same shape as keyCache
        self.register_buffer("valueCache", torch.zeros(size=self.valueCacheShape))
    
    def forward(self, keyToCache: torch.Tensor, valueToCache: torch.Tensor, lastTokenIdx: torch.Tensor):
        # assuming lastTokenIdx < seqLen for now
        if valueToCache.shape[3] == 1:
            # keyToCache shape for ext: (1, 1, 16, 512)
            # valueCache shape for ext: (1, 512, 16, 1)
            torch.updateKeyCache_(
                cache_tensor = self.keyCache,
                update_tensor = keyToCache,
                begin_token_index = lastTokenIdx,
                end_token_index = lastTokenIdx + 1
            )
            # valueToCache = valueToCache.transpose(1,3)
            torch.updateValueCache_(
                cache_tensor = self.valueCache,
                update_tensor = valueToCache,
                begin_token_index = lastTokenIdx,
                end_token_index = lastTokenIdx + 1
            )
        else:
            begin = torch.tensor([0], dtype=torch.int32)
            end = torch.tensor([self.seqLen-1], dtype=torch.int32)
            slicedKey = torch.sliceKey(
                tensor = keyToCache,
                token_start = begin,
                token_end = end
            )
            torch.updateKeyCache_(
                cache_tensor = self.keyCache,
                update_tensor = slicedKey,
                begin_token_index = begin,
                end_token_index = end
            )
            slicedValue: torch.Tensor = torch.sliceValue(
                tensor = valueToCache,
                token_start = begin,
                token_end = end
            )
            # slicedValue = slicedValue.transpose(1, 3)
            torch.updateValueCache_(
                cache_tensor = self.valueCache,
                update_tensor = slicedValue,
                begin_token_index = begin,
                end_token_index = end
            )
            
        # return torch.tensor([0], dtype=torch.int32)
        # for debug
        return self.keyCache.clone(), self.valueCache.clone()
