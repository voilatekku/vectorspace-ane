# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
import torch
from torch import nn
from transformers.activations import ACT2FN
from typing import Tuple, Optional
import math
from constants import Constants

from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
class NeRotaryEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        if hasattr(config, "rope_scaling") and config.rope_scaling is not None:
            self.rope_type = config.rope_scaling.get("rope_type", config.rope_scaling.get("type"))
        else:
            self.rope_type = "default"

        self.config = config
        self.rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]
        inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device = None)
        # A more rebust solution is to modify the implementation of the ROPE_INIT_FUNCTIONS, which has a line to convert everything into float32. For now:
        inv_freq = inv_freq.to(torch.float16)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def calculate_cos_sin_for(self, position_ids):
        inv_freq_expanded = self.inv_freq.unsqueeze(0).unsqueeze(-1).unsqueeze(-1)  # shape: (1, D, 1, 1)
        # inv_freq_expanded = inv_freq_expanded.float()
        # position_ids = position_ids.float()

        # Use einsum to compute the product over the contraction dimension (c) using the equation 'bchq,bkhc->bkhq'
        # Here, for position_ids_expanded: b=batch, c=1, h=1, q=sequence length;
        #       for inv_freq_expanded: b=batch, k=D, h=1, c=1.
        # The contraction over c gives you a result of shape (B, D, 1, S)
        freqs = torch.einsum('bchq,bkhc->bkhq', position_ids, inv_freq_expanded)

        emb = torch.cat((freqs, freqs), dim=1)
        cos = emb.cos()
        sin = emb.sin()

        # Advanced RoPE types (e.g. yarn) apply a post-processing scaling factor, equivalent to scaling attention
        cos = cos * self.attention_scaling
        sin = sin * self.attention_scaling

        return cos, sin

    @torch.no_grad()
    def forward(
        self, 
        position_ids,
        # used for compression
        **kwargs,
        ):
        # Core RoPE block
        # position_ids to shape (B, 1, 1, S)
        position_ids = position_ids.unsqueeze(0).unsqueeze(0).unsqueeze(0)
        return self.calculate_cos_sin_for(position_ids)

class NeRmsNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6, use_log=True):
        super().__init__()
        self.hidden_size_log = torch.tensor([math.log(hidden_size)])
        self.variance_epsilon_log = torch.tensor([math.log(eps)])
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
        self.max_clip = 3e2
        self.use_log = use_log
        
    def logsumexpCoreml(self, hidden_states):
        max_vals, _ = hidden_states.max(dim=1, keepdim=True)
        stable_exp = hidden_states - max_vals
        stable_exp = torch.logsumexp(stable_exp, dim=1, keepdim=True)
        res = max_vals + stable_exp
        return res

    def forward(
        self, 
        hidden_states: torch.Tensor,
        # Used for compressions
        **kwargs,
        ):
        if not self.use_log:
            # hidden_states = torch.clamp(hidden_states, min=-1000, max=1000)
            variance = (hidden_states * hidden_states).mean(1, keepdim=True)
            # variance = torch.clamp(variance, min=self.variance_epsilon, max=self.max_clip)
            hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
            res = (self.weight.view(1, -1, 1, 1) * hidden_states)
            return res
        else:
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
            weights = self.weight.view(1, -1, 1, 1)
            hidden_states = weights * hidden_states
            return hidden_states
        

def rotate_half(x: torch.Tensor, head_dim: int) -> torch.Tensor:
    """
    Rotate half of the 'head_dim' dimension for a 4D tensor x.

    Shape of x is assumed to be: [batch_size, head_dim, 1, seq_length].
    """
    # Split along the head_dim dimension (dimension=1).
    half_d = head_dim // 2

    half_d_tensor = torch.tensor([half_d])
    head_dim_tensor = torch.tensor([head_dim])
    zero_tensor = torch.tensor([0])
    
    x1 = torch.sliceAlongDimOne(x, zero_tensor, half_d_tensor)
    x2 = torch.sliceAlongDimOne(x, half_d_tensor, head_dim_tensor)

    # Concatenate (-x2, x1) along the head_dim
    return torch.cat([-x2, x1], dim=1)

def apply_rotary_pos_emb(x, cos, sin, head_dim):
    """
    Applies Rotary Position Embedding to a single 4D tensor x using cos and sin.

    Args:
        x:   [batch_size, head_dim, 1, seq_length]
        cos: [batch_size, seq_length, head_dim]
        sin: [batch_size, seq_length, head_dim]

    Returns:
        The rotary-embedded tensor of the same shape as x.
    """
    # Rotate half of x along the head_dim
    x_rot = rotate_half(x, head_dim)
    x_cos = x * cos
    x_sin = x_rot * sin

    return x_cos + x_sin

class NeAttention(nn.Module):

    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.n_head = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads

    def apply_rotary_to_splits(self, mh, cos, sin, num_heads):
        result = []
        for i in range(num_heads):
            result.append(apply_rotary_pos_emb(mh[i], cos, sin, self.head_dim))
        return result

    def rest_of_attention(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        keyCache: torch.Tensor,
        valueCache: torch.Tensor,
        attention_mask: torch.Tensor,
        mh_q, # list of tensors
        mh_k,
    ):
        singleValue = self.v_proj(hidden_states) # (B, nKvHead * dHead, 1, S)
        # self.debugDict["value_projected"] = copy.deepcopy(value)

        # it appears that cos[..., begin:end] will trigger advanced indexing because begin and end are tensors
        cos, sin = position_embeddings
        #带上位置信息
        mh_q = self.apply_rotary_to_splits(mh_q, cos, sin, self.config.num_attention_heads)
        # self.debugDict["query_positioned"] = copy.deepcopy(mh_q)
        mh_k = self.apply_rotary_to_splits(mh_k, cos, sin, self.config.num_key_value_heads)
        # self.debugDict["key_positioned"] = copy.deepcopy(mh_k)
        
        singleKey = torch.cat(mh_k, dim=1)
        singleKey = singleKey.transpose(1,3)
        key = torch.concat(
            tensors=(keyCache, singleKey),
            dim=1
        )
        value = torch.concat(
            tensors=(valueCache, singleValue),
            dim=3
        )

        # Cond: same size for prefill and ext
        mh_v = value.split(self.head_dim, dim=1)
        mh_k = key.split(self.head_dim, dim=3)
        attn_weights = []
        # n_head * (batch_size, Sk,  1, Sq)
        # use a mod trick in the loop
        for i in range(self.config.num_key_value_heads):
            for j in range(self.num_key_value_groups):
                index = i * self.num_key_value_groups + j
                
                # 'bdxi, bdxj -> bixj' is not a supported einsum in core ml. see https://apple.github.io/coremltools/source/coremltools.converters.mil.mil.ops.defs.html#coremltools.converters.mil.mil.ops.defs.iOS15.linear.einsum
                # Cond: one mh_q is [1, head_dim, 1, S] for prefill, one mh_q is [1, head_dim, 1, 1] for ext. The for einsum result, ext: 
                single_head_weight = torch.einsum('bchq,bkhc->bkhq', mh_q[index], mh_k[i]) * self.scaling
                attn_weights.append(single_head_weight)
        # self.debugDict["QVs"] = copy.deepcopy([aw.transpose(1,3) for aw in attn_weights])
        # there is a slice key_states.shape[-2] in the original impl for some reason, so we do an assert here just in case

        # shapeOne = torch.shapeInOne(attention_mask)
        # zero_tensor = torch.tensor([0])
        for head_idx in range(self.config.num_attention_heads):
            attn = attn_weights[head_idx]
            attn_weights[head_idx] = attn + attention_mask
            
        # the original impl softmax up to float 32, but ANE uses float 16
        # attn_weights = [nn.functional.softmax(aw, dim=-1, dtype=torch.float32).to(query.dtype) for aw in attn_weights]
        attn_weights = [nn.functional.softmax(aw, dim=1) for aw in attn_weights]
        # self.debugDict["softmaxed"] = copy.deepcopy([aw.transpose(1,3) for aw in attn_weights])
        attn_output = []
        # n_head * (batch_size, dValue/dHead,  1, S)
        for i in range(self.config.num_key_value_heads):
            for j in range(self.num_key_value_groups):
                index = i * self.num_key_value_groups + j
                attn = attn_weights[index]
                vv = mh_v[i]
                # bqis,bdis->bdiq not supported
                single_attention = torch.einsum('bkhq,bchk->bchq', attn, vv)
                attn_output.append(single_attention)
            # [1, head_dim, 1, seqlen]
        # self.debugDict["QKV"] = copy.deepcopy(attn_output)
        # print("attn_output len", len(attn_output)) #32
        attn_output = torch.cat(attn_output, dim=1)
        # print("attn_output.shape", attn_output.shape)
        # (batch, num_heads * d_head, 1, seqlen)
        attn_output = self.o_proj(attn_output)
        return attn_output, singleKey, singleValue


class NeMlp(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj


class NeDecoderLayer(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.layer_idx = layer_idx

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        position_embeddings:Tuple[torch.Tensor, torch.Tensor],
        keyCache,
        valueCache,
    ) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:
        
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, singleKey, singleValue = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_embeddings=position_embeddings,
            keyCache = keyCache,
            valueCache = valueCache
        )
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states, singleKey, singleValue
    

class NeSequential(nn.Sequential):
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        keyCache: torch.Tensor,
        valueCache: torch.Tensor,
    ):  
        keyCacheList = keyCache.split(1, dim=2)
        valueCacheList = valueCache.split(1, dim=2)
        keyToCache = []
        valueToCache = []
        for i, module in enumerate(self):
            layerKey = keyCacheList[i]
            layerValue = valueCacheList[i]
            hidden_states, singleKey, singleValue = module(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_embeddings=position_embeddings,
                keyCache=layerKey,
                valueCache=layerValue
            )
            keyToCache.append(singleKey)
            valueToCache.append(singleValue)
        keyToCache = torch.concat(
            keyToCache,
            dim=2
        )
        valueToCache = torch.concat(
            valueToCache,
            dim=2
        )
        return hidden_states, keyToCache, valueToCache
    
class NeModel(nn.Module):

    def __init__(self, config, shouldNorm):
        super().__init__()
        self.config = config
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.shouldNorm = shouldNorm
        # self.keyCacheShape = (
        #     1,
        #     Constants.maxSeqLen - EXTEND_SEQ_LEN,
        #     config.num_hidden_layers,
        #     config.num_key_value_heads * config.head_dim,
        # )
        # self.valueCacheShape = (
        #     1,
        #     config.num_key_value_heads * config.head_dim,
        #     config.num_hidden_layers,
        #     Constants.maxSeqLen - EXTEND_SEQ_LEN,
        # )
        # self.keyCache = None
        # self.valueCache = None
        # self.register_buffer("keyCache", torch.zeros(size=self.keyCacheShape))
        # self.register_buffer("valueCache", torch.zeros(size=self.keyCacheShape))
        

    def forward(
        self,
        inputs_embeds: Optional[torch.FloatTensor],
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        keyCache: torch.Tensor,
        valueCache: torch.Tensor,
    ) -> torch.Tensor:
        
        position_embeddings = (cos, sin)
        inputs_embeds, keyToCache, valueToCache = self.layers(
            inputs_embeds, 
            attention_mask, 
            position_embeddings, 
            keyCache,
            valueCache
        )
        if self.shouldNorm:
            inputs_embeds = self.norm(inputs_embeds)
        
        return inputs_embeds, keyToCache, valueToCache


class NeWordEmbedding(nn.Module):
    """
    Simple look up for word embeddings
    """
    def __init__(self, config):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        
    def forward(
        self,
        # (B, S)
        input_ids: torch.LongTensor
        ) -> torch.Tensor:
        # before shape manipulations: (B, S, D)
        inputs_embeds = self.embed_tokens(input_ids).transpose(1,2).unsqueeze(2)

        return inputs_embeds

  
class NeHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        vocab_per_head = config.vocab_size // 3
        vocab_remainder = config.vocab_size % 3
        self.lm_head_1 = nn.Conv2d(config.hidden_size, vocab_per_head, 1, bias=False)
        self.lm_head_2 = nn.Conv2d(config.hidden_size, vocab_per_head, 1, bias=False)
        self.lm_head_3 = nn.Conv2d(config.hidden_size, vocab_per_head + vocab_remainder, 1, bias=False)
    
    def forward(self, last_embed: torch.Tensor):
        logits_1 = self.lm_head_1(last_embed)
        logits_2 = self.lm_head_2(last_embed)
        logits_3 = self.lm_head_3(last_embed)
        logits = torch.cat([logits_1, logits_2, logits_3], dim=1)
        return logits.squeeze(2).transpose(1,2)
    
class NeHeadNoSplit(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.lm_head = nn.Conv2d(config.hidden_size, config.vocab_size, 1, bias=False)
    
    def forward(self, last_embed: torch.Tensor):
        logits = self.lm_head(last_embed)
        return logits.squeeze(2).transpose(1,2)