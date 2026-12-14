import torch
from torch import nn
from transformers.activations import ACT2FN
from typing import Tuple
from enum import Enum
import math

class OutputMode(Enum):
    INTERMEDIATE = "intermediate"
    LAST = "last"
    INTEGRATED_HEAD = "integratedHead"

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
    

class RotaryEmbedding(nn.Module):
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
        inv_freq = inv_freq.to(torch.float16).unsqueeze(0).unsqueeze(-1)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def calculate_cos_sin_for(self, position_ids):
        inv_freq_expanded = self.inv_freq # shape: (1, D, 1)
        freqs = torch.matmul(inv_freq_expanded, position_ids) # (1, D, S)
        freqs = freqs.transpose(1, 2)

        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos()
        sin = emb.sin()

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
        position_ids = position_ids.unsqueeze(0).unsqueeze(0) # (1, 1, S)
        return self.calculate_cos_sin_for(position_ids)

class NeRmsNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6, use_log=True):
        super().__init__()
        self.hidden_size_log = torch.tensor([math.log(hidden_size)])
        self.variance_epsilon_log = torch.tensor([math.log(eps)])
        self.weight = nn.Parameter(torch.rand(hidden_size))
        self.variance_epsilon = eps
        self.max_clip = 3e2
        self.use_log = use_log
        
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
        if not self.use_log:
            # hidden_states = torch.clamp(hidden_states, min=-1000, max=1000)
            variance = (hidden_states * hidden_states).mean(-1, keepdim=True)
            # variance = torch.clamp(variance, min=self.variance_epsilon, max=self.max_clip)
            hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
            res = (self.weight.view(1, 1, -1) * hidden_states)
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
            weights = self.weight.view(1, 1, -1)
            hidden_states = weights * hidden_states
            return hidden_states

class NeAttention(nn.Module):

    def __init__(self, config, layer_idx: int, inPrefill=False):
        super().__init__()
        self.config = config
        self.inPrefill = inPrefill
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5

    def rest_of_attention(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        kvCache: torch.Tensor,
        attention_mask: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        shape2: torch.Tensor,
        shape3: torch.Tensor,
        shapeDiff: torch.Tensor,
    ):
        v = self.v_proj(hidden_states)  # (B, SeqLen, nKvHead * dHead)

        cos, sin = position_embeddings
        q = self.apply_rotary_pos_emb(q, cos, sin)
        q = q.transpose(1,2)
        k = self.apply_rotary_pos_emb(k, cos, sin)
        v = v.reshape(1, shape2, self.config.num_key_value_heads, self.head_dim)
        kv = torch.concat([k, v], dim=0).unsqueeze(1)

        if not self.inPrefill:
            key = kvCache[0:1, self.layer_idx:self.layer_idx+1, :shapeDiff, :, :]
            key = torch.concat([key, k.unsqueeze(0)], dim=2)
            value = kvCache[1:2, self.layer_idx:self.layer_idx+1, :shapeDiff, :, :]
            value = torch.concat([value, v.unsqueeze(0)], dim=2)
            key = key.squeeze(0).permute(0, 2, 3, 1)
            value = value.squeeze(0)
            keyss = [key for _ in range(self.num_key_value_groups)]
            key = torch.stack(keyss, dim=2)
            key = key.reshape(1, self.config.num_attention_heads, self.head_dim, shape3)
            # key = key.unsqueeze(2).expand(1, self.config.num_key_value_heads, self.num_key_value_groups, self.head_dim, shape3).reshape(1, self.config.num_attention_heads, self.head_dim, shape3)
            attn_weights = torch.matmul(q, key) * self.scaling
            attn_weights = attn_weights + attention_mask
            attn_weights = nn.functional.softmax(attn_weights, dim=-1)
            valuess = [value for _ in range(self.num_key_value_groups)]
            value = torch.stack(valuess, dim=3)
            value = value.reshape(1, shape3, self.config.num_attention_heads, self.head_dim)
            # value = value.unsqueeze(3).expand(1, shape3, self.config.num_key_value_heads, self.num_key_value_groups, self.head_dim).reshape(1, shape3, self.config.num_attention_heads, self.head_dim)
            value = value.transpose(1,2)
            attn_output = torch.matmul(attn_weights, value)
        else:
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
    
    def apply_rotary_pos_emb(self, x, cos, sin):
        """Apply rotary position embedding to input tensor."""
        x1 = x[:, :, :, :self.head_dim // 2]
        x2 = x[:, :, :, self.head_dim // 2:]
        x_rot = torch.cat([-x2, x1], dim=-1)
        return x * cos + x_rot * sin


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
        x = r + x
        r = x
        x = self.post_attention_layernorm(x)
        x = self.mlp.forward(x)
        x = r + x
        
        return x, kv
    

    
class NeModel(nn.Module):

    def __init__(self, config, outputMode, inPrefill=False):
        super().__init__()
        self.config = config
        self.inPrefill = inPrefill
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.outputMode = outputMode
        self.rot = NeRotaryEmbedding(config)
        
        # Create kvCache buffer like in stride.ipynb
        # Shape: (2, num_layers, seq_len, num_heads, head_dim)
        # Note: seq_len will be defined in subclass, using placeholder here
        

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        posIds: torch.Tensor,
    ) -> torch.Tensor:
        # Add auxiliary slicing ops for ext mode like stride.ipynb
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
        
        # Common processing for LAST and INTEGRATED_HEAD modes
        if self.inPrefill:
            # pass
            x = x[:,0:64,:]
        else:
            x = x[:,0:1,:]
        x = self.norm(x)
        
        if self.outputMode == OutputMode.LAST:
            return x, kvs
        elif self.outputMode == OutputMode.INTEGRATED_HEAD:
            logitsTuple = self.head(x)
            return logitsTuple, kvs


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
        inputs_embeds = self.embed_tokens(input_ids)

        return inputs_embeds

  
class NeHead(nn.Module):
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