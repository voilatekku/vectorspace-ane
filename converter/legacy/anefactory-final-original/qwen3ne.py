from llama3ne.attention import *
from transformers.activations import ACT2FN
from transformers.models.qwen3 import modeling_qwen3
import math
from NEModels import *


class Qwen3NERMSNorm(NeRmsNorm):
    pass
        
class Qwen3NEAttention(NeAttention):
    def __init__(self, config, layer_idx, inPrefill=False):
        super().__init__(config, layer_idx, inPrefill)
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias)
        self.q_heads_proj = nn.ModuleList([
            nn.Linear(config.hidden_size, self.head_dim, bias=config.attention_bias) for _ in range(config.num_attention_heads)
        ])
        self.v_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.v_heads_proj = nn.ModuleList([
            nn.Linear(config.hidden_size, self.head_dim, bias=config.attention_bias) for _ in range(config.num_key_value_heads)
        ])
        self.k_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.k_heads_proj = nn.ModuleList([
            nn.Linear(config.hidden_size, self.head_dim, bias=config.attention_bias) for _ in range(config.num_key_value_heads)
        ])
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias)
        self.q_norm = Qwen3NERMSNorm(self.head_dim, eps=config.rms_norm_eps, use_log=True)
        self.k_norm = Qwen3NERMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.attention_head_group_size = config.num_attention_heads//config.num_key_value_heads
        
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
        elif False:
            attentionOutputs = []
            singleKeys = []
            singleValues = []
            for head_idx in range(self.config.num_attention_heads):
                kv_index = head_idx // self.attention_head_group_size
                q = self.q_heads_proj[head_idx](hidden_states).unsqueeze(2) # 1, sq, hd
                q = self.q_norm(q) # 1, sq, 1, hd
                q = self.apply_rotary_pos_emb(q,cos,sin)
                if head_idx % self.attention_head_group_size == 0:
                    k = self.k_heads_proj[kv_index](hidden_states)
                    k = self.k_norm(k.unsqueeze(2)) # 1, sq, 1, hd
                    k = self.apply_rotary_pos_emb(k,cos,sin) # 1, sq, 1, hd
                    singleKeys.append(k)
                    k_cached = kvCache[0:1, self.layer_idx:self.layer_idx+1, :shapeDiff, kv_index:kv_index+1, :].squeeze(0) #1, sk, 1, hd
                    k = torch.concat([k_cached, k], dim=1) # 1,sk, 1, hd
                a = torch.matmul(q.transpose(1,2), k.permute(0,2,3,1)) * self.scaling # 1, 1, sq, sk
                a = attention_mask + a
                a = torch.softmax(a, dim = 3)
                if head_idx % self.attention_head_group_size == 0:
                    v = self.v_heads_proj[kv_index](hidden_states).unsqueeze(2) # 1, sq, 1, hd
                    v_cached = kvCache[1:2, self.layer_idx:self.layer_idx+1, :shapeDiff, kv_index:kv_index+1, :].squeeze(0) #1, sk, 1, hd
                    singleValues.append(v)
                    v = torch.concat([v_cached, v], dim=1) # 1,sk, 1, hd
                a = torch.matmul(a, v.transpose(1,2)) #1, 1, sq, hd
                attentionOutputs.append(a)
            a = torch.concat(attentionOutputs, dim = 1) #1, number of attention heads, sq, hd
            a = a.transpose(1,2).reshape(1, shape2, self.config.num_attention_heads * self.head_dim)
            a = self.o_proj(a)
            k_list = torch.concat(singleKeys, dim = 2).unsqueeze(0)
            v_list = torch.concat(singleValues, dim = 2).unsqueeze(0)
            kv = torch.concat([k_list,v_list], dim = 0) #2, 1, Sq, number of kv head, hd
            return a, kv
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
    
class Qwen3NEMLP(NeMlp):
    def __init__(self, config):
        super().__init__(config)
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)

class Qwen3NEDecoderLayer(NeDecoderLayer):
    def __init__(self, config, layer_idx, inPrefill):
        super().__init__(config, layer_idx, )
        self.self_attn = Qwen3NEAttention(config=config, layer_idx=layer_idx, inPrefill=inPrefill)
        self.mlp = Qwen3NEMLP(config)
        self.input_layernorm = Qwen3NERMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3NERMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        

class Qwen3NEModel(NeModel):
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
    