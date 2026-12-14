# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from transformers import LlamaConfig
from transformers.models.llama import modeling_llama
from llama3ne.attention import Llama3Attention, Llama3MLP, Llama3RMSNorm, Llama3DecoderLayer, Llama3Model, Llama3RotaryEmbedding
from llama3ne.originals import LlamaAttention

@pytest.fixture
def llama_config():
    # Replace the path below with the path to your local Llama config directory
    config = LlamaConfig.from_pretrained("<HOME>/files/code/Llama-3.2-1B")
    config._attn_implementation = "eager"
    return config

def torchTensor2Ane(torchTensor):
    # (B, S, D) to (B, D, 1, S)
    return torchTensor.permute(0, 2, 1).unsqueeze(2)

def llamaAttentionTensor2Ane(tensor):
    # tensor: (B, nHead, S, head_dim)
    # Permute to (B, S, nHead, head_dim) so that S is in the right place for later operations.
    tensor = tensor.permute(0, 2, 1, 3)
    # Merge nHead and head_dim into a single channel dimension: (B, S, nHead * head_dim)
    B, S, _, _ = tensor.shape
    tensor = tensor.reshape(B, S, -1)
    # Now use the same conversion as torchTensor2Ane: (B, S, D) -> (B, D, 1, S)
    return tensor.permute(0, 2, 1).unsqueeze(2)

def splitAne2LlamaAttention(tensors):
    # [n_head * (B, Dhead, 1, S)] to # (B, nHead, Dhead, S)
    batch_size, d_head, _, seq_length = tensors[0].shape
    n_head = len(tensors)
    
    tensor = torch.cat(tensors, dim=1)  # (B, D, 1, S) where D = n_head * Dhead
    tensor = tensor.squeeze(2).reshape(batch_size, n_head, d_head, seq_length)  # (B, nHead, Dhead, S)
    return tensor


def compareTensors(torchTensor, aneTensor):
    torchTensor = torchTensor2Ane(torchTensor)
    assert torch.allclose(torchTensor, aneTensor, atol=1e-5)

def compareDebugDicts(torchDict, aneDict):
    for item in torchDict.keys():
        torchTensor = torchDict[item]
        aneTensor = aneDict[item]
        print("Comparing", item)
        if item == "hidden_states":
            torchTensor = torchTensor2Ane(torchTensor)
            assert torch.allclose(torchTensor, aneTensor)
        elif item in ["query_projected", "key_projected", "value_projected"]:
            torchTensor = llamaAttentionTensor2Ane(torchTensor)
            assert torch.allclose(torchTensor, aneTensor)
        elif item in ["query_positioned", "key_positioned", 'QKV']:
            aneTensor = splitAne2LlamaAttention(aneTensor).permute(0, 1, 3, 2) # (B, nHead, S, Dhead)
            assert torch.allclose(torchTensor, aneTensor, atol=1e-3)
        elif item in ['QVs', 'softmaxed', 'droppedout']:
            aneTensor = splitAne2LlamaAttention(aneTensor)
            assert torch.allclose(torchTensor, aneTensor, atol=1e-5)

from transformers.models.llama import modeling_llama
def test_original_attention(llama_config):
    modeling_llama.LlamaAttention
    print(llama_config)
    assert(False)


def test_llama_attention_equivalence(llama_config):

    layer_idx = 0
    seqLen = 128
    helper = LLama3InferenceHelper(
        maxSeqLen=seqLen,
        userPrompt="What is the capital of France?"
    )
    emb = Llama3WordEmbedding.from_pretrained(
        "<HOME>/files/code/Llama-3.2-1B",
    ).eval()
    hs = emb.forward(
        input_ids=helper.paddedTokenIDs
    )
    hidden_states = hs.squeeze(2).permute(0, 2, 1)

    attentionMask = helper.attentionMaskForOriginalCausualLM
    am = helper.attentionMask

    cos = torch.rand((1, seqLen, 64))
    sin = torch.rand((1, seqLen, 64))
    position_embeddings = (cos, sin)
    ps = (cos.transpose(1, 2).unsqueeze(2), sin.transpose(1, 2).unsqueeze(2))

    begin_token_index = torch.tensor([0], dtype=torch.int32)
    end_token_index = torch.tensor([19], dtype=torch.int32)

    # Instantiate both attention implementations
    attn1 = LlamaAttention(llama_config, layer_idx)
    # llama_config.torch_dtype = torch.float32
        
    llama_config.torch_dtype = torch.float32
    attn2 = Llama3Attention(llama_config, layer_idx)

    attn1.eval()
    attn2.eval()
    # print("keys:", attn2.state_dict()["q_proj.bias"])
    state_dict = attn1.state_dict()

    proj_keys = ['q_proj.weight', 'k_proj.weight', 'v_proj.weight', 'o_proj.weight']
    for key in proj_keys:
        if key in state_dict:
            weight = state_dict[key]
            state_dict[key] = weight.unsqueeze(-1).unsqueeze(-1)
    attn2.load_state_dict(state_dict, strict=False)

    with torch.no_grad():
        output1 = attn1(hidden_states=hidden_states, position_embeddings=position_embeddings, attention_mask = attentionMask)[0]
        output1 = output1.permute(0, 2, 1).unsqueeze(2)
        output2 = attn2(hidden_states=hs, position_embeddings=ps, attention_mask = am, kv_cache = None, begin_token_index = begin_token_index, end_token_index = end_token_index)
    
    print("output1", output1)
    print("output2", output2)

    assert torch.allclose(output1, output2, atol=1e-7, equal_nan=False)

def rotate_half(x):

    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):

    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed

def test_apply_rotary_pos_emb():
    batch_size = 2
    num_heads = 3
    seq_len = 4
    head_dim = 8

    # Case 1: Tensors with shape [batch, heads, seq_len, head_dim]
    q = torch.rand(batch_size, num_heads, seq_len, head_dim)
    k = torch.rand(batch_size, num_heads, seq_len, head_dim)
    # cos and sin should have shape [batch, seq_len, head_dim]
    cos = torch.rand(batch_size, seq_len, head_dim)
    sin = torch.rand(batch_size, seq_len, head_dim)
    
    q_embed, k_embed = apply_rotary_pos_emb(q, k, cos, sin)
    # Check if the output shapes match the input shapes
    assert q_embed.shape == q.shape
    assert k_embed.shape == k.shape


# from llama3ne.attention import apply_rotary_pos_emb_q

from llama3ne.attention import apply_rotary_pos_emb_new
def test_rotary_pos_emb_equivalence():
    # Set dimensions: use one head for the new implementation
    batch_size = 2
    seq_length = 6
    head_dim = 8  # must be even

    # 1. Create random tensors for the original implementation.
    q_orig = torch.randn(batch_size, 4, seq_length, head_dim)
    k_orig = torch.randn(batch_size, 1, seq_length, head_dim)
    # cos and sin are of shape (B, seq_length, head_dim) for original,
    # then unsqueezed along dim=1 inside apply_rotary_pos_emb.
    cos_orig = torch.randn(batch_size, seq_length, head_dim)
    sin_orig = torch.randn(batch_size, seq_length, head_dim)

    # 2. Create new input tensors by converting the original ones.
    # New q and k should have shape (B, head_dim, 1, seq_length).
    q_new = q_orig.permute(0, 3, 1, 2).contiguous()
    k_new = k_orig.permute(0, 3, 1, 2).contiguous()


    # 3. Run the two functions.
    # Original output (expects unsqueeze_dim=1 to add a singleton dimension)
    q_out_orig, k_out_orig = apply_rotary_pos_emb(q_orig, k_orig, cos_orig, sin_orig, unsqueeze_dim=1)
    
    # New implementation: assumes inputs are in the new shape.
    q_out_new = apply_rotary_pos_emb_new(q_new, cos_orig.transpose(1, 2).unsqueeze(2), sin_orig.transpose(1, 2).unsqueeze(2))
    k_out_new = apply_rotary_pos_emb_new(k_new, cos_orig.transpose(1, 2).unsqueeze(2), sin_orig.transpose(1, 2).unsqueeze(2))

    # 4. Convert new outputs back to the original shape.
    # New output is (B, head_dim, 1, seq_length), so permute to (B, 1, seq_length, head_dim).
    q_out_new_back = q_out_new.permute(0, 2, 3, 1).contiguous()
    k_out_new_back = k_out_new.permute(0, 2, 3, 1).contiguous()

    # Check that the outputs are close.
    assert torch.allclose(q_out_orig, q_out_new_back, atol=1e-5), "Query outputs do not match"
    assert torch.allclose(k_out_orig, k_out_new_back, atol=1e-5), "Key outputs do not match"


def test_mlp_equivlance(llama_config):
    # Instantiate the model.
    oriMLP = modeling_llama.LlamaMLP(llama_config)
    aneMLP = Llama3MLP(llama_config)

    state_dict = oriMLP.state_dict()
    print("hihi", state_dict.keys())
    proj_keys = ['gate_proj.weight', 'up_proj.weight', 'down_proj.weight']
    for key in proj_keys:
        if key in state_dict:
            weight = state_dict[key]
            state_dict[key] = weight.unsqueeze(-1).unsqueeze(-1)
    aneMLP.load_state_dict(state_dict, strict=False)


    hidden_states = torch.randn(1, 4, 2048)
    hs = hidden_states.transpose(1,2).unsqueeze(2)
    
    # Run the forward pass.
    output1 = oriMLP(hidden_states)
    output1 = output1.transpose(1,2).unsqueeze(2)
    output2 = aneMLP(hs)
    assert torch.allclose(output1, output2)

def test_layerNorm_equivelance():
    oriNorm = modeling_llama.LlamaRMSNorm(2048)
    aneNorm = Llama3RMSNorm(2048)
    aneNorm.load_state_dict(oriNorm.state_dict())

    hidden_states = torch.randn(1, 4, 2048)
    hs = hidden_states.transpose(1,2).unsqueeze(2)

    output1 = oriNorm(hidden_states)
    output1 = output1.transpose(1,2).unsqueeze(2)
    output2 = aneNorm(hs)
    assert torch.allclose(output1, output2)

def test_decoderLayer_equivalence(llama_config):

    layer_idx = 0
    seqLen = 128
    helper = LLama3InferenceHelper(
        maxSeqLen=seqLen,
        userPrompt="What is the capital of France?"
    )
    emb = Llama3WordEmbedding.from_pretrained(
        "<HOME>/files/code/Llama-3.2-1B",
    ).eval()
    hs = emb.forward(
        input_ids=helper.paddedTokenIDs
    )
    hidden_states = hs.squeeze(2).permute(0, 2, 1)

    attentionMask = helper.attentionMaskForOriginalCausualLM
    am = helper.attentionMask
    cos = torch.rand((1, seqLen, 64))
    sin = torch.rand((1, seqLen, 64))
    position_embeddings = (cos, sin)
    ps = (cos.transpose(1, 2).unsqueeze(2), sin.transpose(1, 2).unsqueeze(2))

    begin_token_index = torch.tensor([0], dtype=torch.int32)
    end_token_index = torch.tensor([19], dtype=torch.int32)

    # Instantiate both attention implementations
    attn1 = modeling_llama.LlamaDecoderLayer(llama_config, layer_idx)
    # llama_config.torch_dtype = torch.float32
        
    llama_config.torch_dtype = torch.float32
    attn2 = Llama3DecoderLayer(llama_config, layer_idx)

    attn1.eval()
    attn2.eval()
    # print("keys:", attn2.state_dict()["q_proj.bias"])
    state_dict = attn1.state_dict()

    proj_keys = ['self_attn.q_proj.weight', 'self_attn.k_proj.weight', 'self_attn.v_proj.weight', 'self_attn.o_proj.weight', 'mlp.gate_proj.weight', 'mlp.up_proj.weight', 'mlp.down_proj.weight']
    for key in proj_keys:
        if key in state_dict:
            weight = state_dict[key]
            state_dict[key] = weight.unsqueeze(-1).unsqueeze(-1)
    attn2.load_state_dict(state_dict, strict=False)

    with torch.no_grad():
        output1 = attn1(hidden_states=hidden_states, position_embeddings=position_embeddings, attention_mask = attentionMask)[0]
        output1 = output1.permute(0, 2, 1).unsqueeze(2)
        output2 = attn2(hidden_states=hs, position_embeddings=ps, attention_mask = am, kv_cache = None, begin_token_index = None, end_token_index = None)

    assert torch.allclose(output1, output2, atol=1e-6, equal_nan=True)


def test_llama_rotary_embedding_runtime(llama_config):
    # Initialize the model instance with the given llama_config
    ori = modeling_llama.LlamaRotaryEmbedding(llama_config)
    ane = Llama3RotaryEmbedding(llama_config)
    
    # Define arbitrary batch size and sequence length for testing
    batch_size = 1
    seq_len = 10
    
    # Create a dummy input tensor (its content is not used, only device and dtype matter)
    x = torch.randn(batch_size, 1)
    
    # Create dummy position_ids with shape [batch_size, seq_len]
    position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch_size, seq_len)
    # Run the forward pass (this will trigger dynamic frequency update if applicable)
    cos1, sin1 = ori(x, position_ids)
    cos2, sin2 = ane(position_ids.unsqueeze(1).unsqueeze(1))
    
    cos2_mod = cos2.squeeze(2).permute(0, 2, 1)  # (B, 2*D, 1, S) -> (B, 2*D, S) -> (B, S, 2*D)
    sin2_mod = sin2.squeeze(2).permute(0, 2, 1)

    # Now both cos1 and cos2_mod, and sin1 and sin2_mod should have the shape (B, S, 2*D)
    assert torch.allclose(cos1, cos2_mod), "Cosine outputs differ"
    assert torch.allclose(sin1, sin2_mod), "Sine outputs differ"

from llama3ne.InferenceHelper import LLama3InferenceHelper

def test_model(llama_config):
    seqLen = 128
    helper = LLama3InferenceHelper(
        maxSeqLen=seqLen,
        userPrompt="What is the capital of France?"
    )
    emb = Llama3WordEmbedding.from_pretrained(
        "<HOME>/files/code/Llama-3.2-1B",
    ).eval()
    hs = emb.forward(
        input_ids=helper.paddedTokenIDs
    )
    hidden_states = hs.squeeze(2).permute(0, 2, 1)

    attentionMask = helper.attentionMaskForOriginalCausualLM
    am = helper.attentionMask

    # Instantiate both attention implementations
    attn1 = modeling_llama.LlamaModel.from_pretrained("<HOME>/files/code/Llama-3.2-1B", config=llama_config)
        
    attn2 = Llama3Model.from_pretrained("<HOME>/files/code/Llama-3.2-1B")

    attn1.eval()
    attn2.eval()

    with torch.no_grad():
        output1 = attn1(inputs_embeds=hidden_states, attention_mask = attentionMask)[0]
        output2 = attn2(inputs_embeds=hs, attention_mask = am)
    
    print("output1", output1)
    print("output2", output2)

    assert torch.allclose(output1, output2, atol=1e-4, equal_nan=False)

from llama3ne.attention import Llama3ForCausalLM
def test_causual(llama_config):
    ane = Llama3ForCausalLM.from_pretrained(
        "meta-llama/Llama-3.2-1B-Instruct",
        use_auth_token="<REDACTED_TOKEN>"  # 将此处替换为你的实际 token
    ).eval()

    # Define parameters
    batch_size = 1
    seq_length = 4
    vocab_size = 100  # example vocab size

    # Sample input_ids: Random token IDs between 0 and vocab_size-1
    input_ids = torch.randint(low=0, high=vocab_size, size=(batch_size, seq_length), dtype = torch.int32)

    attentionMask = torch.rand(1, 1, 4, 4)
    am = attentionMask.permute(0, 3, 1, 2)
    ane(input_ids=input_ids, attention_mask=am, return_dict = False)
    assert(True)


from llama3ne.attention import Llama3WordEmbedding, Llama3Head
from llama3ne.InferenceHelper import LLama3InferenceHelper

def test_embed():
    ane1 = Llama3WordEmbedding.from_pretrained(
       "<HOME>/files/code/Llama-3.2-1B",
    ).eval()
    ane2 = Llama3WordEmbedding.from_pretrained(
       "<HOME>/files/code/Llama-3.2-1B",
    ).eval()
    
    helper = LLama3InferenceHelper(
        maxSeqLen=128,
        userPrompt="What is the capital of France?",
    )
    
    res1 = ane1(helper.paddedTokenIDs)
    res2 = ane2(helper.paddedTokenIDs)

    assert(res1, res2)
    
def testPyTorchInference():
    pass

def test_head():
    
    ane = Llama3Head.from_pretrained("<HOME>/code/Llama-3.2-1B").half().eval()

    batch_size = 1
    # input_embs_shape = (batch_size, 2048, 1, 1)
    input_embs_shape = (1, 1, 2048)
    input_ids = torch.rand(size=input_embs_shape, dtype=torch.float16)

    res = ane(input_ids)

    assert(True)

from convert_utils import *
def test_original_attention():
    config = LlamaConfig.from_pretrained("<HOME>/code/Llama-3.2-1B")
    config._attn_implementation = "eager"
    attention = modeling_llama.LlamaAttention(config, 0).half().eval()
    input_list = AttentionInputs(config, 1024).torchExampleInputs()
    
    forwardResult = attention(**input_dict0)
    print(forwardResult[0].shape)
    assert(False)