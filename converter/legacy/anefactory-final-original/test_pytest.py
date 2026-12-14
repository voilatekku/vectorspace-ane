from Qwen3InferenceHelper import Qwen3InferenceHelper
from qwen3ne import *
from transformers.models.qwen3 import modeling_qwen3
from ModelLoader import ModelLoader

path = "<VOLUME>/torchModels/Qwen3-0.6B"
config = modeling_qwen3.Qwen3Config.from_pretrained(path)
config._attn_implementation = "eager"
layer_idx = 0
seqLen = 257
emb = Qwen3NEWordEmbedding.from_pretrained(
    path,
).eval()
helper = Qwen3InferenceHelper(
    maxSeqLen=seqLen,
    userPrompt="What is the capital of France?"
)

hs = emb.forward(
    input_ids=helper.paddedTokenIDs
)
hidden_states = hs.squeeze(2).permute(0, 2, 1)

attentionMask = helper.attentionMaskForOriginalCausualLM
am = helper.attentionMask


rotary_emb = Llama3RotaryEmbedding(config=config)
cos, sin = rotary_emb.forward(helper.positionIds)
# cos = torch.rand((1, seqLen-1, config.head_dim))
# sin = torch.rand((1, seqLen-1, config.head_dim))
position_embeddings = (cos.squeeze(2).transpose(1, 2), sin.squeeze(2).transpose(1, 2))
ps = (cos, sin)


def test_llama_attention_equivalence():
    print("cos shape", cos.shape)
    attn1 = modeling_qwen3.Qwen3Attention(config, layer_idx).eval()
    attn2 = ModelLoader.loadNEAttentionFromWeightsOf(attn1).eval()

    with torch.no_grad():
        output1 = attn1.forward(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attentionMask
            )[0]
        output1 = output1.permute(0, 2, 1).unsqueeze(2)
        output2 = attn2.forward(
            hidden_states=hs,
            position_embeddings=ps,
            attention_mask=am,
            keyCache=None,
            valueCache=None,
        )[0]
    # assert False
    assert torch.allclose(output1, output2, atol=1e-7, equal_nan=False)
    
def test_mlp_equivlance():
    # Instantiate the model.
    oriMLP = modeling_qwen3.Qwen3MLP(config)
    aneMLP = Qwen3NEMLP(config)

    state_dict = oriMLP.state_dict()
    print("hihi", state_dict.keys())
    proj_keys = ['gate_proj.weight', 'up_proj.weight', 'down_proj.weight']
    for key in proj_keys:
        if key in state_dict:
            weight = state_dict[key]
            state_dict[key] = weight.unsqueeze(-1).unsqueeze(-1)
    aneMLP.load_state_dict(state_dict, strict=False)


    hidden_states = torch.randn(1, 256, 1024)
    hs = hidden_states.transpose(1,2).unsqueeze(2)
    
    # Run the forward pass.
    output1 = oriMLP(hidden_states)
    output1 = output1.transpose(1,2).unsqueeze(2)
    output2 = aneMLP(hs)
    assert torch.allclose(output1, output2)
    
def test_decoderLayer_equivalence():

    attn1 = modeling_qwen3.Qwen3DecoderLayer(config, layer_idx).eval()
    attn2 = ModelLoader.loadNEDecoderLayerFromWeightsOf(attn1).eval()

    with torch.no_grad():
        output1 = attn1(hidden_states=hidden_states, position_embeddings=position_embeddings, attention_mask = attentionMask)[0]
        output1 = output1.permute(0, 2, 1).unsqueeze(2)
        output2 = attn2(hidden_states=hs, position_embeddings=ps, attention_mask = am, keyCache = None, valueCache = None)[0]
        
    print("output1", output1)
    print("output2", output2)

    assert torch.allclose(output1, output2, atol=1e-6, equal_nan=False)

from Qwen3Comparer import sharedQwen3Comparer
def test_model_equivalence():
    # Instantiate the model.
    sharedQwen3Comparer.reset()
    aneModel, oriModel = ModelLoader.loadQwen3Model()
    print("Model Loaded", len(oriModel.layers), len(aneModel.layers))
    output1 = oriModel.forward(
        input_ids=helper.paddedTokenIDs,
        attention_mask=helper.attentionMaskForOriginalCausualLM.to(torch.float32),
        position_ids=torch.arange(seqLen-1).unsqueeze(0),
        use_cache=False
    ).last_hidden_state
    output2 = aneModel.forward(
        inputs_embeds=hs,
        attention_mask=am,
        cos=cos,
        sin=sin,
    )[0].squeeze(2).transpose(1, 2)
    # print("output1", output1)
    # print("output2", output2)
    sharedQwen3Comparer.compareAll()
    assert torch.allclose(output1, output2, atol=1e-5, equal_nan=False)