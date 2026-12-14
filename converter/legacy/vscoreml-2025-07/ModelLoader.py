from llama3ne.attention import *
from qwen3ne import *
from transformers.models.llama import modeling_llama
from transformers.models.qwen3 import modeling_qwen3
from qwen3ne import *
import numpy as np
from ggufML import *
from NEModels import *

class ModelLoader:
    def __init__(self, model, path):
        self.model = model
        self.path = path
        self.mlsafetensorLoader = MLSafeTensorLoader.from_directory(path)
    
    @staticmethod
    def loadTorchModelFromGGUF(beginLayerIndex=None, endLayerIndex=None, model=None):
        config = modeling_llama.LlamaConfig.from_pretrained(Constants.llama_path)
        config.num_hidden_layers = endLayerIndex - beginLayerIndex
        torch_model = Llama3Model(config=config).eval()
        tStateDictKeys = torch_model.state_dict().keys()
        
        mldict = MLStateDictFromGGUF(
            gguf_path=Constants.llama_gguf_path,
            torch_keys=list(tStateDictKeys)
        )
        mldict.construct_MLWeights(beginLayerIndex, endLayerIndex)
        torchStateDict = mldict.obtainFinalStateDict()
        
        for k in torchStateDict:
            if k not in ["embed_tokens.weight", 'lm_head.weight']:
                if len(torchStateDict[k].shape) == 2:
                    torchStateDict[k] = torchStateDict[k][:, :, None, None]

        torch_model.load_state_dict(torchStateDict, strict=False)
        
        # We have found out the per block quant does not work with ANE.
        # mldict.loadQuantsToModel(neModel)
        
        return torch_model
    
    def loadTorchModel(self, beginLayerIndex=None, endLayerIndex=None, shouldNorm=True):
        model = self.model
        if model == "llama":
            Model = Llama3Model
        elif model == "qwen3":
            Model = Qwen3NEModel
        config = modeling_llama.LlamaConfig.from_pretrained(self.path)
        if beginLayerIndex is not None:
            config.num_hidden_layers = endLayerIndex - beginLayerIndex
        torch_model = Model(config=config, shouldNorm=shouldNorm).eval()
        tStateDictKeys = torch_model.state_dict().keys()
        
        mldict = MLStateDictFromSafeTensor(
            mlSafeTensorLoader=self.mlsafetensorLoader,
            torch_keys=tStateDictKeys
        )
        mldict.construct_MLWeights(beginLayerIndex, endLayerIndex)
        torchStateDict = mldict.obtainFinalStateDict()
        del mldict
        
        for k in torchStateDict:
            if k not in ["embed_tokens.weight", 'lm_head.weight']:
                if len(torchStateDict[k].shape) == 2:
                    torchStateDict[k] = torchStateDict[k][:, :, None, None]
        
        torch_model.load_state_dict(torchStateDict, strict=False)
        
        return torch_model
    
    def loadEmbFromSafeTensors(self):
        model = self.model
        weight_name = "model.embed_tokens.weight"
        embed_tokens_weight = self.mlsafetensorLoader._get_tensor_by_key(weight_name)
        state_dict = {"embed_tokens.weight": embed_tokens_weight}
        config = modeling_llama.LlamaConfig.from_pretrained(self.path)
        model = NeWordEmbedding(config).eval()
        model.load_state_dict(state_dict)
        return model
    
    def loadHeadFromSafeTensors(self):
        model = self.model
        head = "lm_head.weight"
        if head in self.mlsafetensorLoader.key_to_file:
            original_weight = self.mlsafetensorLoader._get_tensor_by_key(head)
        else:
            original_weight = self.mlsafetensorLoader._get_tensor_by_key("model.embed_tokens.weight")
        
        config = modeling_llama.LlamaConfig.from_pretrained(self.path)
        vocab_per_head = config.vocab_size // 3
        # Split the weight tensor along vocab dimension (dim=0)
        head1_weight = original_weight[:vocab_per_head]
        head2_weight = original_weight[vocab_per_head:2*vocab_per_head]
        head3_weight = original_weight[2*vocab_per_head:]

        state_dict = {}
        state_dict["lm_head_1.weight"] = head1_weight.unsqueeze(-1).unsqueeze(-1)
        state_dict["lm_head_2.weight"] = head2_weight.unsqueeze(-1).unsqueeze(-1)
        state_dict["lm_head_3.weight"] = head3_weight.unsqueeze(-1).unsqueeze(-1)

        model = NeHead(config).eval()
        model.load_state_dict(state_dict)
        return model
    
    @staticmethod
    def loadNEDecoderLayerFromWeightsOf(transformersDecoderLayer):
        config = transformersDecoderLayer.self_attn.config
        layer_idx = transformersDecoderLayer.self_attn.layer_idx
        attn2 = Qwen3NEDecoderLayer(config, layer_idx)
        state_dict = transformersDecoderLayer.state_dict()

        state_dict = ModelLoader._loadKeysUnsqueezed(state_dict, ['self_attn.q_proj.weight', 'self_attn.k_proj.weight', 'self_attn.v_proj.weight', 'self_attn.o_proj.weight', 'mlp.gate_proj.weight', 'mlp.up_proj.weight', 'mlp.down_proj.weight'])
        attn2.load_state_dict(state_dict, strict=True)
        return attn2
    
    @staticmethod
    def loadNEAttentionFromWeightsOf(transformersAttention):
        config = transformersAttention.config
        layer_idx = transformersAttention.layer_idx
        attn2 = Qwen3NEAttention(config, layer_idx)
        state_dict = transformersAttention.state_dict()

        state_dict = ModelLoader._loadKeysUnsqueezed(state_dict, ['q_proj.weight', 'k_proj.weight', 'v_proj.weight', 'o_proj.weight'])
        attn2.load_state_dict(state_dict, strict=True)
        return attn2
    
    @staticmethod
    def _loadKeysUnsqueezed(state_dict, keys):
        for key in keys:
            if key in state_dict:
                weight = state_dict[key]
                state_dict[key] = weight.unsqueeze(-1).unsqueeze(-1)
        return state_dict
    
import torch
import coremltools as ct
from collections import namedtuple
from enum import Enum

class PhaseType(Enum):
    PREFILL = "prefill"
    PREFILL_64 = "PREFILL_64"
    EXTENSION = "extension"
    COMBINED = "combined"
    COMBINED_64 = "COMBINED_64"

ATTENTION_KEYS = ['inputEmbs', 'cos', 'sin', 'attentionMask', 'keyCache', 'valueCache']

AttentionShapeNames = namedtuple('AttentionShapeNames', ATTENTION_KEYS)

class EmbShapes:
    def __init__(self, hidden_size, seqLens):
        self.hidden_size = hidden_size
        self.seqLens = seqLens
        
    def get_coreml_shapes(self, phaseType=PhaseType.PREFILL):
        shapes = [(1, seqLen - 1) for seqLen in self.seqLens]
        shapes.insert(0, (1, 1))
        return ct.EnumeratedShapes(shapes)
    
class RotaryShapes:
    def __init__(self, seqLens):
        self.seqLens = seqLens
        
    def get_coreml_shapes(self, phaseType=PhaseType.PREFILL):
        shapes = [(seqLen - 1,) for seqLen in self.seqLens]
        shapes.insert(0, (1,))
        return ct.EnumeratedShapes(shapes)
        

class AttentionShapes:
    def __init__(
        self,
        hidden_size,
        num_key_value_heads,
        num_attention_heads,
        head_dim,
        seqLens
    ):
        self.hidden_size = hidden_size
        self.num_key_value_heads = num_key_value_heads
        self.num_attention_heads = num_attention_heads
        self.head_dim = head_dim
        self.cache_size = self.head_dim * self.num_key_value_heads
        self.seqLens = seqLens
        self.first_seqLen = seqLens[0]
        
        # Tensor keys in order
        self.tensor_keys = ATTENTION_KEYS
    
    def _getShapeGenerators(self, phaseType):
        """Return shape generator functions for each tensor type based on phase"""
        layerSize = self.layerSize
        generators = {
            PhaseType.PREFILL: AttentionShapeNames(
                inputEmbs=lambda seqLen: (1, self.hidden_size, 1, seqLen - 1),
                cos=lambda seqLen: (1, self.head_dim, 1, seqLen - 1),
                sin=lambda seqLen: (1, self.head_dim, 1, seqLen - 1),
                attentionMask=lambda seqLen: (1, seqLen, 1, seqLen - 1),
                keyCache=lambda seqLen: (1, 1, layerSize, self.cache_size),
                valueCache=lambda seqLen: (1, self.cache_size, layerSize, 1),
            ),
            PhaseType.EXTENSION: AttentionShapeNames(
                inputEmbs=lambda seqLen: (1, self.hidden_size, 1, 1),
                cos=lambda seqLen: (1, self.head_dim, 1, 1),
                sin=lambda seqLen: (1, self.head_dim, 1, 1),
                attentionMask=lambda seqLen: (1, seqLen, 1, 1),
                keyCache=lambda seqLen: (1, seqLen - 1, layerSize, self.cache_size),
                valueCache=lambda seqLen: (1, self.cache_size, layerSize, seqLen - 1),
            ),
        }
        return generators[phaseType]
    
    def _generateShapesForPhase(self, phaseType):
        """Generate shapes for a single phase"""
        shapeGen = self._getShapeGenerators(phaseType)
        
        return {
            key: [getattr(shapeGen, key)(seqLen) for seqLen in self.seqLens]
            for key in self.tensor_keys
        }
    
    def get_torch_examples(self, seqLen, phaseType=PhaseType.PREFILL):
        shapeGen = self._getShapeGenerators(phaseType)
        examples = {}
        
        for key in self.tensor_keys:
            examples[key] = torch.rand(*getattr(shapeGen, key)(seqLen))
        
        return examples

    def get_torch(self, phaseType=PhaseType.PREFILL):
        examples = self.get_torch_examples(self.seqLens[0], phaseType)
        
        result = []
        for key in self.tensor_keys:
            if examples[key] is not None:
                result.append(examples[key])
        
        return result

    def remove_duplicates(self, combinedShapes):
        for key in combinedShapes:
            seen = set()
            unique_shapes = []
            for shape in combinedShapes[key]:
                if shape not in seen:
                    seen.add(shape)
                    unique_shapes.append(shape)
            combinedShapes[key] = unique_shapes
        return combinedShapes
    
    def get_coreml_shapes(self, phaseType=PhaseType.PREFILL):
        """Get CoreML EnumeratedShapes for specified phase"""
        if phaseType == PhaseType.PREFILL_64:
            shapeGen = self._getShapeGenerators(PhaseType.PREFILL)
            result = []
            for key in self.tensor_keys:
                shape = getattr(shapeGen, key)(64)
                result.append(ct.TensorType(name=key, shape=shape))
            return result
        
        elif phaseType == PhaseType.COMBINED:
            prefillShapes = self._generateShapesForPhase(PhaseType.PREFILL)
            extShapes = self._generateShapesForPhase(PhaseType.EXTENSION)
            combinedShapes = {}
            for key in self.tensor_keys:   
                combinedShapes[key] = prefillShapes[key] + extShapes[key]
        
        elif phaseType == PhaseType.COMBINED_64:
            # Get shapes specifically for seqLen=64 from both phases
            prefillShapeGen = self._getShapeGenerators(PhaseType.PREFILL)
            extShapeGen = self._getShapeGenerators(PhaseType.EXTENSION)
            
            combinedShapes = {}
            for key in self.tensor_keys:
                prefill_shape = getattr(prefillShapeGen, key)(64)
                ext_shape = getattr(extShapeGen, key)(64)
                combinedShapes[key] = [prefill_shape, ext_shape]
                
        else:
            combinedShapes = self._generateShapesForPhase(phaseType)

        result = {}
        for key, shapes in combinedShapes.items():
            result[key] = ct.EnumeratedShapes(shapes)
        return result


    def get_coreml_inputs(self, phaseType):
        """Get CoreML TensorType inputs for specified phase"""
        shapes = self.get_coreml_shapes(phaseType)
        
        result = []
        for key in self.tensor_keys:
            tensor_type = ct.TensorType(name=key, shape=shapes[key])
            result.append(tensor_type)
        
        return result

class ShapeLoader:
    def __init__(self, config, seqLens=[64, 256, 1024, 2048]):
        self.hidden_size = config.hidden_size
        self.num_key_value_heads = config.num_key_value_heads
        self.num_attention_heads = config.num_attention_heads
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.seqLens = seqLens
        
        self.attention = AttentionShapes(
            self.hidden_size,
            self.num_key_value_heads,
            self.num_attention_heads,
            self.head_dim,
            seqLens
        )
        
        self.emb = EmbShapes(
            self.hidden_size,
            seqLens
        )
        self.rotary = RotaryShapes(
            self.seqLens
        )