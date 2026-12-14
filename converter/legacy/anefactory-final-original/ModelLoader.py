from llama3ne.attention import *
from qwen3ne import *
from transformers.models.llama import modeling_llama
from transformers.models.qwen3 import modeling_qwen3
from qwen3ne import *
import numpy as np
from ggufML import *
from NEModels import *

class ModelLoader:
    def __init__(self, model, path, ptq):
        self.model = model
        self.path = path
        self.ptq=ptq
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
    
    def loadTorchModel(self, beginLayerIndex=None, endLayerIndex=None, outputMode=None, seqLen=127, inPrefill=False):
        model = self.model
        if model == "llama":
            Model = Llama3Model
            config = modeling_llama.LlamaConfig.from_pretrained(self.path)
        elif model == "qwen3":
            Model = Qwen3NEModel
            from transformers.models.qwen3 import modeling_qwen3
            config = modeling_qwen3.Qwen3Config.from_pretrained(self.path)
        elif model == "gemma3":
            from transformers import Gemma3Config
            from gemma3ne import Gemma3NeTextModel
            Model = Gemma3NeTextModel
            config = Gemma3Config.from_pretrained(self.path)
        
        if beginLayerIndex is not None:
            config.num_hidden_layers = endLayerIndex - beginLayerIndex

        torch_model = Model(config=config, outputMode=outputMode, seqLen=seqLen, inPrefill=inPrefill).eval()
        tStateDict = torch_model.state_dict()
        tStateDictKeys = tStateDict.keys()
        
        mldict = MLStateDictFromSafeTensor(
            mlSafeTensorLoader=self.mlsafetensorLoader,
            torch_keys=tStateDictKeys
        )
        mldict.construct_MLWeights(beginLayerIndex, endLayerIndex)
        torchStateDict = mldict.obtainFinalStateDict()
        
        # Split q, k, v projection weights to individual head projections for Qwen3NE
        if not inPrefill:
            self._split_attention_weights_to_heads(torchStateDict, config, beginLayerIndex, endLayerIndex)

        # Load head weights only when outputMode is INTEGRATED_HEAD
        from NEModels import OutputMode
        if outputMode == OutputMode.INTEGRATED_HEAD:
            try:
                lm_head_1_weight = self.mlsafetensorLoader._get_tensor_by_key("lm_head_1.weight")
                lm_head_2_weight = self.mlsafetensorLoader._get_tensor_by_key("lm_head_2.weight")
                lm_head_3_weight = self.mlsafetensorLoader._get_tensor_by_key("lm_head_3.weight")
                torchStateDict["head.lm_head_1.weight"] = lm_head_1_weight
                torchStateDict["head.lm_head_2.weight"] = lm_head_2_weight
                torchStateDict["head.lm_head_3.weight"] = lm_head_3_weight
            except:
                original_weight = self.mlsafetensorLoader._get_tensor_by_key("model.embed_tokens.weight")
                vocab_per_head = config.vocab_size // 3
                head1_weight = original_weight[:vocab_per_head]
                head2_weight = original_weight[vocab_per_head:2*vocab_per_head]
                head3_weight = original_weight[2*vocab_per_head:]
                torchStateDict["head.lm_head_1.weight"] = head1_weight
                torchStateDict["head.lm_head_2.weight"] = head2_weight
                torchStateDict["head.lm_head_3.weight"] = head3_weight
            try:
                lm_head_1_compression_type = self.mlsafetensorLoader._get_tensor_by_key("lm_head_1._COREML_/weight/compression_type")
                lm_head_2_compression_type = self.mlsafetensorLoader._get_tensor_by_key("lm_head_2._COREML_/weight/compression_type")
                lm_head_3_compression_type = self.mlsafetensorLoader._get_tensor_by_key("lm_head_3._COREML_/weight/compression_type")
                lut_1 = self.mlsafetensorLoader._get_tensor_by_key("lm_head_1._COREML_/weight/lut")
                lut_2 = self.mlsafetensorLoader._get_tensor_by_key("lm_head_2._COREML_/weight/lut")
                lut_3 = self.mlsafetensorLoader._get_tensor_by_key("lm_head_3._COREML_/weight/lut")
                torch_model.head.lm_head_1.register_buffer("_COREML_/weight/compression_type", lm_head_1_compression_type)
                torch_model.head.lm_head_2.register_buffer("_COREML_/weight/compression_type", lm_head_2_compression_type)
                torch_model.head.lm_head_3.register_buffer("_COREML_/weight/compression_type", lm_head_3_compression_type)
                torch_model.head.lm_head_1.register_buffer("_COREML_/weight/lut", lut_1)
                torch_model.head.lm_head_2.register_buffer("_COREML_/weight/lut", lut_2)
                torch_model.head.lm_head_3.register_buffer("_COREML_/weight/lut", lut_3)
            except:
                print("head no LUT, ptq needed.")
        
        torch_model.load_state_dict(torchStateDict, strict=False)
        mldict.loadQuantsToModel(torch_model)
        
        # Handle CoreML compression for head projections in Qwen3NE
        if not inPrefill:
            self._split_attention_coreml_compression(torch_model, config, beginLayerIndex, endLayerIndex, mldict)
        
        return torch_model
    
    def _split_projection_tensor(self, tensor, proj_type, num_heads, head_dim):
        """Split projection tensor into individual heads"""
        return tensor.view(num_heads, head_dim, -1)
    
    def _get_projection_config(self, proj_type, config):
        """Get head count for projection type"""
        return config.num_attention_heads if proj_type == 'q' else config.num_key_value_heads
    
    def _process_projection_weights(self, torchStateDict, layer_prefix, proj_type, config):
        """Process weights and bias for a single projection type"""
        num_heads = self._get_projection_config(proj_type, config)
        head_dim = config.head_dim
        
        # Process weights
        weight_key = f"{layer_prefix}.{proj_type}_proj.weight"
        if weight_key in torchStateDict:
            weight = torchStateDict[weight_key]
            split_weight = self._split_projection_tensor(weight, proj_type, num_heads, head_dim)
            
            for head_idx in range(num_heads):
                head_key = f"{layer_prefix}.{proj_type}_heads_proj.{head_idx}.weight"
                torchStateDict[head_key] = split_weight[head_idx]
        
        # Process bias if exists
        bias_key = f"{layer_prefix}.{proj_type}_proj.bias"
        if bias_key in torchStateDict:
            bias = torchStateDict[bias_key]
            split_bias = bias.view(num_heads, head_dim)
            
            for head_idx in range(num_heads):
                head_bias_key = f"{layer_prefix}.{proj_type}_heads_proj.{head_idx}.bias"
                torchStateDict[head_bias_key] = split_bias[head_idx]
    
    def _split_attention_weights_to_heads(self, torchStateDict, config, beginLayerIndex, endLayerIndex):
        """Split combined q/k/v projection weights into individual head projections"""
        start_layer = beginLayerIndex if beginLayerIndex is not None else 0
        end_layer = endLayerIndex if endLayerIndex is not None else config.num_hidden_layers
        
        for layer_idx in range(end_layer - start_layer):
            layer_prefix = f"layers.{layer_idx}.self_attn"
            for proj_type in ['q', 'k', 'v']:
                self._process_projection_weights(torchStateDict, layer_prefix, proj_type, config)
    
    def _load_coreml_tensors(self, actual_layer_idx, proj_type):
        """Load CoreML compression tensors for projection type"""
        compression_key = f"layers.{actual_layer_idx}.self_attn.{proj_type}_proj._COREML_/weight/compression_type"
        lut_key = f"layers.{actual_layer_idx}.self_attn.{proj_type}_proj._COREML_/weight/lut"
        
        compression_original_key = f"model.{compression_key}"
        lut_original_key = f"model.{lut_key}"
        
        compression_type = self.mlsafetensorLoader._get_tensor_by_key(compression_original_key)
        lut = self.mlsafetensorLoader._get_tensor_by_key(lut_original_key)
        
        return compression_type, lut
    
    def _register_head_buffers(self, torch_model, layer_idx, proj_type, head_idx, compression_type, lut_split):
        """Register CoreML compression buffers for a specific head"""
        head_model = getattr(getattr(torch_model.layers[layer_idx].self_attn, f"{proj_type}_heads_proj"), str(head_idx))
        head_model.register_buffer("_COREML_/weight/compression_type", compression_type)
        head_model.register_buffer("_COREML_/weight/lut", lut_split[head_idx])
    
    def _process_projection_compression(self, torch_model, config, layer_idx, actual_layer_idx, proj_type):
        """Process CoreML compression for a single projection type"""
        num_heads = self._get_projection_config(proj_type, config)
        head_dim = config.head_dim
        
        compression_type, lut = self._load_coreml_tensors(actual_layer_idx, proj_type)
        
        # Calculate split parameters
        out_features = num_heads * head_dim
        lut_group_size = out_features // lut.shape[0]
        split_size = head_dim // lut_group_size
        lut_split = lut.split(split_size, dim=0)
        
        # Register buffers for each head
        for head_idx in range(num_heads):
            self._register_head_buffers(torch_model, layer_idx, proj_type, head_idx, compression_type, lut_split)
    
    def _split_attention_coreml_compression(self, torch_model, config, beginLayerIndex, endLayerIndex, mldict):
        """Split CoreML compression data for individual head projections"""
        if self.ptq:
            return
        
        start_layer = beginLayerIndex if beginLayerIndex is not None else 0
        end_layer = endLayerIndex if endLayerIndex is not None else config.num_hidden_layers
        
        for layer_idx in range(end_layer - start_layer):
            actual_layer_idx = start_layer + layer_idx
            for proj_type in ['q', 'k', 'v']:
                self._process_projection_compression(torch_model, config, layer_idx, actual_layer_idx, proj_type)
    
    def loadEmbFromSafeTensors(self):
        embed_tokens_weight = self.mlsafetensorLoader._get_tensor_by_key("model.embed_tokens.weight")
        
        state_dict = {"embed_tokens.weight": embed_tokens_weight}
        config = modeling_llama.LlamaConfig.from_pretrained(self.path)
        if self.model == "gemma3":
            from gemma3ne import Gemma3NeWordEmbedding
            Model = Gemma3NeWordEmbedding
        else:
            Model = NeWordEmbedding
        model = Model(config).eval()
        model.load_state_dict(state_dict)
        # ctype = self.mlsafetensorLoader._get_tensor_by_key("model.embed_tokens._COREML_/weight/compression_type")
        # lut = self.mlsafetensorLoader._get_tensor_by_key("model.embed_tokens._COREML_/weight/lut")
        # model.embed_tokens.register_buffer("_COREML_/weight/compression_type", ctype)
        # model.embed_tokens.register_buffer("_COREML_/weight/lut", lut)
        return model
    
    def loadHeadFromSafeTensors(self):
        model = self.model
        head = "lm_head.weight"
        if head in self.mlsafetensorLoader.key_to_file:
            original_weight = self.mlsafetensorLoader._get_tensor_by_key(head)
        else:
            original_weight = self.mlsafetensorLoader._get_tensor_by_key("model.embed_tokens.weight")
        
        config = modeling_llama.LlamaConfig.from_pretrained(self.path)
        
        if False:
            vocab_per_head = config.vocab_size // 3
            head1_weight = original_weight[:vocab_per_head]
            head2_weight = original_weight[vocab_per_head:2*vocab_per_head]
            head3_weight = original_weight[2*vocab_per_head:]

            state_dict = {}
            state_dict["lm_head_1.weight"] = head1_weight.unsqueeze(-1).unsqueeze(-1)
            state_dict["lm_head_2.weight"] = head2_weight.unsqueeze(-1).unsqueeze(-1)
            state_dict["lm_head_3.weight"] = head3_weight.unsqueeze(-1).unsqueeze(-1)
            model = NeHead(config).eval()
            model.load_state_dict(state_dict)
        else:
            lm_head_1_weight = self.mlsafetensorLoader._get_tensor_by_key("lm_head_1.weight")
            lm_head_2_weight = self.mlsafetensorLoader._get_tensor_by_key("lm_head_2.weight")
            lm_head_3_weight = self.mlsafetensorLoader._get_tensor_by_key("lm_head_3.weight")
            lm_head_1_compression_type = self.mlsafetensorLoader._get_tensor_by_key("lm_head_1._COREML_/weight/compression_type")
            lm_head_2_compression_type = self.mlsafetensorLoader._get_tensor_by_key("lm_head_2._COREML_/weight/compression_type")
            lm_head_3_compression_type = self.mlsafetensorLoader._get_tensor_by_key("lm_head_3._COREML_/weight/compression_type")
            lut_1 = self.mlsafetensorLoader._get_tensor_by_key("lm_head_1._COREML_/weight/lut")
            lut_2 = self.mlsafetensorLoader._get_tensor_by_key("lm_head_2._COREML_/weight/lut")
            lut_3 = self.mlsafetensorLoader._get_tensor_by_key("lm_head_3._COREML_/weight/lut")
            state_dict = {}
            state_dict["lm_head_1.weight"] = lm_head_1_weight
            state_dict["lm_head_2.weight"] = lm_head_2_weight
            state_dict["lm_head_3.weight"] = lm_head_3_weight
            model = NeHead(config).eval()
            model = NeHead(config).eval().eval()
            model.load_state_dict(state_dict)
            model.lm_head_1.register_buffer("_COREML_/weight/compression_type", lm_head_1_compression_type)
            model.lm_head_2.register_buffer("_COREML_/weight/compression_type", lm_head_2_compression_type)
            model.lm_head_3.register_buffer("_COREML_/weight/compression_type", lm_head_3_compression_type)
            model.lm_head_1.register_buffer("_COREML_/weight/lut", lut_1)
            model.lm_head_2.register_buffer("_COREML_/weight/lut", lut_2)
            model.lm_head_3.register_buffer("_COREML_/weight/lut", lut_3)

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
    EXTENSION_64 = "EXTENSION_64"
    COMBINED = "combined"
    COMBINED_64 = "COMBINED_64"

ATTENTION_KEYS = ['inputEmbs', 'cos', 'sin', 'attentionMask', 'keyCache', 'valueCache']

AttentionShapeNames = namedtuple('AttentionShapeNames', ATTENTION_KEYS)

class EmbShapes:
    def __init__(self, hidden_size, seqLens):
        self.hidden_size = hidden_size
        self.seqLens = seqLens
        
    def get_coreml_shapes(self, phaseType=PhaseType.PREFILL):
        shapes = [(1, seqLen) for seqLen in self.seqLens]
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
        assert self.first_seqLen==64
        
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
        
        result = {}
        for key in self.tensor_keys:
            shapes_for_key = []
            for seqLen in self.seqLens:
                shape = getattr(shapeGen, key)(seqLen)
                shapes_for_key.append(shape)
            result[key] = shapes_for_key
        
        return result
    
    def get_torch_examples(self, seqLen, phaseType=PhaseType.PREFILL):
        shapeGen = self._getShapeGenerators(phaseType)
        examples = {}
        
        for key in self.tensor_keys:
            examples[key] = torch.rand(*getattr(shapeGen, key)(seqLen))
        
        return examples

    def get_torch(self, phaseType=PhaseType.PREFILL):
        examples = self.get_torch_examples(4, phaseType)
        
        result = []
        for key in self.tensor_keys:
            if examples[key] is not None:
                result.append(examples[key])
        
        return result
    
    def get_torch_stride_pre(self):
        
        return [
            torch.rand(1, 64, self.hidden_size),           # x
            torch.rand(1, 1, 64, 64),                # mask  
            torch.rand(64, 1,),   # posIds
        ]
    
    def get_torch_stride_ext(self):
        
        return [
            torch.rand(1, 1, self.hidden_size),           # x
            torch.rand(1, 1, 1, self.first_seqLen),                # mask  
            torch.rand(1, 1,),   # posIds
        ]
        
    def get_coreml_inputs_stride_ext(self):
        import coremltools as ct
        
        # Create EnumeratedShapes for different sequence lengths like stride.ipynb
        pSize = 64
        x_shapes = [[1, pSize, self.hidden_size]]
        mask_shapes = [[1, 1, pSize, pSize + 1]]
        posIds_shapes = [[pSize, 1]]
        
        # Add shapes for each seqLen in self.seqLens
        for shapeIndex, seqLen in enumerate(self.seqLens):
            x_shapes.extend([
                [1, 1, self.hidden_size + shapeIndex],
                # [1, seqLen, self.hidden_size],
            ])
            mask_shapes.extend([
                [1, 1, 1, seqLen],
                # [1, 1, seqLen, seqLen + 1],
            ])
            posIds_shapes.extend([
                [1, shapeIndex + 1],
                # [seqLen, 1],
            ])
        
        return [
            ct.TensorType(name="x", shape=ct.EnumeratedShapes(x_shapes)),
            ct.TensorType(name="mask", shape=ct.EnumeratedShapes(mask_shapes)),
            ct.TensorType(name="posIds", shape=ct.EnumeratedShapes(posIds_shapes)),
        ]
    
    def get_coreml_inputs_stride_pre(self):
        import coremltools as ct
        x_shapes = []
        mask_shapes = []
        posIds_shapes = []
        
        # Add shapes for each seqLen in self.seqLens
        for shapeIndex, seqLen in enumerate(self.seqLens):
            if shapeIndex==0:
                continue
            x_shapes.extend([
                [1, seqLen, self.hidden_size],
            ])
            mask_shapes.extend([
                [1, 1, seqLen, seqLen],
            ])
            posIds_shapes.extend([
                [seqLen, 1],
            ])
        
        return [
            ct.TensorType(name="x", shape=ct.EnumeratedShapes(x_shapes)),
            ct.TensorType(name="mask", shape=ct.EnumeratedShapes(mask_shapes)),
            ct.TensorType(name="posIds", shape=ct.EnumeratedShapes(posIds_shapes)),
        ]
    
    def get_coreml_shapes(self, phaseType=PhaseType.PREFILL):
        """Get CoreML EnumeratedShapes for specified phase"""
        if phaseType == PhaseType.PREFILL_64:
            shapeGen = self._getShapeGenerators(PhaseType.PREFILL)
            result = {}
            for key in self.tensor_keys:
                shape = getattr(shapeGen, key)(2048)
                result[key] = ct.Shape(list(shape))
            return result
        
        elif phaseType == PhaseType.EXTENSION_64:
            shapeGen = self._getShapeGenerators(PhaseType.EXTENSION)
            result = {}
            for key in self.tensor_keys:
                shape = getattr(shapeGen, key)(2048)
                result[key] = ct.Shape(list(shape))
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
                prefill_shape = getattr(prefillShapeGen, key)(2048)
                ext_shape = getattr(extShapeGen, key)(2048)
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