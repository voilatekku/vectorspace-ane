import torch
from transformers import LlamaConfig
from qwen3ne import *
from llama3ne.attention import *
from constants import Constants
import coremltools as ct
import numpy as np
import logging
from ModelLoader import *

class Converter:
    # For Mac:
    # appears to have a top limit for ane. During test, 16000 Ok, 16834 not OK
    # shape tested that are ok [64, 2048]. [64, 1024, 4000, 16000], [64, 256, 1024, 2048, 8000, 16000], [64, 256, 512, 1024, 2048, 4000, 8000, 16000]
    # it appears that the more options it provide, the longer the initial load takes, but TODO: further testing is needed
    
    # For iPhone 14
    # looks like max length is between 10000 and 12000. In crease in uncached load with seqLen length is linear.
    def __init__(self, savingPath: str, modelPath:str, convertModel: str, seqLens=[64, 1024, 4000, 8000], divideTo=2):
        self.savingPath = savingPath
        self.convertModel = convertModel
        
        self.multifunctionPairs = {
            "embHead": ("emb", "head"),
        }
        config = LlamaConfig.from_pretrained(modelPath)
        self.config = config
        self.layersPerGroup = config.num_hidden_layers // divideTo
        self.divideTo = divideTo
        self.shapeLoader = ShapeLoader(config=config, seqLens=seqLens)
        self.shapeLoader.attention.layerSize = self.layersPerGroup
        self.modelLoader = ModelLoader(convertModel, modelPath)
    
    def toMLModelCs(self):
        self.convertAll()
        # self.combineMultifunctions()
        Converter.compile_mlpackages(self.savingPath)
        
    def convertAll(self):
        self.convertEmb()
        self.convertRotaryEmb()
        self.convertDecoders()
        self.convertHead()
        # self.convertCaches()
        
    def convertDecoders(self):
        self.registerOps()
        divideTo = self.divideTo
        for i in range(divideTo):
            beginLayerIndex = i * self.layersPerGroup
            endLayerIndex = (i + 1) * self.layersPerGroup
            # if i is last
            if i == divideTo - 1:
                shouldNorm = True
            else:
                shouldNorm = False
            self.convertDecoder(beginLayerIndex, endLayerIndex, i, shouldNorm=shouldNorm)
        
    def convertCaches(self):
        self.registerOps()
        Constants.in_prefill = True
        self.convertCache()
        Constants.in_prefill = False
        self.convertCache()
        
    def convertEmb(self):
        torch_model = self.modelLoader.loadEmbFromSafeTensors()
        input_ids = torch.zeros(size=(1, self.shapeLoader.seqLens[0]), dtype=torch.int32)
        example_inputs: tuple[torch.Tensor] = (
            input_ids,
        )
        traced_model: torch.jit.ScriptModule = torch.jit.trace(
            torch_model,
            example_inputs=example_inputs,
        )
        inputIdsShape = self.shapeLoader.emb.get_coreml_shapes()
        inputs: list[ct.TensorType] = [
            ct.TensorType(shape=inputIdsShape, dtype=np.int32, name="inputIds"),
        ]
        outputs: list[ct.TensorType] = [ct.TensorType(dtype=np.float16, name="hiddenStates")]
        mlmodel: ct.models.MLModel = ct.convert(
            traced_model,
            inputs=inputs,
            outputs=outputs,
            minimum_deployment_target=ct.target.iOS18,
            skip_model_load=True,
        )
        op_config = ct.optimize.coreml.OpPalettizerConfig(nbits=6, weight_threshold=512)
        config = ct.optimize.coreml.OptimizationConfig(global_config=op_config)
        mlmodel = ct.optimize.coreml.palettize_weights(mlmodel, config)
        mlmodel.save(f"{self.savingPath}/emb.mlpackage")
        
    def convertRotaryEmb(self):
        config = self.config
        torch_model = Llama3RotaryEmbedding(config).eval()
        position_ids = torch.arange(start=0, end=self.shapeLoader.seqLens[0], dtype=torch.float32)
        example_inputs = (position_ids,)
        traced_model = torch.jit.trace(torch_model, example_inputs=example_inputs)
        inputIdsShape = self.shapeLoader.rotary.get_coreml_shapes()
        inputs: list[ct.TensorType] = [
            ct.TensorType(shape=inputIdsShape, name="positionIds"),
        ]
        outputs = [
            ct.TensorType(name="cos"),
            ct.TensorType(name="sin")
        ]
        mlmodel = ct.convert(
            traced_model,
            inputs=inputs,
            outputs=outputs,
            minimum_deployment_target=ct.target.iOS18,
        )
        mlmodel.save(f"{self.savingPath}/rotaryEmb.mlpackage")

    def palettize_torch_model(self, torch_model):
        from coremltools.optimize.torch.palettization import (SKMPalettizer, SKMPalettizerConfig)
        import torch.nn.functional as F
        from wa8a import DecoderDataIterator

        palettization_config = SKMPalettizerConfig.from_dict(
            {
                "global_config": {
                    "n_bits": 4,
                },
                "calibration_nsamples": 16,
            }
        )

        loss_fn = nn.CrossEntropyLoss(ignore_index=0)
        calibration_data = DecoderDataIterator()

        palettizer = SKMPalettizer(torch_model, palettization_config)
        def loss_fn(model, data):
            return data["loss"]
        palettized_torch_model = palettizer.compress(dataloader=calibration_data, loss_fn=loss_fn)
        return palettized_torch_model
        
    def convertDecoder(self, beginLayerIndex, endLayerIndex, nameNumber, shouldNorm):
        torch_model = self.modelLoader.loadTorchModel(beginLayerIndex, endLayerIndex, shouldNorm)
        # torch_model = ModelLoader.loadTorchModelFromGGUF(beginLayerIndex, endLayerIndex, self.convertModel)
        
        example_inputs = self.shapeLoader.attention.get_torch(PhaseType.PREFILL)
        with torch.no_grad():
            traced_model: torch.jit.ScriptModule = torch.jit.trace(
                torch_model,
                example_inputs=example_inputs,
            )
        ctInputs = self.shapeLoader.attention.get_coreml_inputs(PhaseType.COMBINED) 
        ctOutputs: list[ct.TensorType] = [
            ct.TensorType(name="hiddenStates"),
            ct.TensorType(name="keyToCache"),
            ct.TensorType(name="valueToCache")
        ]

        mlmodel: ct.models.MLModel = ct.convert(
            traced_model,
            inputs=ctInputs,
            outputs=ctOutputs,
            compute_units=ct.ComputeUnit.CPU_AND_NE,
            minimum_deployment_target=ct.target.iOS18,
            skip_model_load=True,
        )

        op_config = ct.optimize.coreml.OpPalettizerConfig(nbits=6, weight_threshold=512)
        config = ct.optimize.coreml.OptimizationConfig(global_config=op_config)
        mlmodel = ct.optimize.coreml.palettize_weights(mlmodel, config)

        mlmodel.save(f"{self.savingPath}/decoder{nameNumber}.mlpackage")
        
    def convertHead(self):
        torch_model = self.modelLoader.loadHeadFromSafeTensors()
        input_embs_shape4 = (1, torch_model.config.hidden_size, 1, 1)
        input_ids = torch.zeros(size=input_embs_shape4)
        example_inputs: tuple[torch.Tensor] = (
            input_ids,
        )
        traced_model: torch.jit.ScriptModule = torch.jit.trace(
            torch_model,
            example_inputs=example_inputs,
        )
        inputs: list[ct.TensorType] = [
            ct.TensorType(shape=input_embs_shape4, name="lastEmb"),
        ]

        outputs: list[ct.TensorType] = [ct.TensorType(name="logits")]
        mlmodel: ct.models.MLModel = ct.convert(
            traced_model,
            inputs=inputs,
            outputs=outputs,
            minimum_deployment_target=ct.target.iOS18,
            skip_model_load=True,
        )
        op_config = ct.optimize.coreml.OpPalettizerConfig(nbits=6, weight_threshold=512)
        config = ct.optimize.coreml.OptimizationConfig(global_config=op_config)
        mlmodel = ct.optimize.coreml.palettize_weights(mlmodel, config)
        mlmodel.save(f"{self.savingPath}/head.mlpackage")
        
    def registerOps(self):
        import torch
        import coremltools as ct
        from coremltools.converters.mil import register_torch_op
        from coremltools.converters.mil.mil import Builder as mb
        from coremltools.converters.mil.frontend.torch.torch_op_registry import _TORCH_OPS_REGISTRY
        from coremltools.converters.mil.frontend.torch.ops import _get_inputs

        @register_torch_op(torch_alias=["voila::slicevalue"], override=True)
        def sliceValue(context, node):
            tensor, tokenStart, tokenEnd = _get_inputs(context, node)
            begin = mb.concat(values=([0, 0, 0], tokenStart), axis=0)
            end = mb.concat(values=([1, 512, 1], tokenEnd), axis=0)
            
            # Use slice_by_index operation to extract the requested portion
            result = mb.slice_by_index(
                x=tensor,
                begin=begin,
                end=end,
                begin_mask=[True, True, True, False],
                end_mask=[True, True, True, False],
                name=node.name
            )
            context.add(result)
            
        @torch.library.custom_op("voila::sliceValue", mutates_args=())
        def sliceValue(
            tensor: torch.Tensor,
            token_start: torch.Tensor,
            token_end: torch.Tensor
        ) -> torch.Tensor:
            sliced_cache = tensor[:, :, :, token_start:token_end]
            return sliced_cache.clone()

        torch.sliceValue = sliceValue


        @register_torch_op(torch_alias=["voila::slicekey"], override=True)
        def sliceKey(context, node):
            tensor, tokenStart, tokenEnd = _get_inputs(context, node)
            begin = mb.concat(values=([0], tokenStart, [0, 0]), axis=0)
            end = mb.concat(values=([1], tokenEnd, [1, 512]), axis=0)
            
            # Use slice_by_index operation to extract the requested portion
            result = mb.slice_by_index(
                x=tensor,
                begin=begin,
                end=end,
                begin_mask=[True, False, True, True],
                end_mask=[True, False, True, True],
                name=node.name
            )
            context.add(result)
            
        @torch.library.custom_op("voila::sliceKey", mutates_args=())
        def sliceKey(
            tensor: torch.Tensor,
            token_start: torch.Tensor,
            token_end: torch.Tensor
        ) -> torch.Tensor:
            sliced_cache = tensor[:, token_start:token_end, :, :]
            return sliced_cache.clone()
            
        torch.sliceKey = sliceKey

        @register_torch_op(torch_alias=["voila::updatevaluecache"], override=True)
        def updateValueCache(context, node):
            cacheTensor, updateTensor, beginTokenIndex, endTokenIndex = _get_inputs(context, node)
            begin = mb.concat(values=([0], beginTokenIndex, [0, 0]), axis=0)
            end = mb.concat(values=([1], endTokenIndex, [8, 512]), axis=0)

            result = mb.slice_update(
                x=cacheTensor,
                update=updateTensor,
                begin=begin,
                end=end,
                begin_mask = [False, False, True, True],
                end_mask = [False, False, True, True],
                name = node.name
            )
            
            context.add(result)

        @torch.library.custom_op("voila::updateValueCache_", mutates_args={"cache_tensor"}, device_types="cpu")
        def updateValueCache_(
            cache_tensor: torch.Tensor, 
            update_tensor: torch.Tensor,
            begin_token_index: torch.Tensor, 
            end_token_index: torch.Tensor
            ) -> torch.Tensor:
            print("updateValueCache_", cache_tensor.shape, update_tensor.shape,)
            cache_tensor[:, :, :, begin_token_index:end_token_index].copy_(update_tensor)
            # return cache_tensor.clone()


        torch.updateValueCache_ = updateValueCache_


        @register_torch_op(torch_alias=["voila::updatekeycache"], override=True)
        def updateKeyCache(context, node):
            cacheTensor, updateTensor, beginTokenIndex, endTokenIndex = _get_inputs(context, node)
            begin = mb.concat(values=([0], beginTokenIndex, [0, 0]), axis=0)
            end = mb.concat(values=([1], endTokenIndex, [8, 512]), axis=0)

            result = mb.slice_update(
                x=cacheTensor,
                update=updateTensor,
                begin=begin,
                end=end,
                begin_mask = [False, False, True, True],
                end_mask = [False, False, True, True],
                name = node.name
            )
            
            context.add(result)
        @torch.library.custom_op("voila::updateKeyCache_", mutates_args={"cache_tensor"}, device_types="cpu")
        def updateKeyCache_(
            cache_tensor: torch.Tensor, 
            update_tensor: torch.Tensor,
            begin_token_index: torch.Tensor, 
            end_token_index: torch.Tensor
            ) -> torch.Tensor:
            cache_tensor[0:1, begin_token_index:end_token_index, :, :].copy_(update_tensor)
            # return cache_tensor.clone()
        torch.updateKeyCache_ = updateKeyCache_
        
        @torch.library.custom_op("voila::slicealongdimone", mutates_args={}, device_types="cpu")
        def sliceAlongDimOne(
            tensor: torch.Tensor, 
            begin: torch.Tensor, 
            end: torch.Tensor
            ) -> torch.Tensor:
            return tensor[:, begin:end, :, :].clone()
        torch.sliceAlongDimOne = sliceAlongDimOne
        @register_torch_op(torch_alias=["voila::slicealongdimone"], override=True)
        def slicealongdimone(context, node):
            tensor, begin, end = _get_inputs(context, node)
            begin = mb.concat(values=([0], begin, [0, 0]), axis=0)
            end = mb.concat(values=([1], end, [1, 2048]), axis=0)
            result = mb.slice_by_index(
                x=tensor,
                begin=begin,
                end=end,
                begin_mask=[True, False, True, True],
                end_mask=[True, False, True, True],
                name=node.name
            )
            context.add(result)
    
    def convertCache(self):
        model = Llama3Cache(seqLen=Constants.maxSeqLen, config=self.config).eval()
        key_shapes = [1, Constants.maxSeqLen, self.config.num_hidden_layers, model.cacheDim] if Constants.in_prefill else [1, 1, self.config.num_hidden_layers, model.cacheDim]
        value_shapes = [1, model.cacheDim, self.config.num_hidden_layers, Constants.maxSeqLen] if Constants.in_prefill else [1, model.cacheDim, self.config.num_hidden_layers, 1]
        example_key = torch.rand(size=key_shapes)
        example_value = torch.rand(size=value_shapes)
        example_idx = torch.tensor([0], dtype=torch.int32)
        traced_model = torch.jit.trace(model, (example_key, example_value, example_idx))
        mlmodel = ct.convert(
            traced_model,
            inputs=[
                ct.TensorType(
                    name="keyToCache", 
                    shape=key_shapes
                ),
                ct.TensorType(
                    name="valueToCache", 
                    shape=value_shapes
                ),
                ct.TensorType(
                    name="lastTokenIdx", 
                    shape=[1],
                    dtype=np.int32
                )
            ],
            outputs=[
                ct.TensorType(name="keyCacheDebug"),
                ct.TensorType(name="valueCacheDebug"),
            ],
            states=[
                ct.StateType(
                    wrapped_type=ct.TensorType(
                        shape=model.keyCacheShape,
                    ),
                    name="keyCache",
                ),
                ct.StateType(
                    wrapped_type=ct.TensorType(
                        shape=model.valueCacheShape,
                    ),
                    name="valueCache",
                ),
            ],
            minimum_deployment_target=ct.target.iOS18,
            # convert_to="milinternal",
            compute_units=ct.ComputeUnit.CPU_AND_NE
        )
        name = "prefillCache" if Constants.in_prefill else "extCache"
        # print(mlmodel)
        mlmodel.save(f"{self.savingPath}/{name}.mlpackage")

    def combineMultiFunction(self, pairKey):
        pairs = self.multifunctionPairs
        desc = ct.utils.MultiFunctionDescriptor()
        directory = self.savingPath
        desc.add_function(
            f"{directory}/{pairs[pairKey][0]}.mlpackage",
            src_function_name="main",
            target_function_name=pairs[pairKey][0]
        )
        desc.add_function(
            f"{directory}/{pairs[pairKey][1]}.mlpackage",
            src_function_name="main",
            target_function_name=pairs[pairKey][1]
        )
        
        desc.default_function_name = pairs[pairKey][0]
        ct.utils.save_multifunction(desc, f"{directory}/{pairKey}.mlpackage")
        
    def combineMultifunctions(self):
        for key in self.multifunctionPairs.keys():
            self.combineMultiFunction(key)
    
    @staticmethod    
    def compile_mlpackages(directory_path):
        """
        Compiles all .mlpackage files in the given directory to .mlmodelc files
        
        Args:
            directory_path: Path to the directory containing .mlpackage files
        """
        import os
        import subprocess
        import glob
        # Ensure the directory path exists
        if not os.path.isdir(directory_path):
            raise ValueError(f"Directory does not exist: {directory_path}")
        
        mlpackage_files = glob.glob(os.path.join(directory_path, "*.mlpackage"))
        
        if not mlpackage_files:
            print(f"No .mlpackage files found in {directory_path}")
            return
        
        # Process each .mlpackage file
        for mlpackage_path in mlpackage_files:
            base_name = os.path.basename(mlpackage_path).replace('.mlpackage', '')
            destination_path = directory_path

            # skip existing
            mlmodelc_path = os.path.join(destination_path, f"{base_name}.mlmodelc")
            if os.path.exists(mlmodelc_path):
                print(f"Skipping {base_name}.mlpackage as {base_name}.mlmodelc already exists")
                continue
            
            try:
                cmd = ["xcrun", "coremlcompiler", "compile", mlpackage_path, destination_path]
                print(f"Running: {' '.join(cmd)}")
                
                result = subprocess.run(
                    cmd,
                    check=True,
                    text=True,
                    capture_output=True
                )
                
                print(f"Successfully compiled {base_name}.mlpackage to {base_name}.mlmodelc")
                
            except subprocess.CalledProcessError as e:
                print(f"Error compiling {mlpackage_path}: {e}")
                print(f"Error output: {e.stderr}")

    def compile(self):
        Converter.compile_mlpackages(self.savingPath)