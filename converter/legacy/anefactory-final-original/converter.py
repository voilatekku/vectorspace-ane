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
    def __init__(self, savingPath: str, modelPath:str, convertModel: str, seqLens=[64], splitLayerSizes=[16, 16], integrateHead=False, ptq=False):
        self.savingPath = savingPath
        self.convertModel = convertModel
        
        self.multifunctionPairs = {
            "embHead": ("emb", "head"),
        }
        config = LlamaConfig.from_pretrained(modelPath)
        self.config = config
        
        # Validate splitLayerSizes
        if sum(splitLayerSizes) != config.num_hidden_layers:
            raise ValueError(f"Sum of splitLayerSizes ({sum(splitLayerSizes)}) must equal config.num_hidden_layers ({config.num_hidden_layers})")
        
        self.splitLayerSizes = splitLayerSizes
        self.integrateHead = integrateHead
        self.shapeLoader = ShapeLoader(config=config, seqLens=seqLens)
        self.shapeLoader.attention.layerSize = splitLayerSizes[0]  # Use first split size
        self.modelLoader = ModelLoader(convertModel, modelPath, ptq)
        self.ptq = ptq
    
    def toMLModelCs(self):
        self.convertAll()
        # self.combineMultifunctions()
        Converter.compile_mlpackages(self.savingPath)
        
    def convertAll(self):
        self.convertEmb()
        self.convertDecoders(True)
        self.convertDecoders(False)
        self.convertCaches()
        self.convertMask(True)
        self.convertMask(False)
        
    def convertDecoders(self, inPrefill):
        self.registerOps()
        from NEModels import OutputMode
        
        beginLayerIndex = 0
        for i, layerSize in enumerate(self.splitLayerSizes):
            endLayerIndex = beginLayerIndex + layerSize
            
            # Determine outputMode based on position and integrateHead setting
            if i == len(self.splitLayerSizes) - 1:  # Last split
                if self.integrateHead:
                    outputMode = OutputMode.INTEGRATED_HEAD
                else:
                    outputMode = OutputMode.LAST
            else:
                outputMode = OutputMode.INTERMEDIATE
                
            self.convertDecoder(beginLayerIndex, endLayerIndex, i, outputMode, inPrefill)
            beginLayerIndex = endLayerIndex

        
    def convertCaches(self):
        self.registerOps()
        beginLayerIndex = 0
        for i, layerSize in enumerate(self.splitLayerSizes):
            endLayerIndex = beginLayerIndex + layerSize
            self.convertPrefillCache(i, beginLayerIndex, endLayerIndex, layerSize)
            self.convertExtCache(i, beginLayerIndex, endLayerIndex, layerSize)
            beginLayerIndex = endLayerIndex
        
    def convertPrefillCache(self, decoderNum, beginLayerIdx, endLayerIdx, layerCount):
        """Convert prefill cache model for a specific decoder split"""
        import torch
        import torch.nn as nn
        
        maxSeqLen = max(self.shapeLoader.seqLens)
        nLayer=endLayerIdx-beginLayerIdx

        class KVCacheModule(nn.Module):
            def __init__(self, config, nLayer):
                super().__init__()
                self.config = config
                self.register_buffer('kvCache', torch.zeros(2, nLayer, maxSeqLen, self.config.num_key_value_heads, self.config.head_dim))
            
            def forward(self, new_kv):
                shape = new_kv.shape[2]
                self.kvCache[:, :, :shape, :, :] = new_kv
                return self.kvCache[0:1, 0:1, 0:1, 0:1, 0:1].clone()

        model = KVCacheModule(self.config, nLayer)
        model.eval()
        
        # Input shape is only for the layers in this split
        example_new_kv = torch.randn(2, layerCount, maxSeqLen, self.config.num_key_value_heads, self.config.head_dim)
        traced_model = torch.jit.trace(model, (example_new_kv,))

        kv_shapes = []
        for seqLen in self.shapeLoader.seqLens:
            kv_shapes.append([2, layerCount, seqLen, self.config.num_key_value_heads, self.config.head_dim])
        
        coreml_model = ct.convert(
            traced_model,
            inputs=[
                ct.TensorType(name="new_kv", shape=ct.EnumeratedShapes(shapes=kv_shapes)),
            ],
            states=[
                ct.StateType(name="kvCache", wrapped_type=ct.TensorType(shape=model.kvCache.shape))
            ],
            minimum_deployment_target=ct.target.iOS18,
            compute_units=ct.ComputeUnit.CPU_AND_NE,
        )
        
        coreml_model.save(f"{self.savingPath}/prefillCache{decoderNum}.mlpackage")
        
    def convertExtCache(self, decoderNum, beginLayerIdx, endLayerIdx, layerCount):
        """Convert extension cache model for a specific decoder split"""
        import torch
        import torch.nn as nn
        
        maxSeqLen = max(self.shapeLoader.seqLens)
        nLayer = endLayerIdx-beginLayerIdx
        
        class KVCacheModule(nn.Module):
            def __init__(self, config, nLayer):
                super().__init__()
                self.config = config
                self.beginLayerIdx = beginLayerIdx
                self.endLayerIdx = endLayerIdx
                # Full cache for all layers
                self.register_buffer('kvCache', torch.zeros(2, nLayer, maxSeqLen, self.config.num_key_value_heads, self.config.head_dim))
            
            def forward(self, new_kv, position):
                # Update only the layers for this decoder split
                self.kvCache[:, :, position:position+1, :, :] = new_kv
                return self.kvCache[0:1, 0:1, 0:1, 0:1, 0:1].clone()

        model = KVCacheModule(self.config, nLayer)
        model.eval()
        
        # Create example inputs for tracing - input shape is only for layers in this split
        example_new_kv = torch.randn(2, layerCount, 1, self.config.num_key_value_heads, self.config.head_dim)
        example_position = torch.tensor(100)
        
        traced_model = torch.jit.trace(model, (example_new_kv, example_position))
        
        coreml_model = ct.convert(
            traced_model,
            inputs=[
                ct.TensorType(name="new_kv", shape=(2, layerCount, 1, self.config.num_key_value_heads, self.config.head_dim)),
                ct.TensorType(name="position", shape=(1,), dtype=np.int32)
            ],
            states=[
                ct.StateType(name="kvCache", wrapped_type=ct.TensorType(shape=model.kvCache.shape))
            ],
            minimum_deployment_target=ct.target.iOS18,
            compute_units=ct.ComputeUnit.CPU_AND_NE,
        )
        
        coreml_model.save(f"{self.savingPath}/extCache{decoderNum}.mlpackage")
        
    def convertMask(self, inPrefill):
        """Convert triangular mask generator based on stable.ipynb pattern"""
        import torch
        import torch.nn as nn
        
        class TriangularMaskGenerator(nn.Module):
            def __init__(self, inPrefill):
                super().__init__()
                self.inPrefill = inPrefill

            def forward(self, n, index):
                mask = torch.tril(torch.ones((n, n), dtype=torch.bool))
                zeros = torch.zeros_like(mask)
                mask = torch.where(mask, zeros, torch.tensor(float('-inf')))

                row = mask[index, :].clone()
                mask[0:1, :] = mask[index:index+1, :]
                mask[index:index+1, :] = row

                col = mask[:, index].clone()
                mask[:, 0:1] = mask[:, index:index+1]
                mask[:, index:index+1] = col

                mask[index:index+1, 0:1] = torch.tensor([float('-inf')])
                if not self.inPrefill:
                    negs = torch.full(size=(n, 1), fill_value=float('-inf'))
                    mask = torch.concat([negs, mask], dim=1)
                mask = mask.unsqueeze(0).unsqueeze(0)
                return mask

        model = TriangularMaskGenerator(inPrefill)
        model.eval()

        example_seq_len = torch.tensor([5], dtype=torch.int32)
        example_index = torch.tensor([2], dtype=torch.int32)
        
        traced_model = torch.jit.trace(model, (example_seq_len, example_index))
        
        coreml_model = ct.convert(
            traced_model,
            inputs=[
                ct.TensorType(name="seq_len", shape=(1,), dtype=np.int32),
                ct.TensorType(name="index", shape=(1,), dtype=np.int32)
            ],
            outputs=[
                ct.TensorType(name="mask")
            ],
            minimum_deployment_target=ct.target.iOS18,
            compute_units=ct.ComputeUnit.CPU_ONLY,
            pass_pipeline=ct.PassPipeline.DEFAULT,
            skip_model_load=False,
        )

        ext = "64" if not inPrefill else ""
        
        coreml_model.save(f"{self.savingPath}/maskPrefill{ext}.mlpackage")
        
    def convertEmb(self):
        print("convertEmb")
        torch_model = self.modelLoader.loadEmbFromSafeTensors()
        input_ids = torch.zeros(size=(1, 64), dtype=torch.int32)
        example_inputs: tuple[torch.Tensor] = (
            input_ids,
        )
        traced_model: torch.jit.ScriptModule = torch.jit.trace(
            torch_model,
            example_inputs=example_inputs,
        )
        print("Trace completed")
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
        if self.ptq:
            op_config = ct.optimize.coreml.OpPalettizerConfig(
                nbits=8, 
                # granularity="per_grouped_channel"
                )
        else: 
            op_config = ct.optimize.coreml.OpPalettizerConfig(
                # nbits=4, 
                mode="unique",
                granularity="per_grouped_channel"
                )
        config = ct.optimize.coreml.OptimizationConfig(global_config=op_config)
        mlmodel = ct.optimize.coreml.palettize_weights(mlmodel, config)
        mlmodel.save(f"{self.savingPath}/emb.mlpackage")
        print("convertEmb done")
        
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
        
    def convertDecoder(self, beginLayerIndex, endLayerIndex, nameNumber, outputMode, inPrefill):
        """Convert decoder following stride.ipynb pattern when it's the complete model"""
        seqLen = self.shapeLoader.seqLens[-1]
        torch_model = self.modelLoader.loadTorchModel(beginLayerIndex=beginLayerIndex, endLayerIndex=endLayerIndex, outputMode=outputMode, seqLen=seqLen, inPrefill=inPrefill)
        torch_model.eval()
        if not inPrefill:
            example_inputs = self.shapeLoader.attention.get_torch_stride_ext()
            ctInputs = self.shapeLoader.attention.get_coreml_inputs_stride_ext()
        else:
            example_inputs = self.shapeLoader.attention.get_torch_stride_pre()
            ctInputs = self.shapeLoader.attention.get_coreml_inputs_stride_pre()
        
        
        with torch.no_grad():
            traced_model = torch.jit.trace(torch_model, example_inputs)
        print("Trace Completed")
        # Set outputs based on outputMode
        from NEModels import OutputMode
        if outputMode == OutputMode.INTEGRATED_HEAD:
            outputs = [
                ct.TensorType(name="logits0"),
                ct.TensorType(name="logits1"),
                ct.TensorType(name="logits2"),
                ct.TensorType(name="kvs"),
            ]
        else:
            outputs = [
                ct.TensorType(name="hiddenStates"),
                ct.TensorType(name="kvs"),
            ]

        states = [
                ct.StateType(name="kvCache", wrapped_type=ct.TensorType(shape=torch_model.kvCache.shape)),
            ] \
            if not inPrefill else None
        
        mlmodel = ct.convert(
            traced_model,
            inputs=ctInputs,
            outputs=outputs,
            states=states,
            skip_model_load=True,
            minimum_deployment_target=ct.target.iOS18,
        )
        # meta = ct.optimize.coreml.get_weights_metadata(mlmodel)
        # print(meta)
        if self.ptq:
            op_config = ct.optimize.coreml.OpPalettizerConfig(nbits=8, weight_threshold=512)
            # head_config = ct.optimize.coreml.OpPalettizerConfig(nbits=8, weight_threshold=512)
            # op_name_configs = {
            #     "lm_head_1_weight_to_fp16": head_config,
            #     "lm_head_2_weight_to_fp16": head_config,
            #     "lm_head_3_weight_to_fp16": head_config,
            # }
            config = ct.optimize.coreml.OptimizationConfig(
                global_config=op_config, 
                # op_name_configs=op_name_configs
                )

            # op_config = ct.optimize.coreml.OpPalettizerConfig(nbits=6, weight_threshold=512)
            # config = ct.optimize.coreml.OptimizationConfig(global_config=op_config)
            mlmodel = ct.optimize.coreml.palettize_weights(mlmodel, config)
        else:
            pass
            # op_config = ct.optimize.coreml.OpPalettizerConfig(
            #     mode="unique",
            #     granularity="per_grouped_channel"
            # )
            # head_config = ct.optimize.coreml.OpPalettizerConfig(
            #     mode="unique",
            #     granularity="per_grouped_channel",
            #     group_size = 35
            # )
            # head_config3 = ct.optimize.coreml.OpPalettizerConfig(
            #     mode="unique",
            #     granularity="per_grouped_channel",
            #     group_size = 46
            # )
            # op_name_configs = {
            #     "head_lm_head_1_weight_to_fp16": head_config,
            #     "head_lm_head_2_weight_to_fp16": head_config,
            #     "head_lm_head_3_weight_to_fp16": head_config3,
            # }
            # config = ct.optimize.coreml.OptimizationConfig(global_config=op_config, op_name_configs=op_name_configs)
            # mlmodel = ct.optimize.coreml.palettize_weights(mlmodel, config)

        # Save with appropriate name based on nameNumber
        ext = "Ext" if not inPrefill else "Prefill"
        model_name = f"decoder{ext}{nameNumber}"
        mlmodel.save(f"{self.savingPath}/{model_name}.mlpackage")
        
    def convertHead(self):
        torch_model = self.modelLoader.loadHeadFromSafeTensors()
        shape = (1,1,self.config.hidden_size)
        example_inputs: tuple[torch.Tensor] = (
            torch.rand(size=shape),
        )
        traced_model: torch.jit.ScriptModule = torch.jit.trace(
            torch_model,
            example_inputs=example_inputs,
        )

        inputs: list[ct.TensorType] = [
            ct.TensorType(shape=shape, name="lastEmb"),
        ]

        outputs = [
                    ct.TensorType(name="logits0"),
                    ct.TensorType(name="logits1"),
                    ct.TensorType(name="logits2"),
                ]
        mlmodel: ct.models.MLModel = ct.convert(
            traced_model,
            inputs=inputs,
            outputs=outputs,
            minimum_deployment_target=ct.target.iOS18,
            skip_model_load=True,
        )
        
        if self.ptq:
            print(ct.optimize.coreml.get_weights_metadata(mlmodel))
            op_config = ct.optimize.coreml.OpPalettizerConfig(nbits=8, weight_threshold=512)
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

        @torch.library.custom_op("voila::slicealongdimtwo", mutates_args={}, device_types="cpu")
        def sliceAlongDimTwo(
            tensor: torch.Tensor, 
            begin: torch.Tensor, 
            end: torch.Tensor
            ) -> torch.Tensor:
            return tensor[:, :, begin:end].clone()
        torch.sliceAlongDimTwo = sliceAlongDimTwo
        @register_torch_op(torch_alias=["voila::slicealongdimtwo"], override=True)
        def slicealongdimtwo(context, node):
            tensor, begin, end = _get_inputs(context, node)
            begin = mb.concat(values=([0, 0], begin), axis=0)
            end = mb.concat(values=([1, 1], end), axis=0)
            result = mb.slice_by_index(
                x=tensor,
                begin=begin,
                end=end,
                begin_mask=[True,True, False],
                end_mask=[True, True, False],
                name=node.name
            )
            context.add(result)

        @torch.library.custom_op("voila::slice3dalongd1", mutates_args={}, device_types="cpu")
        def slice3DAlongD1(
            tensor: torch.Tensor, 
            begin: torch.Tensor, 
            end: torch.Tensor
            ) -> torch.Tensor:
            return tensor[:, begin:end, :].clone()
        torch.slice3DAlongD1 = slice3DAlongD1
        @register_torch_op(torch_alias=["voila::slice3dalongd1"], override=True)
        def slice3dalongd1(context, node):
            tensor, begin, end = _get_inputs(context, node)
            begin = mb.concat(values=([0, 0], begin), axis=0)
            end = mb.concat(values=([1, 1], end), axis=0)
            result = mb.slice_by_index(
                x=tensor,
                begin=begin,
                end=end,
                begin_mask=[True,False, True],
                end_mask=[True, False, True],
                name=node.name
            )
            context.add(result)

        @torch.library.custom_op("voila::updatekvcache_", mutates_args={"kvCache"}, device_types="cpu")
        def updateKVCache_(
            kvCache: torch.Tensor,
            updateTensor: torch.Tensor,
            kvStart: torch.Tensor,
            kvEnd: torch.Tensor,
            layerStart: torch.Tensor,
            layerEnd: torch.Tensor,
            seqStart: torch.Tensor, 
            seqEnd: torch.Tensor, 
            ) -> None:
            kvCache[kvStart:kvEnd, layerStart:layerEnd, seqStart:seqEnd, :].copy_(updateTensor)
        torch.updateKVCache_ = updateKVCache_
        @register_torch_op(torch_alias=["voila::updatekvcache"], override=True)
        def updatekvcache(context, node):
            kvCache, updateTensor, kvStart, kvEnd, layerStart, layerEnd, seqStart, seqEnd = _get_inputs(context, node)
            begin = mb.concat(values=(kvStart, layerStart, seqStart, [0]), axis=0)
            end = mb.concat(values=(kvEnd, layerEnd, seqEnd, [1]), axis=0)
            result = mb.slice_update(
                x=kvCache,
                update=updateTensor,
                begin=begin,
                end=end,
                begin_mask = [False, False, False, True],
                end_mask = [False, False, False, True],
                name = node.name
            )
            context.add(result)

        @torch.library.custom_op("voila::concatinterleaved2", mutates_args={}, device_types="cpu")
        def concatInterleaved2(
            tensor1: torch.Tensor, 
            tensor2: torch.Tensor
            ) -> torch.Tensor:
            return torch.cat([tensor1, tensor2], dim=2)
        
        torch.concatInterleaved2 = concatInterleaved2
        
        @register_torch_op(torch_alias=["voila::concatinterleaved2"], override=True)
        def concatinterleaved2(context, node):
            tensor1, tensor2 = _get_inputs(context, node)
            result = mb.concat(
                values=[tensor1, tensor2],
                axis=2,
                interleave=True,
                name=node.name
            )
            context.add(result)

        @torch.library.custom_op("voila::concatinterleaved3", mutates_args={}, device_types="cpu")
        def concatInterleaved3(
            tensor1: torch.Tensor, 
            tensor2: torch.Tensor,
            ) -> torch.Tensor:
            return torch.cat([tensor1, tensor2], dim=3)
        
        torch.concatInterleaved3 = concatInterleaved3
        
        @register_torch_op(torch_alias=["voila::concatinterleaved3"], override=True)
        def concatinterleaved3(context, node):
            tensor1, tensor2 = _get_inputs(context, node)
            result = mb.concat(
                values=[tensor1, tensor2],
                axis=3,
                interleave=True,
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