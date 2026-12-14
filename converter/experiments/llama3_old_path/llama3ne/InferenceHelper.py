# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
import torch
import numpy as np
from typing import Tuple, Optional, List, Union
from transformers import AutoTokenizer
from ModelLoader import ModelLoader

class LLama3InferenceHelper:
    def __init__(self, 
                 maxSeqLen: int = 2048, 
                 userPrompt: Optional[str] = None, 
                 tokenizer = None, 
                 ):
        self.maxSeqLen = maxSeqLen
        
        if tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(Constants.llama_path)
        else:
            self.tokenizer = tokenizer
            
        self.userPrompt = userPrompt
        self.templatedPrompt = self.applyChatTemplate(self.userPrompt)
        self.tokenIDs = self.tokenizer.encode(self.templatedPrompt, return_tensors="pt", truncation=True)[0]
        
        self.inputLen: int = len(self.tokenIDs)
        self.currentIdx = self.inputLen - 1
        self.currentIdxTensor = torch.tensor([self.currentIdx], dtype=torch.int32)
        self.update_tensors()
        
    def update_tensors(self):
        """Update all tensors based on current tokenIDs"""
        self.paddedTokenIDs = self._pad_token_ids(self.tokenIDs, self.maxSeqLen)
        self._attentionMask = self.generateAttentionMaskPrefill(
            torch.tensor([self.tokenIDs.shape[0]], dtype=torch.int32), 
            self.maxSeqLen
        ) #(Sv, Sq)
        self.attentionMask = self._attentionMask.unsqueeze(0).unsqueeze(2)
        self.attentionMaskForOriginalCausualLM = self.generateAttentionMaskPrefill(
            inputLen=self.inputLen, 
            maxSeqLen=self.maxSeqLen
        ).transpose(0,1).unsqueeze(0).unsqueeze(0)
        self.positionIds = torch.arange(start=0, end=self.maxSeqLen-1, dtype=torch.float32)
        
        self.tokenIDsExt = self.tokenIDs[self.currentIdx:self.currentIdx+1].unsqueeze(0)  # last token Id
        self.attentionMaskExt = self.generateAttentionMaskExt(
            begin=torch.tensor([self.currentIdx], dtype=torch.int32),
            end=torch.tensor([self.currentIdx+1], dtype=torch.int32),
            maxSeqLen=self.maxSeqLen
        )
        self.positionIdExt = torch.tensor([self.currentIdx], dtype=torch.float16)
        
        # NumPy variants
        self.tokenIDs_np = self.tokenIDs.detach().numpy().astype(np.int32)
        self.tokenIDsExt_np = self.tokenIDsExt.detach().numpy().astype(np.int32)
        self.paddedTokenIDs_np = self.paddedTokenIDs.detach().numpy().astype(np.int32)
        self.attentionMask_np = self.attentionMask.detach().numpy().astype(np.float16)
        self.positionIds_np = self.positionIds.detach().numpy().astype(np.float16)
        self.positionIdExt_np = self.positionIdExt.detach().numpy().astype(np.float16)
        self.attentionMaskExt_np = self.attentionMaskExt.detach().numpy().astype(np.float16)
        self.currentIdxTensor_np = self.currentIdxTensor.detach().numpy().astype(np.int32)
    
    def add_token(self, token_id: int):
        """Add a new token to the sequence and update state"""
        if self.inputLen < self.maxSeqLen:
            if self.inputLen == len(self.tokenIDs):
                # Append new token
                self.tokenIDs = torch.cat([self.tokenIDs, torch.tensor([token_id], dtype=torch.long)])
            else:
                # Substitute at current position
                self.tokenIDs[self.inputLen] = token_id
                
            self.inputLen += 1
            self.currentIdx = self.inputLen - 1
            self.currentIdxTensor = torch.tensor([self.currentIdx], dtype=torch.int32)
            self.update_tensors()
        else:
            raise ValueError(f"Maximum sequence length {self.maxSeqLen} reached")
    
    def applyChatTemplate(self, prompt: str) -> str:
        """Apply chat template to user prompt"""
        return f"<|start_header_id|>user<|end_header_id|>{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>"
    
    def _pad_token_ids(self, token_ids: torch.Tensor, max_length: int) -> torch.Tensor:
        max_length = max_length-1
        padded_input_ids = torch.full((1, max_length), 0, dtype=torch.long)
        padded_input_ids[0, :token_ids.shape[0]] = token_ids
        return padded_input_ids
    
    @staticmethod
    def generateBeginEndforPrefillFromTokenIds(tokenIDs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        assert(tokenIDs.dim() == 1)
        begin = torch.tensor([0], dtype=torch.int32, device=tokenIDs.device)
        end = torch.tensor([tokenIDs.shape[0]], dtype=torch.int32, device=tokenIDs.device)
        return begin, end
    
    @staticmethod
    def generateAttentionMaskPrefill(inputLen: int, maxSeqLen: int) -> torch.Tensor:
        # This creates a block matrix of 
        # T | Z
        # N | Z
        # Where T triangular matrix where the upper half is 0. This is the transpose of a normal attention mask matrix because the way that attention is implemented in ANE
        # N is -inf, for entries in the padding.
        # Z is zeros, cannot be -inf everywhere or the softmax function will produce NaN.
        maxSeqLen = maxSeqLen-1
        mask = torch.full((maxSeqLen, maxSeqLen-1), 0.0, dtype=torch.float16)
        for j in range(inputLen):
            for i in range(inputLen):
                if i <= j: 
                    mask[i, j] = 0.0
                else:
                    mask[i, j] = float('-inf')
                    
            for i in range(inputLen, maxSeqLen):
                mask[i, j] = float('-inf')
            
            
        
        return mask
    
    @staticmethod
    def generateAttentionMaskExt(begin: torch.Tensor, end: torch.Tensor, maxSeqLen: int) -> torch.Tensor:
        # Create a tensor of shape (1, maxSeqLen, 1, 1) filled with negative infinity
        mask = torch.full((1, maxSeqLen, 1, 1), float('-inf'), dtype=torch.float16)
        
        # Set values from 0 to begin to 0.0
        if begin > 0:
            mask[0, 0:begin.item(), 0, 0] = 0.0
        
        # Set values from -(end-begin) to maxSeqLen to 0.0
        offset = end.item() - begin.item()
        if maxSeqLen - offset > 0:
            mask[0, -offset:maxSeqLen, 0, 0] = 0.0
        
        zero = torch.full((1, maxSeqLen, 1, 1), 0.0, dtype=torch.float16)
        return mask


import coremltools as ct
import torch
import numpy as np
from abc import ABC, abstractmethod

class InferencesComparer:
    
    def __init__(self):
        self.embOutNp = None
        self.embOutTorch = None
        self.layersOutNp: np.array = None
        self.layersOutTorch: torch.Tensor = None
    
    @staticmethod
    def tensors_allclose(np_tensor, torch_tensor):
        torch_np = torch_tensor.detach().cpu().numpy()
        return np.allclose(np_tensor, torch_np, atol=1e-03)
    
    def compareEmbOuts(self):
        return self.tensors_allclose(
            np_tensor=self.embOutNp,
            torch_tensor=self.embOutTorch,
        )
        
    def compareLayersOuts(self):
        return self.tensors_allclose(
            np_tensor=self.layersOutNp,
            torch_tensor=self.layersOutTorch,
        )
        
    def compareAll(self):
        print("Compareing All.")
        embRes = self.compareEmbOuts()
        if embRes:
            print("Embs is all close.")
        else:
            print("Embs is not all close.")
            print("embOutNp")
            print(self.embOutNp[0, :, 0, :16])
            print("embOutTorch")
            print(self.embOutTorch[0, :, 0, :16])
        
        layersRes = self.compareLayersOuts()
        if layersRes:
            print("Layers is all close.")
        else:
            print("Layers is not all close.")
            print("layersOutNp")
            print(self.layersOutNp[0, :, :16])
            print("layersOutTorch")
            print(self.layersOutTorch[0, :, :16])


class NoCacheInference(ABC):
    
    def __init__(self, maxNewTokens, maxSeqLen, comparer: InferencesComparer = None):
        self.maxNewTokens = maxNewTokens
        self.maxSeqLen = maxSeqLen
        self.tokenizer = AutoTokenizer.from_pretrained(Constants.llama_path)
        self.comparer = comparer
    
    def getEmbs(self, helper: LLama3InferenceHelper):
        pass
    
    def predict(self, helper):
        # Get embeddings
        embs = self.getEmbs(helper)
        
        # Process through decoder layers
        hiddenStates = self.getLayerResults(helper, embs)
        
        # Get logits for next token prediction - pass helper to getLogits
        logits = self.getLogits(hiddenStates, helper)
        
        next_token_id = self.selectNextTokenFrom(logits, helper)
        
        return next_token_id
    
    def generate(self, prompt):
        # Initialize with user prompt
        helper = LLama3InferenceHelper(
            maxSeqLen=self.maxSeqLen,
            userPrompt=prompt,
            tokenizer=self.tokenizer
        )
        
        generated_text_tokens = []
        
        with torch.no_grad():
            for ind in range(self.maxNewTokens):
                print(f"Token generation iteration: {ind}")
                next_token_id = self.predict(helper)
                generated_text_tokens.append(next_token_id)
                new_token_text = self.tokenizer.decode([next_token_id], skip_special_tokens=False)
                print(f"New token ID: {next_token_id}, Text: '{new_token_text}'")

                if next_token_id == self.tokenizer.eos_token_id:
                    break

                helper.add_token(next_token_id)
        
        generated_text = self.tokenizer.decode(generated_text_tokens, skip_special_tokens=True)
        
        return generated_text
    
    # MARK: Helper Methods
    
    @staticmethod
    def bd1sToBsd(bd1sTensor: torch.Tensor) -> torch.Tensor:
        if bd1sTensor.ndim != 4:
            raise ValueError("Input tensor must be 4-dimensional with shape (B, D, 1, S)")
        if bd1sTensor.shape[2] != 1:
            raise ValueError("The third dimension of BD1S must be 1")

        tensor = bd1sTensor.squeeze(2)  # Now tensor is of shape (B, D, S)
        tensor = tensor.permute(0, 2, 1)
        
        return tensor
        

class NoCacheInferenceCoreML(NoCacheInference):
    
    def __init__(self, folder_path, maxNewTokens, maxSeqLen, comparer: InferencesComparer = None, combEmbHead: bool = True, combDecoders = False, useC: bool = False):
        # Select the model class and extension based on useC
        ModelClass = ct.models.CompiledMLModel if useC else ct.models.MLModel
        ext = ".mlmodelc" if useC else ".mlpackage"
        
        self.rotaryEmb = ModelClass(f"{folder_path}/rotaryEmb{ext}")
        
        if combDecoders == False:
            self.decoderPrefill1 = ModelClass(f"{folder_path}/decoderPrefill1{ext}")
            self.decoderPrefill2 = ModelClass(f"{folder_path}/decoderPrefill2{ext}")
            print("decoderPrefill init success")
        
        if combEmbHead:
            self.emb = ModelClass(f"{folder_path}/combEmbHead{ext}", function_name="emb")
            self.head = ModelClass(f"{folder_path}/combEmbHead{ext}", function_name="head")
        else:
            self.emb = ModelClass(f"{folder_path}/emb{ext}")
            self.head = ModelClass(f"{folder_path}/head{ext}")
        super().__init__(maxNewTokens = maxNewTokens, maxSeqLen = maxSeqLen)
        
    
    def getEmbs(self, helper: LLama3InferenceHelper):
        inputs = {'inputIds': helper.paddedTokenIDs_np}
        output = self.emb.predict(inputs)['hiddenStates']
        if self.comparer is not None:
            self.comparer.embOutNp = output
        return output
    
    def getRotaryEmbPrefill(self, helper: LLama3InferenceHelper) -> torch.Tensor:
        inputs = {
            "positionIds": helper.positionIds_np
        }
        output = self.rotaryEmb.predict(inputs)
        cos, sin = output["cos"], output["sin"]
        return cos, sin
    
    def getLayerResults(self, helper: LLama3InferenceHelper, embs: torch.Tensor) -> torch.Tensor:
        cos, sin = self.getRotaryEmbPrefill(helper)
        inputs = {
            'inputEmbs': embs,
            'attentionMask': helper.attentionMask_np,
            "cos": cos,
            "sin": sin
        }
        output = self.decoderPrefill1.predict(inputs)
        hiddenStates, keyToCache1, valueToCache1 = output["hiddenStates"], output["keyToCache"], output["valueToCache"]
        inputs = {
            'inputEmbs': hiddenStates,
            'attentionMask': helper.attentionMask_np,
            "cos": cos,
            "sin": sin
        }
        output = self.decoderPrefill2.predict(inputs)
        hiddenStates, keyToCache2, valueToCache2 = output["hiddenStates"], output["keyToCache"], output["valueToCache"]
        return hiddenStates
    
    def getLogits(self, hiddenStates, helper: LLama3InferenceHelper):
        last_hidden_state = hiddenStates[:, :, :, helper.currentIdx:helper.currentIdx+1]
        
        inputs = {'lastEmb': last_hidden_state}
        output = self.head.predict(inputs)
        return output['logits']
    
    def selectNextTokenFrom(self, logits, helper):
        return int(np.argmax(logits[0, 0, :]))
    
from llama3ne.attention import Llama3Cache
class YesCacheInferenceCoreML(NoCacheInferenceCoreML):
    def __init__(self, folder_path, maxNewTokens, maxSeqLen, comparer=None, combEmbHead=True, combDecoders=True, useC: bool=False):
        ModelClass = ct.models.CompiledMLModel if useC else ct.models.MLModel
        ext = ".mlmodelc" if useC else ".mlpackage"
        self.prefillCache = ModelClass(f"{folder_path}/prefillCache{ext}", compute_units=ct.ComputeUnit.CPU_AND_NE)
        self.extCache = ModelClass(f"{folder_path}/extCache{ext}", compute_units=ct.ComputeUnit.CPU_AND_NE)
        print("cache init success")
        super().__init__(folder_path, maxNewTokens, maxSeqLen, comparer, combEmbHead, combDecoders, useC)
        
        # Select the model class and extension based on useC
        ModelClass = ct.models.CompiledMLModel if useC else ct.models.MLModel
        ext = ".mlmodelc" if useC else ".mlpackage"
        
        if combDecoders:
            self.decoderPrefill1 = ModelClass(f"{folder_path}/decoder1{ext}", function_name="decoderPrefill1")
            self.decoderExt1 = ModelClass(f"{folder_path}/decoder1{ext}", function_name="decoderExt1")
            self.decoderPrefill2 = ModelClass(f"{folder_path}/decoder2{ext}", function_name="decoderPrefill2")
            self.decoderExt2 = ModelClass(f"{folder_path}/decoder2{ext}", function_name="decoderExt2")
        else:
            self.decoderExt1 = ModelClass(f"{folder_path}/decoderExt1{ext}")
            self.decoderExt2 = ModelClass(f"{folder_path}/decoderExt2{ext}")
        
        print("decoder init success")
        
    def getEmbsExt(self, helper: LLama3InferenceHelper) -> torch.Tensor:
        inputs = {'inputIds': helper.tokenIDsExt_np}
        output = self.emb.predict(inputs)['hiddenStates']
        if self.comparer is not None:
            self.comparer.embOutTorch = output
        return output
        
    def getRotaryEmbExt(self, helper: LLama3InferenceHelper) -> torch.Tensor:
        inputs = {
            "positionIds": helper.positionIdExt_np
        }
        output = self.rotaryEmb.predict(inputs)
        cos, sin = output["cos"], output["sin"]
        return cos, sin
        
    def getLayerResultsPrefill(self, helper: LLama3InferenceHelper, embs: torch.Tensor):
        cos, sin = self.getRotaryEmbPrefill(helper)
        inputs = {
            'inputEmbs': embs,
            'attentionMask': helper.attentionMask_np,
            "cos": cos,
            "sin": sin
        }
        state1 = self.decoderPrefill1.make_state()
        output = self.decoderPrefill1.predict(inputs, state1)
        hiddenStates, keyToCache1 = output["hiddenStates"], output["keyToCache"]
        inputs = {
            'inputEmbs': hiddenStates,
            'attentionMask': helper.attentionMask_np,
            "cos": cos,
            "sin": sin
        }
        state2 = self.decoderPrefill2.make_state()
        output = self.decoderPrefill2.predict(inputs, state2)
        hiddenStates, keyToCache2 = output["hiddenStates"], output["keyToCache"]
        return hiddenStates, keyToCache1, state1, keyToCache2, state2

    def getLayerResultsExt(self, helper: LLama3InferenceHelper, embs: torch.Tensor, keyCache1, keyCache2, state1, state2) -> torch.Tensor:
        cos, sin = self.getRotaryEmbExt(helper)
        inputs = {
            'inputEmbs': embs,
            'attentionMask': helper.attentionMaskExt_np,
            "cos": cos,
            "sin": sin,
            "keyCache": keyCache1,
        }
        output1 = self.decoderExt1.predict(inputs, state1)
        hiddenStates1, keyToCache1, valueToCache1 = output1["hiddenStates"], output1["keyToCache"], output1["valueToCache"]
        inputs = {
            'inputEmbs': hiddenStates1,
            'attentionMask': helper.attentionMaskExt_np,
            "cos": cos,
            "sin": sin,
            "keyCache": keyCache2,
        }
        output2 = self.decoderExt2.predict(inputs,state2)
        hiddenStates, keyToCache2, valueToCache2 = output2["hiddenStates"], output2["keyToCache"], output2["valueToCache"]
        return hiddenStates, keyToCache1, valueToCache1, keyToCache2, valueToCache2
    
    def getLogitsExt(self, hiddenStates: torch.Tensor, helper: LLama3InferenceHelper):
        last_hidden_state = hiddenStates
        inputs = {'lastEmb': last_hidden_state}
        output = self.head.predict(inputs)
        return output['logits']
    
    def predictPrefill(self, helper):
        embs = self.getEmbs(helper)
        hiddenStates, keyToCache1, state1, keyToCache2, state2 = self.getLayerResultsPrefill(helper, embs)
        logits = self.getLogits(hiddenStates, helper)
        
        next_token_id = self.selectNextTokenFrom(logits, helper)
        
        return next_token_id, keyToCache1, state1, keyToCache2, state2
    
    def predictExt(self, helper, keyCache1, keyCache2, state1, state2):
        embs = self.getEmbsExt(helper)
        hiddenStates, keyToCache1, valueToCache1, keyToCache2, valueToCache2 = self.getLayerResultsExt(helper, embs, keyCache1, keyCache2, state1, state2)
        logits = self.getLogitsExt(hiddenStates, helper)
        next_token_id = self.selectNextTokenFrom(logits, helper)
        return next_token_id, keyToCache1, valueToCache1, keyToCache2, valueToCache2
    
    def generate(self, prompt):
        print("generate start")
        helper = LLama3InferenceHelper(
            maxSeqLen=self.maxSeqLen,
            userPrompt=prompt,
            tokenizer=self.tokenizer
        )
        
        first_token_id, keyToCache1, stateV1, keyToCache2, stateV2 = self.predictPrefill(helper)
        print("predictPrefill success")
        
        dumbValueToCache = np.zeros(shape=(1, 512, 8, Constants.maxSeqLen-1), dtype=np.float16)
        state1 = self.prefillCache.make_state()
        state2 = self.prefillCache.make_state()
        inputs = {
            "keyToCache": keyToCache1,
            "valueToCache": dumbValueToCache,
            "lastTokenIdx": helper.currentIdxTensor_np
        }
        output = self.prefillCache.predict(inputs, state=state1)
        keyCache1, valueCache1 = output["keyCacheDebug"], output["valueCacheDebug"]
        inputs = {
            "keyToCache": keyToCache2,
            "valueToCache": dumbValueToCache,
            "lastTokenIdx": helper.currentIdxTensor_np
        }
        output = self.prefillCache.predict(inputs, state=state2)
        keyCache2, valueCache2 = output["keyCacheDebug"], output["valueCacheDebug"]
        
        first_token_text = self.tokenizer.decode([first_token_id], skip_special_tokens=False)
        print(f"Prefill. currentIdxTensor_np {helper.currentIdxTensor_np} token ID: {first_token_id}, Text: '{first_token_text}'")
        generated_text_tokens = [first_token_id]
        helper.add_token(first_token_id)

        for ind in range(self.maxNewTokens-1):
            print(f"Token generation iteration: {ind+1}. helper Index {helper.currentIdx}.")
            next_token_id, keyToCache1, valueToCache1, keyToCache2, valueToCache2 = self.predictExt(helper, keyCache1, keyCache2, stateV1, stateV2)
            inputs = {
                "keyToCache": keyToCache1,
                "valueToCache": valueToCache1,
                "lastTokenIdx": helper.currentIdxTensor_np
            }
            output = self.extCache.predict(inputs, state1)
            keyCache1, valueCache1 = output["keyCacheDebug"], output["valueCacheDebug"]
            inputs = {
                "keyToCache": keyToCache2,
                "valueToCache": valueToCache2,
                "lastTokenIdx": helper.currentIdxTensor_np
            }
            output = self.extCache.predict(inputs, state2)
            keyCache2, valueCache2 = output["keyCacheDebug"], output["valueCacheDebug"]
            generated_text_tokens.append(next_token_id)
            new_token_text = self.tokenizer.decode([next_token_id], skip_special_tokens=False)
            print(f"New token ID: {next_token_id}, Text: '{new_token_text}'")

            if next_token_id == self.tokenizer.eos_token_id:
                break

            helper.add_token(next_token_id)
        
        generated_text = self.tokenizer.decode(generated_text_tokens, skip_special_tokens=True)
        
        return generated_text
    
    
    
from llama3ne.attention import *

class NoCacheInferencePyTorch(NoCacheInference):
    def __init__(self, maxNewTokens, maxSeqLen):
        Constants.loadLaterHalf = False
        self.emb = Llama3WordEmbedding.from_pretrained(
            Constants.llama_path,
        ).eval()
        self.decoderLayers = ModelLoader.loadTorchModel()
        
        import operator
        from safetensors import safe_open
        def get_module_by_path(model, path):
            """Helper function to get module by path, handling numeric indices"""
            if not path:
                return model
            
            current = model
            for part in path.split('.'):
                if part.isdigit():
                    current = current[int(part)]  # Use indexing for numbers
                else:
                    current = getattr(current, part)  # Use attribute access for names
            
            return current
        
        self.head = Llama3Head.from_pretrained(
            Constants.llama_path,
        ).eval()
        self.rotary_emb = Llama3RotaryEmbedding(config=self.decoderLayers.config)
        Constants.loadLaterHalf = True
        self.secondDecoders = ModelLoader.loadTorchModel()
        
        super().__init__(maxNewTokens = maxNewTokens, maxSeqLen = maxSeqLen)
        
    def getEmbs(self, helper: LLama3InferenceHelper) -> torch.Tensor:
        output = self.emb.forward(input_ids = helper.paddedTokenIDs)
        if self.comparer is not None:
            self.comparer.embOutTorch = output
        return output
    
    def getLayerResults(self, helper: LLama3InferenceHelper, embs: torch.Tensor) -> torch.Tensor:
        cos, sin = self.rotary_emb.forward(helper.positionIds)
        hiddenStates, keyToCache1, valueToCache1 = self.decoderLayers.forward(
            inputs_embeds=embs,
            attention_mask=helper.attentionMask,
            cos=cos,
            sin=sin
        )
        hiddenStates, keyToCache2, valueToCache2 = self.secondDecoders.forward(
            inputs_embeds=hiddenStates,
            attention_mask=helper.attentionMask,
            cos=cos,
            sin=sin
        )
        keyToCache=torch.concat((keyToCache1, keyToCache2), dim=2)
        valueToCache=torch.concat((valueToCache1, valueToCache2), dim=2)
        return hiddenStates.squeeze(2).permute(0, 2, 1)
    
    def getLogits(self, hiddenStates: torch.Tensor, helper: LLama3InferenceHelper):
        last_hidden_state = hiddenStates[:, :, :, helper.currentIdx:helper.currentIdx+1]
        output = self.head.forward(last_embed=last_hidden_state)
        return output
    
    def selectNextTokenFrom(self, next_token_logits, helper):
        return int(torch.argmax(input = next_token_logits[0, 0, :]))

from constants import Constants
class YesCacheInferencePytorch(NoCacheInferencePyTorch):
    def __init__(self, maxNewTokens, maxSeqLen):
        super().__init__(maxNewTokens, maxSeqLen)
        self.cache1 = Llama3Cache(seqLen=maxSeqLen, config=self.decoderLayers.config)
        self.cache2 = Llama3Cache(seqLen=maxSeqLen, config=self.decoderLayers.config)

    def getEmbsExt(self, helper: LLama3InferenceHelper) -> torch.Tensor:
        output = self.emb.forward(input_ids = helper.tokenIDsExt)
        if self.comparer is not None:
            self.comparer.embOutTorch = output
        return output
        
    def getLayerResultsPrefill(self, helper: LLama3InferenceHelper, embs: torch.Tensor) -> torch.Tensor:
        cos, sin = self.rotary_emb.forward(helper.positionIds)
        hiddenStates, keyToCache1, valueToCache1 = self.decoderLayers.forward(
            inputs_embeds=embs,
            attention_mask=helper.attentionMask,
            cos=cos,
            sin=sin,
            keyCache=torch.zeros([1, 1, 8, 512]),
            valueCache=torch.zeros([1, 512, 8, 1]),
        )
        print("getLayerResultsPrefill hiddenStates", hiddenStates[0, :7, 0, :5])
        print("getLayerResultsPrefill max", hiddenStates.max(), "min", hiddenStates.min())
        hiddenStates, keyToCache2, valueToCache2 = self.secondDecoders.forward(
            inputs_embeds=hiddenStates,
            attention_mask=helper.attentionMask,
            cos=cos,
            sin=sin
        )
        hiddenStates = hiddenStates
        return hiddenStates, keyToCache1, valueToCache1, keyToCache2, valueToCache2

    def getLayerResultsExt(self, helper: LLama3InferenceHelper, embs: torch.Tensor) -> torch.Tensor:
        cos, sin = self.rotary_emb.forward(helper.positionIdExt)
        hiddenStates, keyToCache1, valueToCache1 = self.decoderLayers.forward(
            inputs_embeds=embs,
            attention_mask=helper.attentionMaskExt,
            cos=cos,
            sin=sin,
            keyCache=helper.keyCache1,
            valueCache=helper.valueCache1
        )
        hiddenStates, keyToCache2, valueToCache2 = self.secondDecoders.forward(
            inputs_embeds=hiddenStates,
            attention_mask=helper.attentionMaskExt,
            cos=cos,
            sin=sin,
            keyCache=helper.keyCache2,
            valueCache=helper.valueCache2
        )
        return hiddenStates, keyToCache1, valueToCache1, keyToCache2, valueToCache2
    
    def getLogitsExt(self, hiddenStates: torch.Tensor, helper: LLama3InferenceHelper):
        last_hidden_state = hiddenStates
        output = self.head.forward(last_embed=last_hidden_state)
        return output
    
    def predictPrefill(self, helper):
        embs = self.getEmbs(helper)
        hiddenStates, keyToCache1, valueToCache1, keyToCache2, valueToCache2 = self.getLayerResultsPrefill(helper, embs)
        logits = self.getLogits(hiddenStates, helper)
        
        next_token_id = self.selectNextTokenFrom(logits, helper)
        
        return next_token_id, keyToCache1, valueToCache1, keyToCache2, valueToCache2
    
    def predictExt(self, helper):
        embs = self.getEmbsExt(helper)
        hiddenStates, keyToCache1, valueToCache1, keyToCache2, valueToCache2 = self.getLayerResultsExt(helper, embs)
        logits = self.getLogitsExt(hiddenStates, helper)
        next_token_id = self.selectNextTokenFrom(logits, helper)
        return next_token_id, keyToCache1, valueToCache1, keyToCache2, valueToCache2

    def generate(self, prompt):
        helper = LLama3InferenceHelper(
            maxSeqLen=self.maxSeqLen,
            userPrompt=prompt,
            tokenizer=self.tokenizer
        )
        Constants.in_prefill = True
        with torch.no_grad():
            first_token_id, keyToCache1, valueToCache1, keyToCache2, valueToCache2  = self.predictPrefill(helper)
        print("keyToCache1 shape", keyToCache1.shape, "valueToCache1 shape", valueToCache1.shape)
            
        keyCache1, valueCache1 = self.cache1.forward(
            keyToCache=keyToCache1,
            valueToCache=valueToCache1,
            lastTokenIdx=helper.currentIdxTensor
        )
        helper.keyCache1 = keyCache1
        helper.valueCache1 = valueCache1
        keyCache2, valueCache2 = self.cache2.forward(
            keyToCache=keyToCache2,
            valueToCache=valueToCache2,
            lastTokenIdx=helper.currentIdxTensor
        )
        helper.keyCache2 = keyCache2
        helper.valueCache2 = valueCache2
        print("keyCache2", keyCache2[0, :7, 0, :5])
        first_token_text = self.tokenizer.decode([first_token_id], skip_special_tokens=False)
        print(f"Prefill token ID: {first_token_id}, Text: '{first_token_text}'")
        generated_text_tokens = [first_token_id]
        
        Constants.in_prefill = False
        with torch.no_grad():
            for ind in range(self.maxNewTokens-1):
                print(f"Token generation iteration: {ind+1}")
                
                # self.decoderLayers.keyCache = self.cache1.keyCache
                # self.decoderLayers.valueCache = self.cache1.valueCache
                # self.secondDecoders.keyCache = self.cache2.keyCache
                # self.secondDecoders.valueCache = self.cache2.valueCache
                
                next_token_id, keyToCache1, valueToCache1, keyToCache2, valueToCache2 = self.predictExt(helper)
                keyCache1, valueCache1 = self.cache1.forward(
                    keyToCache=keyToCache1,
                    valueToCache=valueToCache1,
                    lastTokenIdx=helper.currentIdxTensor
                )
                helper.keyCache1 = keyCache1
                helper.valueCache1 = valueCache1
                keyCache2, valueCache2 = self.cache2.forward(
                    keyToCache=keyToCache2,
                    valueToCache=valueToCache2,
                    lastTokenIdx=helper.currentIdxTensor
                )
                helper.keyCache2 = keyCache2
                helper.valueCache2 = valueCache2
                generated_text_tokens.append(next_token_id)
                new_token_text = self.tokenizer.decode([next_token_id], skip_special_tokens=False)
                print(f"New token ID: {next_token_id}, Text: '{new_token_text}'")

                if next_token_id == self.tokenizer.eos_token_id:
                    break

                helper.add_token(next_token_id)
        
        generated_text = self.tokenizer.decode(generated_text_tokens, skip_special_tokens=True)
        
        return generated_text
        
        
        
class OriginalCausualLMInference(NoCacheInference):
    def __init__(self, maxNewTokens, maxSeqLen):
        config = modeling_llama.LlamaConfig.from_pretrained("<HOME>/files/code/Llama-3.2-1B")
        config._attn_implementation = "eager"
        self.causualLM = modeling_llama.LlamaForCausalLM.from_pretrained(
            "<HOME>/files/code/Llama-3.2-1B",
            config=config,
            )
        super().__init__(maxNewTokens, maxSeqLen)
        
    def predict(self, helper: LLama3InferenceHelper):
        
        logits = self.causualLM.forward(
            input_ids=helper.paddedTokenIDs,
            attention_mask=helper.attentionMaskForOriginalCausualLM,
            use_cache=False,
            return_dict=False,
        )[0]
        
        next_token_id = self.selectNextTokenFrom(logits, helper)
        return next_token_id
        
    def selectNextTokenFrom(self, logits, helper: LLama3InferenceHelper):
        next_token_logits = logits[0, helper.currentIdx, :]
        return int(torch.argmax(input=next_token_logits))

class EmbPlusOriginalCausualInference(OriginalCausualLMInference):
    def __init__(self, maxNewTokens, maxSeqLen):
        self.emb = Llama3WordEmbedding.from_pretrained(
            "<HOME>/files/code/Llama-3.2-1B",
            torch_dtype = torch.float32,
        ).eval()
        super().__init__(maxNewTokens, maxSeqLen)
        
    def getEmbs(self, helper: LLama3InferenceHelper) -> torch.Tensor:
        output = self.emb.forward(input_ids = helper.paddedTokenIDs)
        return output
    
    def predict(self, helper):
        
        embs = self.getEmbs(helper=helper)
        embs = self.bd1sToBsd(embs)
        
        logits = self.causualLM.forward(
            inputs_embeds=embs,
            attention_mask=helper.attentionMaskForOriginalCausualLM,
            use_cache=False,
            return_dict=False,
        )[0]
        
        next_token_id = self.selectNextTokenFrom(logits, helper)
        return next_token_id
    
class EmbOriModelHeadInference(NoCacheInferencePyTorch):
    def __init__(self, maxNewTokens, maxSeqLen):
        super().__init__(maxNewTokens, maxSeqLen)
        config = modeling_llama.LlamaConfig.from_pretrained("<HOME>/files/code/Llama-3.2-1B")
        config._attn_implementation = "eager"
        self.decoderLayers = modeling_llama.LlamaModel.from_pretrained(
            "<HOME>/files/code/Llama-3.2-1B",
            config=config,
        ).eval()
        
    def getLayerResults(self, helper, embs):
        hiddenStates = self.decoderLayers.forward(
            inputs_embeds=embs,
            attention_mask=helper.attentionMaskForOriginalCausualLM,
            use_cache=False,
            return_dict=False
        )[0]
        return hiddenStates
    
    def getEmbs(self, helper):
        embs = super().getEmbs(helper)
        embs = self.bd1sToBsd(embs)
        return embs
        
        
        
        

    