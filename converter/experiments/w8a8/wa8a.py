# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
import torch
import numpy as np
import pickle
import os
import shutil
from pathlib import Path
from datasets import load_dataset
from transformers import Qwen2Tokenizer
from ModelLoader import ModelLoader
from NEModels import *
from transformers import LlamaConfig
from Qwen3InferenceHelper import TokenStream
from pathlib import Path
import json
import torch
import gc  # Add this import

class DecoderDataloader:
    def __init__(self, model_components, tokenizer, save_dir="<VOLUME>/torchModels/calli"):
        self.model_components = model_components
        self.tokenizer = tokenizer
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)
        
        # Clear existing data
        for file in self.save_dir.glob("*.pt"):
            file.unlink()
        
        self.item_count = 0
        
        # Put all model components in eval mode
        self.model_components['emb'].eval()
        self.model_components['rotary_emb'].eval()
        for decoder in self.model_components['decoders']:
            decoder.eval()
        self.model_components['head'].eval()  # Also put head in eval mode
        
        # Initialize loss function
        self.loss_fn = torch.nn.CrossEntropyLoss()
    
    def save_decoder_inputs(self, inputs_dict):
        """Save decoder inputs to disk"""
        filename = self.save_dir / f"item_{self.item_count:06d}.pt"
        torch.save(inputs_dict, filename)
        self.item_count += 1
        
    def capture_prefill_inputs(self, token_stream, tokens, target_token):
        """Capture inputs during prefill phase with loss calculation"""
        with torch.no_grad():  # Prevent gradient accumulation
            # Pad tokens
            padded_input_ids = token_stream.pad(tokens)
            
            # Get embeddings
            hidden_states = self.model_components['emb'](padded_input_ids)
            
            # Get rotary embeddings
            position_ids = token_stream.generate_position_id()
            cos, sin = self.model_components['rotary_emb'](position_ids)
            
            # Generate attention mask
            attention_mask = token_stream.generate_attention_prefill(len(tokens))
            
            # For each decoder layer
            for decoder_ind, decoder in enumerate(self.model_components['decoders']):
                key_cache = token_stream.key_caches[decoder_ind]
                value_cache = token_stream.value_caches[decoder_ind]
                
                # Run decoder to get updated states and caches
                hidden_states_out, key_to_cache, value_to_cache = decoder(
                    hidden_states, cos, sin, attention_mask, key_cache, value_cache
                )
                
                # Calculate logits and loss for this decoder layer
                last_hidden = token_stream.gather_last_dimension(hidden_states_out)
                logits = self.model_components['head'](last_hidden)
                
                # Calculate loss
                target_tensor = torch.tensor([target_token], dtype=torch.long)
                loss = self.loss_fn(logits.squeeze(0), target_tensor).item()
                
                # Save decoder inputs with label and loss
                decoder_inputs = {
                    'phase': 'prefill',
                    'decoder_idx': decoder_ind,
                    'hidden_states': hidden_states.detach().clone(),
                    'cos': cos.detach().clone(),
                    'sin': sin.detach().clone(),
                    'attention_mask': attention_mask.detach().clone(),
                    'key_cache': key_cache.detach().clone(),
                    'value_cache': value_cache.detach().clone(),
                    'label': target_token,  # Save target token as label
                    'logits': logits.detach().clone(),
                    'loss': loss
                }
                self.save_decoder_inputs(decoder_inputs)
                
                # Update hidden states for next layer
                hidden_states = hidden_states_out
                
                # Update caches
                new_key_cache, new_value_cache = token_stream.update_prefill_cache(
                    key_cache, value_cache, key_to_cache, value_to_cache
                )
                token_stream.key_caches[decoder_ind] = new_key_cache
                token_stream.value_caches[decoder_ind] = new_value_cache
                
    def capture_extension_inputs(self, token_stream, token, target_token):
        """Capture inputs during extension phase for a single token with loss calculation"""
        with torch.no_grad():  # Prevent gradient accumulation
            # Update token stream state
            token_stream.tokens.append(token)
            token_stream.num_tokens_generated += 1
            
            # Get token tensor
            token_tensor = torch.tensor([[token]], dtype=torch.int32)
            
            # Get embeddings
            hidden_states = self.model_components['emb'](token_tensor)
            
            # Get rotary embeddings for current position
            cos, sin = self.model_components['rotary_emb'](token_stream.current_index_tensor_float16)
            
            # Generate attention mask
            attention_mask_ext = token_stream.generate_attention_mask_ext(token_stream.current_index)
            
            # For each decoder layer
            for decoder_ind, decoder in enumerate(self.model_components['decoders']):
                key_cache = token_stream.key_caches[decoder_ind]
                value_cache = token_stream.value_caches[decoder_ind]
                
                # Run decoder to get updated states and caches
                hidden_states_out, key_to_cache, value_to_cache = decoder(
                    hidden_states, cos, sin, attention_mask_ext, key_cache, value_cache
                )
                
                # Calculate logits and loss for this decoder layer
                logits = self.model_components['head'](hidden_states_out)
                
                # Calculate loss
                target_tensor = torch.tensor([target_token], dtype=torch.long)
                loss = self.loss_fn(logits.squeeze(0), target_tensor).item()
                
                # Save decoder inputs with label and loss
                decoder_inputs = {
                    'phase': 'extension',
                    'decoder_idx': decoder_ind,
                    'hidden_states': hidden_states.detach().clone(),
                    'cos': cos.detach().clone(),
                    'sin': sin.detach().clone(),
                    'attention_mask': attention_mask_ext.detach().clone(),
                    'key_cache': key_cache.detach().clone(),
                    'value_cache': value_cache.detach().clone(),
                    'label': target_token,  # Save target token as label
                    'logits': logits.detach().clone(),
                    'loss': loss
                }
                self.save_decoder_inputs(decoder_inputs)
                
                # Update hidden states for next layer
                hidden_states = hidden_states_out
                
                # Update caches
                new_key_cache, new_value_cache = token_stream.update_ext_cache(
                    key_cache, value_cache, key_to_cache, value_to_cache
                )
                token_stream.key_caches[decoder_ind] = new_key_cache
                token_stream.value_caches[decoder_ind] = new_value_cache

    def process_dataset_items(self, num_items=2):
        """Process dataset items and save decoder inputs with labels and losses"""
        # Load dataset
        dataset = load_dataset("neuralmagic/LLM_compression_calibration", split="train")
        
        processed_tokens = 0
        items_processed = 0
        
        for item in dataset:
            if items_processed >= num_items:
                break
                
            # Get messages
            messages = item['messages']
            
            # Tokenize the conversation
            full_tokens = self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=False,
                enable_thinking=False
            )
            print("len(full_tokens)", len(full_tokens))
            
            # Check if we'd exceed context window
            if processed_tokens + len(full_tokens) > 1024:
                continue
                
            user_only = [messages[0]]
            user_tokens = self.tokenizer.apply_chat_template(
                user_only,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False
            )
            
            assistant_start_idx = len(user_tokens) - 1  # Subtract prompt tokens
            assistant_tokens = full_tokens[assistant_start_idx:]
            
            print("len(user_tokens)", len(user_tokens))
            print("len(assistant_tokens)", len(assistant_tokens))
            
            # Initialize token stream for this conversation
            config = {"max_new_tokens": 100, "temperature": 0.7}
            token_stream = TokenStream(self.model_components, user_tokens, config)
            
            # Capture prefill phase - target is first assistant token
            if assistant_tokens:
                print("capture_prefill_inputs")
                target_token = assistant_tokens[0]
                self.capture_prefill_inputs(token_stream, user_tokens, target_token)
                token_stream.is_in_prefill = False
            
            # Capture extension phase for each assistant token
            # For each token, the target is the next token
            for i in range(len(assistant_tokens) - 1):
                current_token = assistant_tokens[i]
                target_token = assistant_tokens[i + 1]
                print(f"capture_extension_inputs: token {i}")
                self.capture_extension_inputs(token_stream, current_token, target_token)
                
            processed_tokens += len(full_tokens)
            items_processed += 1
            
            # Clean up after each item
            del token_stream
            torch.cuda.empty_cache()  # Clear GPU cache if using CUDA
            gc.collect()  # Force garbage collection
            
        print(f"Processed {items_processed} dataset items")
        print(f"Generated {self.item_count} decoder input items")

        metadata = {
            'total_items': self.item_count,
            'num_decoders': len(self.model_components['decoders']),
            'includes_labels': True,
            'includes_loss': True
        }
        with open(self.save_dir / "metadata.json", 'w') as f:
            json.dump(metadata, f)

class DecoderDataIterator:
    """Iterator that reads decoder inputs from disk"""
    def __init__(self, save_dir="<VOLUME>/torchModels/calli"):
        self.save_dir = Path(save_dir)
        
        # Load metadata
        with open(self.save_dir / "metadata.json", 'r') as f:
            self.metadata = json.load(f)
            
        self.total_items = self.metadata['total_items']
        self.current_idx = 0
        
    def __iter__(self):
        self.current_idx = 0
        return self
        
    def __next__(self):
        if self.current_idx >= self.total_items:
            raise StopIteration
            
        # Load item from disk
        filename = self.save_dir / f"item_{self.current_idx:06d}.pt"
        print(f"Loading item from {filename}")
        item = torch.load(filename)
        
        self.current_idx += 1
        return item
        
    def __len__(self):
        return self.total_items


def create_decoder_dataloader(model_components, tokenizer, num_dataset_items=2):
    """Create dataloader for decoder inputs"""
    # Generate and save data
    dataloader = DecoderDataloader(model_components, tokenizer)
    dataloader.process_dataset_items(num_dataset_items)