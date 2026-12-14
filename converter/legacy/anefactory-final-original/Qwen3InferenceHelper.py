import torch
import numpy as np

class TokenStream:
    def __init__(self, model_components, tokens, config):
        self.model_components = model_components
        self.tokens = tokens  # Now just a flat list of integers
        self.config = config
        self.is_in_prefill = True
        
        # Constants from the shape info
        self.hidden_size = 1024
        self.head_dim = 128
        self.seq_len = 1024
        self.layer_size = 28
        self.cache_size = 1024
        self.context_window = 1024
        
        # Initialize caches for prefill (small initial size)
        num_decoders = len(model_components['decoders'])
        self.key_caches = [torch.zeros(1, 1, self.layer_size, self.cache_size, dtype=torch.float16) 
                          for _ in range(num_decoders)]
        self.value_caches = [torch.zeros(1, self.cache_size, self.layer_size, 1, dtype=torch.float16) 
                            for _ in range(num_decoders)]
        
        # Track generation
        self.prefill_length = len(tokens)
        self.num_tokens_generated = 0
        
    @property
    def current_length(self):
        """Total number of tokens including generated ones"""
        return len(self.tokens)
        
    @property
    def current_index(self):
        """Current position index"""
        return self.current_length - 1
        
    @property
    def last_token_tensor(self):
        """Get last token as tensor with shape [1, 1]"""
        last_token = self.tokens[-1]
        return torch.tensor([[last_token]], dtype=torch.int32)
        
    @property
    def current_index_tensor_float16(self):
        """Current index as float16 tensor"""
        index = self.prefill_length + self.num_tokens_generated - 1
        return torch.tensor([index], dtype=torch.float16)
        
    def generate_position_id(self):
        """Generate position IDs tensor for prefill"""
        max_seq_len = self.context_window - 1
        values = torch.arange(max_seq_len, dtype=torch.float16)
        return values
        
    def generate_attention_prefill(self, input_len: int) -> torch.Tensor:
        max_seq_len = self.context_window
        values = torch.zeros(max_seq_len, max_seq_len - 1, dtype=torch.float16)
        
        for j in range(input_len):
            # First row (i=0) - mask this position
            values[0, j] = float('-inf')
            
            # Rows 1 to input_len - causal masking
            for i in range(1, input_len + 1):
                if i > j + 1:
                    values[i, j] = float('-inf')
            
            # Rows beyond input_len - mask all input positions  
            for i in range(input_len + 1, max_seq_len):
                values[i, j] = float('-inf')
        
        # Reshape to match the final form [1, max_seq_len, 1, max_seq_len-1]
        return values.unsqueeze(0).unsqueeze(2)

        
    def generate_attention_mask_ext(self, begin):
        """Generate attention mask for extension phase"""
        max_seq_len = self.context_window
        mask = torch.zeros(1, max_seq_len, 1, 1, dtype=torch.float16)
        mask[0, begin:max_seq_len-1, 0, 0] = float('-inf')
        return mask
        
    def pad(self, token_ids):
        """Pad token IDs to context window size"""
        target_length = self.context_window - 1
        if len(token_ids) < target_length:
            padding_count = target_length - len(token_ids)
            token_ids = token_ids + [0] * padding_count
        return torch.tensor([token_ids], dtype=torch.int32)
        
    def sample_argmax(self, logits):
        """Sample token using argmax"""
        return torch.argmax(logits).item()
        
    def gather_last_dimension(self, tensor):
        """Gather last dimension of tensor at current index"""
        print("self.current_index", self.current_index)
        return tensor[:, :, :, self.current_index:self.current_index+1]
        
    def update_prefill_cache(self, key_cache, value_cache, key_to_cache, value_to_cache):
        """Update caches during prefill - just return the new caches"""
        return key_to_cache, value_to_cache
        
    def update_ext_cache(self, key_cache, value_cache, key_to_cache, value_to_cache):
        """Update caches during extension"""
        # Create index tensors for scatter operation
        batch_size = 1
        
        # For key cache: shape [1, seq_len, layer_size, cache_size]
        # We want to update at position current_index in dim 1
        key_indices = torch.full((1, 1, self.layer_size, self.cache_size), 
                                self.current_index, dtype=torch.int64)
        new_key_cache = key_cache.scatter(1, key_indices, key_to_cache)
        
        # For value cache: shape [1, cache_size, layer_size, seq_len]
        # We want to update at position current_index in dim 3
        value_indices = torch.full((1, self.cache_size, self.layer_size, 1), 
                                  self.current_index, dtype=torch.int64)
        new_value_cache = value_cache.scatter(3, value_indices, value_to_cache)
        
        return new_key_cache, new_value_cache
        
    def prefill_pipeline(self, tensor):
        """Run prefill pipeline"""
        # Get embeddings
        emb_result = self.model_components['emb'](tensor)
        hidden_states = emb_result  # Returns hiddenStates
        
        # Get rotary embeddings
        position_ids = self.generate_position_id()
        cos, sin = self.model_components['rotary_emb'](position_ids)
        
        # Generate attention mask
        attention_mask = self.generate_attention_prefill(self.prefill_length)
        
        # Process through decoders
        for decoder_ind, decoder in enumerate(self.model_components['decoders']):
            key_cache = self.key_caches[decoder_ind]
            value_cache = self.value_caches[decoder_ind]
            
            # Call decoder - returns (hidden_states, key_to_cache, value_to_cache)
            hidden_states, key_to_cache, value_to_cache = decoder(
                hidden_states,
                cos,
                sin,
                attention_mask,
                key_cache,
                value_cache
            )
            
            # Update caches
            new_key_cache, new_value_cache = self.update_prefill_cache(
                key_cache, value_cache, key_to_cache, value_to_cache
            )
            self.key_caches[decoder_ind] = new_key_cache
            self.value_caches[decoder_ind] = new_value_cache
            
        # Get logits from head
        last_emb = self.gather_last_dimension(hidden_states)
        logits = self.model_components['head'](last_emb)
        
        # Sample next token
        predicted_token_id = self.sample_argmax(logits)
        return predicted_token_id
        
    def extension_pipeline(self, tensor):
        """Run extension pipeline"""
        # Get embeddings
        emb_result = self.model_components['emb'](tensor)
        hidden_states = emb_result
        
        # Get rotary embeddings for current position
        cos, sin = self.model_components['rotary_emb'](self.current_index_tensor_float16)
        
        # Generate attention mask
        attention_mask_ext = self.generate_attention_mask_ext(self.current_index)
        
        # Process through decoders
        for decoder_ind, decoder in enumerate(self.model_components['decoders']):
            key_cache = self.key_caches[decoder_ind]
            value_cache = self.value_caches[decoder_ind]
            
            # Call decoder
            hidden_states, key_to_cache, value_to_cache = decoder(
                hidden_states,
                cos,
                sin,
                attention_mask_ext,
                key_cache,
                value_cache
            )
            
            # Update caches
            new_key_cache, new_value_cache = self.update_ext_cache(
                key_cache, value_cache, key_to_cache, value_to_cache
            )
            self.key_caches[decoder_ind] = new_key_cache
            self.value_caches[decoder_ind] = new_value_cache

        logits = self.model_components['head'](hidden_states)
        
        # Sample next token
        predicted_token_id = self.sample_argmax(logits)
        return predicted_token_id
        
    def single_prediction(self):
        """Perform a single prediction"""
        if self.is_in_prefill:
            padded_input_ids = self.pad(self.tokens)
            predicted_token_id = self.prefill_pipeline(padded_input_ids)
            self.is_in_prefill = False
        else:
            predicted_token_id = self.extension_pipeline(self.last_token_tensor)
            
        return predicted_token_id
        
    def append_token(self, predicted_token_id):
        """Append predicted token to tokens list"""
        self.tokens.append(predicted_token_id)
        self.num_tokens_generated += 1
        
    def generate_next_token(self):
        """Main method to generate next token"""
        predicted_token_id = self.single_prediction()
        self.append_token(predicted_token_id)
        return predicted_token_id
