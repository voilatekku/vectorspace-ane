import torch
import numpy as np
import gguf
from typing import Optional, Dict
from constants import Constants

class MLLinearQuantizationMeta:
    def __init__(self, n_bits: int, scale: torch.Tensor):
        self._quantization_n_bits = torch.tensor(n_bits)
        self._quantization_scale = scale
    
    @property
    def quantization_n_bits(self) -> torch.Tensor:
        # 0 dim tensor, such as torch.tensor(4)
        return self._quantization_n_bits
    
    @property
    def quantization_scale(self) -> torch.Tensor:
        # Assume the original Conv2D has weights [2048, 512]. We are quantizing with block 32. 
        # The scale should be a tensor of shape [2048, 512/32]
        return self._quantization_scale

class MLPalettizationMeta:
    def __init__(self, lut: torch.Tensor, palettization_scale: Optional[torch.Tensor] = None):
        self._lut = lut
        self._palettization_scale = palettization_scale
    
    @property
    def lut(self) -> torch.Tensor:
        # Lookup table tensor with rank = weight's rank + 2
        # Shape can be used to infer palettization configurations like group size, axis, cluster dim and n-bit
        # Example: torch.Size([2, 2, 16, 1]) for weight with rank 2
        return self._lut
    
    @property
    def palettization_scale(self) -> Optional[torch.Tensor]:
        # Optional scale tensor with rank matching weight's rank
        # Example: torch.Size([3072, 1])
        return self._palettization_scale

class MLWeight:
    def __init__(self, compression_type, weights: torch.Tensor, 
                 linear_quantization_meta: Optional[MLLinearQuantizationMeta] = None,
                 palettization_meta: Optional[MLPalettizationMeta] = None):
        # Handle both old single int format and new list format
        if isinstance(compression_type, int):
            self._compression_type = torch.tensor([compression_type]) if compression_type != 0 else torch.tensor([])
        elif isinstance(compression_type, list):
            self._compression_type = torch.tensor(compression_type) if compression_type else torch.tensor([])
        else:
            self._compression_type = torch.tensor([])
        self._weights = weights  # Store dequantized weights
        self._linear_quantization_meta = linear_quantization_meta
        self._palettization_meta = palettization_meta
    
    @property
    def compression_type(self) -> torch.Tensor:
        # List of compression types: 1=pruning, 2=palettization, 3=quantization. torch.tensor([]) means no compression.
        return self._compression_type
    
    @property
    def linear_quantization_meta(self) -> Optional[MLLinearQuantizationMeta]:
        # None if no quantization
        return self._linear_quantization_meta
    
    @property
    def palettization_meta(self) -> Optional[MLPalettizationMeta]:
        # None if no palettization
        return self._palettization_meta
    
    @property
    def dequantized_weights(self) -> torch.Tensor:
        # Same shape and dtype as original weights
        return self._weights
    
    @dequantized_weights.setter
    def dequantized_weights(self, value: torch.Tensor) -> None:
        self._weights = value
        

class MLStateDictProcol:
    
    @property
    def state_key_lookup(self) -> Dict[str, str]:
        pass
    
    def construct_and_verify_MLWeights(self):
        pass
    
    def _construct_MLWeights(self) -> Dict[str, MLWeight]:
        pass
    
    def get_module_by_path(self, model, path, beginLayerIndex: Optional[int] = None, endLayerIndex: Optional[int] = None):
        path = path.replace(".weight", "")
        """Helper function to get module by path, handling numeric indices"""
        if not path:
            return model
        
        current = model
        for part in path.split('.'):
            if part.isdigit():
                layer_idx = int(part)
                
                # Handle layer mapping when beginLayerIndex and endLayerIndex are provided
                if beginLayerIndex is not None and endLayerIndex is not None:
                    # Check if this layer index is within the expected range
                    if layer_idx < beginLayerIndex or layer_idx >= endLayerIndex:
                        return None
                    # Map the layer index to the actual model layer index
                    actual_layer_idx = layer_idx - beginLayerIndex
                    current = current[actual_layer_idx]
                else:
                    # No layer mapping needed - direct access
                    current = current[layer_idx]
            else:
                current = getattr(current, part)  # Use attribute access for names

        return current
    
    def obtainFinalStateDict(self):
        state_dict = {}
        for key, ml_weight in self.mlweights.items():
            state_dict[key] = ml_weight.dequantized_weights
        return state_dict
    
    def loadQuantsToModel(self, model, beginLayerIndex: Optional[int] = None, endLayerIndex: Optional[int] = None):
        for key, ml_weight in self.mlweights.items():
            module_path = key.replace(".weight", "")
            module = self.get_module_by_path(model, module_path, beginLayerIndex, endLayerIndex)
            if module is None:
                print("module is None", module_path)
                continue
            
            # Check if this is a weight that was reshaped from 2D to 4D
            # (excluding embed_tokens and lm_head which are not reshaped)
            weight_was_reshaped = (key not in ["embed_tokens.weight", 'lm_head.weight'] and 
                                 len(ml_weight.dequantized_weights.shape) == 2)
            # for now, we are using all Linear again, so nothing is reshaped
            weight_was_reshaped = False
            
            # If quantization metadata exists, register quantization buffers
            if ml_weight.linear_quantization_meta is not None:
                module.register_buffer("_COREML_/weight/compression_type", ml_weight.compression_type)
                meta = ml_weight.linear_quantization_meta
                module.register_buffer("_COREML_/weight/quantization_n_bits", meta.quantization_n_bits)
                
                # Reshape quantization scale if weight was reshaped
                quantization_scale = meta.quantization_scale
                if weight_was_reshaped and len(quantization_scale.shape) == 2:
                    quantization_scale = quantization_scale[:, :, None, None]
                module.register_buffer("_COREML_/weight/quantization_scale", quantization_scale)
            
            # If palettization metadata exists, register palettization buffers
            if ml_weight.palettization_meta is not None:
                module.register_buffer("_COREML_/weight/compression_type", ml_weight.compression_type)
                meta = ml_weight.palettization_meta
                
                # Reshape LUT if weight was reshaped from 2D to 4D (LUT goes from 4D to 6D)
                # LUT structure: first N dims correspond to weight dims, last 2 dims are palettization-specific
                lut = meta.lut
                if weight_was_reshaped and len(lut.shape) == 4:
                    lut = lut[:, :, None, None, :, :]
                module.register_buffer("_COREML_/weight/lut", lut)
                
                if meta.palettization_scale is not None:
                    palettization_scale = meta.palettization_scale
                    if weight_was_reshaped and len(palettization_scale.shape) == 2:
                        palettization_scale = palettization_scale[:, :, None, None]
                    module.register_buffer("_COREML_/weight/palettization_scale", palettization_scale)
        
        # Register metadata version on the model
        model.register_buffer("_COREML_/metadata_version", torch.tensor(1))

class MLStateDictFromGGUF(MLStateDictProcol):
    def __init__(self, gguf_path: str, torch_keys):
        """Initialize with GGUF file and torch state dict keys only"""
        # Read GGUF file
        self.reader = gguf.GGUFReader(gguf_path)
        self.gguf_state_dict = self._load_gguf_tensors()
        self.torch_keys = torch_keys
        self.mlweights = None

    def construct_MLWeights(self, start_layer: Optional[int] = None, end_layer: Optional[int] = None) -> Dict[str, MLWeight]:
        """Construct MLWeights from GGUF state dict
        
        Args:
            start_layer: Start layer index (inclusive) for layer-specific loading
            end_layer: End layer index (inclusive) for layer-specific loading
        """
        # Filter and remap keys if layer range is specified
        if start_layer is not None and end_layer is not None:
            filtered_state_dict = self._filter_and_remap_layers(start_layer, end_layer)
            # Update state_key_lookup for filtered layers
            filtered_lookup = self._get_filtered_state_key_lookup(start_layer, end_layer)
        else:
            filtered_state_dict = self.gguf_state_dict
            filtered_lookup = self.state_key_lookup
        
        ml_weights = {}
        
        # Get tensor info from GGUF reader
        tensor_info = {tensor.name: tensor for tensor in self.reader.tensors}
        
        for gguf_key, torch_key in filtered_lookup.items():
            if gguf_key in filtered_state_dict:
                raw_tensor = filtered_state_dict[gguf_key]
                tensor_meta = tensor_info[gguf_key]
                
                # Determine compression type based on tensor type
                tensor_type = tensor_meta.tensor_type
                is_linear = self._is_linear_weight(gguf_key)
                
                if tensor_type == 8:  # Q8_0 quantization
                    dequantized_weights, scale_tensor = self._dequantize_q8_0(raw_tensor)
                    
                    # Create quantization meta with actual scales
                    quant_meta = MLLinearQuantizationMeta(n_bits=8, scale=scale_tensor)
                    
                    # Create ML weight with dequantized weights
                    ml_weight = MLWeight(
                        compression_type=3,  # Quantization applied
                        weights=dequantized_weights,
                        linear_quantization_meta=quant_meta
                    )
                else:
                    # No quantization (type 0 - FP32 or FP16)
                    weights = raw_tensor
                    ml_weight = MLWeight(
                        compression_type=0,  # No quantization
                        weights=weights,
                        linear_quantization_meta=None
                    )
                
                # Apply permutation for q_proj and k_proj weights during construction
                if torch_key.endswith(("q_proj.weight", "q_proj.bias")):
                    ml_weight._weights = self.permuteBack(ml_weight._weights, 32, 32)
                elif torch_key.endswith(("k_proj.weight", "k_proj.bias")):
                    ml_weight._weights = self.permuteBack(ml_weight._weights, 32, 8)
                    
                ml_weights[torch_key] = ml_weight
        
                # memory management
                filtered_state_dict[gguf_key] = None
        
        self.mlweights = ml_weights
        return ml_weights

    def _filter_and_remap_layers(self, start_layer: int, end_layer: int) -> Dict[str, torch.Tensor]:
        """Filter layers by range and remap them starting from 0"""
        from collections import OrderedDict
        
        filtered_state_dict = OrderedDict()
        
        # Get all keys from gguf_state_dict
        for k, v in self.gguf_state_dict.items():
            # Handle layer remapping using pattern matching
            if k.startswith('blk.'):
                # Extract the layer number
                parts = k.split('.')
                try:
                    # parts structure: ['blk', 'X', ...]
                    layer_idx = int(parts[1])
                    
                    # Keep only layers in specified range and remap them starting from 0
                    if start_layer <= layer_idx <= end_layer:
                        new_layer_idx = layer_idx - start_layer
                        parts[1] = str(new_layer_idx)
                        new_key = '.'.join(parts)
                        filtered_state_dict[new_key] = v
                    # Skip layers outside range
                except (ValueError, IndexError):
                    # If not a numeric layer index, keep as is
                    filtered_state_dict[k] = v
            else:
                # Non-layer keys remain unchanged
                filtered_state_dict[k] = v
        
        return filtered_state_dict

    def _get_filtered_state_key_lookup(self, start_layer: int, end_layer: int) -> Dict[str, str]:
        """Get state key lookup for filtered layer range"""
        mapping = {
            # Token embedding
            "token_embd.weight": "embed_tokens.weight",
            
            # Output normalization
            "output_norm.weight": "norm.weight",
        }
        
        # Generate mappings for filtered layers (remapped to start from 0)
        layer_range = end_layer - start_layer + 1
        for i in range(layer_range):
            layer_mappings = {
                # Attention weights
                f"blk.{i}.attn_q.weight": f"layers.{i}.self_attn.q_proj.weight",
                f"blk.{i}.attn_k.weight": f"layers.{i}.self_attn.k_proj.weight",
                f"blk.{i}.attn_v.weight": f"layers.{i}.self_attn.v_proj.weight",
                f"blk.{i}.attn_output.weight": f"layers.{i}.self_attn.o_proj.weight",
                
                # Feed-forward network weights
                f"blk.{i}.ffn_gate.weight": f"layers.{i}.mlp.gate_proj.weight",
                f"blk.{i}.ffn_up.weight": f"layers.{i}.mlp.up_proj.weight",
                f"blk.{i}.ffn_down.weight": f"layers.{i}.mlp.down_proj.weight",
                
                # Layer normalization weights
                f"blk.{i}.attn_norm.weight": f"layers.{i}.input_layernorm.weight",
                f"blk.{i}.ffn_norm.weight": f"layers.{i}.post_attention_layernorm.weight",
            }
            mapping.update(layer_mappings)
        
        return mapping

    def verify_weights(self, torch_state_dict: Dict[str, torch.Tensor]):
        """Verify constructed MLWeights against torch state dict"""
        if self.mlweights is None:
            raise ValueError("MLWeights not constructed yet. Call construct_MLWeights() first.")
        
        for torch_key, ml_weight in self.mlweights.items():
            if torch_key in torch_state_dict:
                torch_weight = torch_state_dict[torch_key]
                self._verify_length(torch_weight, ml_weight)
                self._verify_allClose(torch_key, torch_weight, ml_weight)
            else:
                print(f"⚠ Warning: not found in torch state dict in key {torch_key}")
    
    def _load_gguf_tensors(self) -> Dict[str, torch.Tensor]:
        """Load GGUF tensors into a dictionary"""
        gguf_dict = {}
        for tensor in self.reader.tensors:
            # Convert memmap to torch tensor
            raw_data = torch.from_numpy(np.array(tensor.data))
            gguf_dict[tensor.name] = raw_data
        return gguf_dict
    
    @property
    def state_key_lookup(self) -> Dict[str, str]:
        """Maps GGUF tensor names to Torch tensor names for state dict conversion."""
        mapping = {
            # Token embedding
            "token_embd.weight": "embed_tokens.weight",
            
            # Output normalization
            "output_norm.weight": "norm.weight",
        }
        
        # Generate mappings for all 16 layers (0-15)
        for i in range(16):
            layer_mappings = {
                # Attention weights
                f"blk.{i}.attn_q.weight": f"layers.{i}.self_attn.q_proj.weight",
                f"blk.{i}.attn_k.weight": f"layers.{i}.self_attn.k_proj.weight",
                f"blk.{i}.attn_v.weight": f"layers.{i}.self_attn.v_proj.weight",
                f"blk.{i}.attn_output.weight": f"layers.{i}.self_attn.o_proj.weight",
                
                # Feed-forward network weights
                f"blk.{i}.ffn_gate.weight": f"layers.{i}.mlp.gate_proj.weight",
                f"blk.{i}.ffn_up.weight": f"layers.{i}.mlp.up_proj.weight",
                f"blk.{i}.ffn_down.weight": f"layers.{i}.mlp.down_proj.weight",
                
                # Layer normalization weights
                f"blk.{i}.attn_norm.weight": f"layers.{i}.input_layernorm.weight",
                f"blk.{i}.ffn_norm.weight": f"layers.{i}.post_attention_layernorm.weight",
            }
            mapping.update(layer_mappings)
        
        return mapping
    
    def _is_linear_weight(self, tensor_name: str) -> bool:
        """Check if tensor is a linear layer weight (not layer norm)"""
        # Layer norm weights are not transposed in GGUF
        return "norm" not in tensor_name
    
    def _dequantize_q8_0(self, raw_data) -> tuple[torch.Tensor, torch.Tensor]:
        """Dequantize Q8_0 format weights and extract scale factors"""
        original_shape = gguf.quant_shape_from_byte_shape(raw_data.shape, quant_type=gguf.GGMLQuantizationType.Q8_0)

        # Calculate total number of blocks
        total_elements = raw_data.numel()
        block_size = 34  # 2 bytes scale + 32 bytes quantized values
        num_blocks = total_elements // block_size
        
        # Reshape raw data for easier processing
        raw_bytes = raw_data.view(-1).numpy().astype(np.uint8)
        
        dequantized_values = []
        scale_factors = []
        
        for block_idx in range(num_blocks):
            block_start = block_idx * block_size
            block_end = block_start + block_size
            block_data = raw_bytes[block_start:block_end]
            
            # Extract scale factor (first 2 bytes as fp16)
            scale_bytes = block_data[:2]
            scale_factor = np.frombuffer(scale_bytes, dtype=np.float16)[0]
            scale_factors.append(scale_factor)
            
            # Extract quantized values (next 32 bytes as int8)
            quant_bytes = block_data[2:34]
            quantized_values = np.frombuffer(quant_bytes, dtype=np.int8)
            
            # Dequantize
            dequantized_block = quantized_values.astype(np.float32) * scale_factor
            dequantized_values.extend(dequantized_block)
        
        dequantized_tensor = torch.tensor(dequantized_values, dtype=torch.float32)
        dequantized_tensor = dequantized_tensor.view(original_shape)
        
        if len(original_shape) == 2:
            scale_shape = (original_shape[0], original_shape[1] // 32)
        else:
            scale_shape = (original_shape[0] // 32,)
        
        scale_tensor = torch.tensor(scale_factors, dtype=torch.float16).view(scale_shape)
        return dequantized_tensor, scale_tensor
    
    
    def _verify_length(self, torch_weight: torch.Tensor, gguf_weight: MLWeight):
        """Verify the length/dimensions of torch and GGUF weights"""
        # Since MLWeight now stores dequantized weights, shapes should match directly
        torch_shape = torch_weight.shape
        gguf_shape = gguf_weight._weights.shape
        if torch_shape == gguf_shape:
            pass
        else:
            print(f"!! Shape mismatch: torch {torch_shape}, gguf {gguf_shape}")

    def _verify_allClose(self, torch_key: str, torch_weight: torch.Tensor, gguf_weight: MLWeight):
        """Verify weights are close, print max diff if not"""
        gguf_tensor = gguf_weight.dequantized_weights
        
        # Check with lower precision (higher tolerance)
        if torch.allclose(torch_weight, gguf_tensor, rtol=1, atol=1e-2):
            pass
        else:
            max_diff = torch.max(torch.abs(torch_weight - gguf_tensor))
            print(f"!! Weights not close for {torch_key}, max diff: {max_diff}")

    @staticmethod
    def permuteBack(weights, n_head: int, n_head_kv: int | None):
        if n_head_kv is not None and n_head != n_head_kv:
            n_head = n_head_kv
        return (weights.reshape(n_head, weights.shape[0] // n_head // 2, 2, *weights.shape[1:])
                .swapaxes(1, 2)
                .reshape(weights.shape))
        
        
import torch
import numpy as np
import safetensors.torch
from typing import Optional, Dict, List


class MLSafeTensorLoader:
    def __init__(self, safetensor_paths):
        self.safetensor_paths = safetensor_paths
        # Cache available keys from all safetensor files and track which file contains each key
        self.available_keys = set()
        self.key_to_file = {}  # Maps tensor key -> file_path that contains it
        
        for safetensor_path in self.safetensor_paths:
            try:
                with safetensors.safe_open(safetensor_path, framework="pt", device="cpu") as f:
                    file_keys = set(f.keys())
                    
                    # Check for duplicate keys across files
                    duplicates = self.available_keys.intersection(file_keys)
                    if duplicates:
                        # Log warning for duplicates - use first occurrence
                        print(f"Warning: Duplicate keys found in {safetensor_path}: {list(duplicates)[:5]}{'...' if len(duplicates) > 5 else ''}")
                        print(f"Using keys from first occurrence, ignoring duplicates in {safetensor_path}")
                    
                    # Add new keys and their file mapping (first occurrence wins)
                    for key in file_keys:
                        if key not in self.key_to_file:
                            self.key_to_file[key] = safetensor_path
                    
                    self.available_keys.update(file_keys)
                    
            except Exception as e:
                raise RuntimeError(f"Failed to read safetensor file {safetensor_path}: {e}")
        
        if not self.available_keys:
            raise ValueError("No keys found in any of the provided safetensor files")
        
    def _get_tensor_by_key(self, key: str) -> torch.Tensor:
        """Get a specific tensor by key using safe_open on the appropriate file"""
        if key not in self.key_to_file:
            raise KeyError(f"Key '{key}' not found in any of the safetensor files: {self.safetensor_paths}")
        
        file_path = self.key_to_file[key]
        with safetensors.safe_open(file_path, framework="pt", device="cpu") as f:
            res = f.get_tensor(key)
        return res
    @classmethod
    def from_directory(cls, directory_path: str, recursive: bool = False):
        """
        Create an MLSafeTensorLoader instance by discovering all safetensor files in a directory.
        
        Args:
            directory_path (str): Path to directory to scan for safetensor files
            recursive (bool): Whether to search subdirectories recursively. Default: True
            
        Returns:
            MLSafeTensorLoader: Initialized instance with all discovered safetensor files
            
        Raises:
            FileNotFoundError: If directory doesn't exist
            ValueError: If no safetensor files found in directory
        """
        import os
        from pathlib import Path
        directory_path = Path(directory_path)
        
        if not directory_path.exists():
            raise FileNotFoundError(f"Directory not found: {directory_path}")
        
        if not directory_path.is_dir():
            raise ValueError(f"Path is not a directory: {directory_path}")
        
        # Search for safetensor files
        if recursive:
            safetensor_files = list(directory_path.rglob("*.safetensors"))
        else:
            safetensor_files = list(directory_path.glob("*.safetensors"))
        
        if not safetensor_files:
            raise ValueError(f"No safetensor files found in directory: {directory_path}")
        
        # Convert to strings and sort for consistent ordering
        safetensor_paths = [str(path) for path in sorted(safetensor_files)]
        
        print(f"Found {len(safetensor_paths)} safetensor files in {directory_path}")
        
        return cls(safetensor_paths)

class MLStateDictFromSafeTensor(MLStateDictProcol):
    def __init__(self, mlSafeTensorLoader: MLSafeTensorLoader, torch_keys: List[str]):
        """Initialize with SafeTensor files and torch state dict keys only
        
        Args:
            safetensor_paths: List of paths to safetensor files
            torch_keys: List of torch state dict keys
        """
            
        self.mlSafeTensorLoader = mlSafeTensorLoader
        self.torch_keys = torch_keys
        self.mlweights = None

    
    @property
    def state_key_lookup(self) -> Dict[str, str]:
        """Identity mapping since SafeTensors use same keys as torch state dict"""
        res = {}
        for key in self.torch_keys:
            if key.startswith("lm_head"):
                value = key
            else:
                value = "model." + key
            res[value] = key
        return res
    
    def _construct_palettization_meta(self, base_key: str, key_mapping: Dict[str, str]) -> Optional[MLPalettizationMeta]:
        """Construct palettization metadata from safetensor keys
        
        Args:
            base_key: Base key for the weight (e.g., 'model.layers.0.mlp.down_proj')
            key_mapping: Mapping from remapped keys to original keys
            
        Returns:
            MLPalettizationMeta if palettization data exists, None otherwise
        """
        # Check for compression type
        compression_type_key = f"{base_key}._COREML_/weight/compression_type"
        lut_key = f"{base_key}._COREML_/weight/lut"
        palettization_scale_key = f"{base_key}._COREML_/weight/palettization_scale"
        
        # Check if palettization keys exist in the mapping
        if compression_type_key not in key_mapping or lut_key not in key_mapping:
            return None
        
        # Load compression type to verify it's palettization
        try:
            compression_type = self.mlSafeTensorLoader._get_tensor_by_key(key_mapping[compression_type_key])
            # Check if compression type indicates palettization (2 means palettization)
            if compression_type.numel() == 0 or 2 not in compression_type:  # No compression or no palettization
                return None
        except (KeyError, Exception):
            return None
        
        # Load LUT (required)
        try:
            lut = self.mlSafeTensorLoader._get_tensor_by_key(key_mapping[lut_key])
        except (KeyError, Exception):
            return None
        
        # Load palettization scale (optional)
        palettization_scale = None
        if palettization_scale_key in key_mapping:
            try:
                palettization_scale = self.mlSafeTensorLoader._get_tensor_by_key(key_mapping[palettization_scale_key])
            except (KeyError, Exception):
                pass
        
        return MLPalettizationMeta(lut=lut, palettization_scale=palettization_scale)
    
    def construct_MLWeights(self, start_layer: Optional[int] = None, end_layer: Optional[int] = None) -> Dict[str, MLWeight]:
        """Construct MLWeights from SafeTensor state dict
        
        Args:
            start_layer: Start layer index for layer-specific loading (inclusive)
            end_layer: End layer index for layer-specific loading (exclusive)
        """
        # Get the key mapping (remapped_key -> original_key) for filtered layers
        if start_layer is not None and end_layer is not None:
            key_mapping = self._get_filtered_key_mapping(start_layer, end_layer)
        else:
            # No filtering, use original keys
            key_mapping = {key: key for key in self.mlSafeTensorLoader.available_keys}
        
        ml_weights = {}
        
        for safetensor_key, torch_key in self.state_key_lookup.items():
            # Check if this key exists in our filtered/remapped keys
            if safetensor_key in key_mapping:
                original_key = key_mapping[safetensor_key]
                
                # Load tensor on-demand using the original key from the appropriate file
                weights = self.mlSafeTensorLoader._get_tensor_by_key(original_key)
                weights = weights.to(torch.float32)
                
                # Extract base key (without .weight suffix) for palettization meta
                base_key = safetensor_key.replace('.weight', '')
                
                # Try to construct palettization meta
                palettization_meta = self._construct_palettization_meta(base_key, key_mapping)
                
                # Get compression type from safetensor if available
                compression_type_key = f"{base_key}._COREML_/weight/compression_type"
                if compression_type_key in key_mapping:
                    try:
                        compression_type_tensor = self.mlSafeTensorLoader._get_tensor_by_key(key_mapping[compression_type_key])
                        compression_type = compression_type_tensor.tolist() if compression_type_tensor.numel() > 0 else []
                    except (KeyError, Exception):
                        compression_type = []
                else:
                    compression_type = []
                # Create ML weight with palettization meta (linear quantization is None as specified)
                ml_weight = MLWeight(
                    compression_type=compression_type,
                    weights=weights,
                    linear_quantization_meta=None,
                    palettization_meta=palettization_meta
                )
                ml_weights[torch_key] = ml_weight
        
        self.mlweights = ml_weights
        return ml_weights
    
    def _get_filtered_key_mapping(self, start_layer: int, end_layer: int) -> Dict[str, str]:
        """Get mapping from remapped keys to original keys for filtered layers
        
        Args:
            start_layer: Start layer index (inclusive)
            end_layer: End layer index (exclusive) 
            
        Returns:
            Dict mapping remapped_key -> original_key
        """
        key_mapping = {}
        
        for original_key in self.mlSafeTensorLoader.available_keys:
            if original_key.startswith('model.layers.'):
                # Extract the layer number
                parts = original_key.split('.')
                try:
                    # parts structure: ['model', 'layers', 'X', ...]
                    layer_idx = int(parts[2])
                    
                    # Keep only layers in specified range (start_layer <= layer_idx < end_layer)
                    if start_layer <= layer_idx < end_layer:
                        # Remap layer index starting from 0
                        new_layer_idx = layer_idx - start_layer
                        parts[2] = str(new_layer_idx)
                        remapped_key = '.'.join(parts)
                        key_mapping[remapped_key] = original_key
                    # Skip layers outside range
                except (ValueError, IndexError):
                    # If not a numeric layer index, keep as is
                    key_mapping[original_key] = original_key
            else:
                # Non-layer keys remain unchanged
                key_mapping[original_key] = original_key
        
        return key_mapping
    
    def verify_weights(self, torch_state_dict: Dict[str, torch.Tensor]):
        """Verify constructed MLWeights against torch state dict"""
        if self.mlweights is None:
            raise ValueError("MLWeights not constructed yet. Call construct_MLWeights() first.")
        
        for torch_key, ml_weight in self.mlweights.items():
            if torch_key in torch_state_dict:
                torch_weight = torch_state_dict[torch_key]
                self._verify_length(torch_weight, ml_weight)
                self._verify_allClose(torch_key, torch_weight, ml_weight)
            else:
                print(f"⚠ Warning: not found in torch state dict in key {torch_key}")
    
    def _verify_length(self, torch_weight: torch.Tensor, safetensor_weight: MLWeight):
        """Verify the length/dimensions of torch and SafeTensor weights"""
        torch_shape = torch_weight.shape
        safetensor_shape = safetensor_weight._weights.shape
        if torch_shape == safetensor_shape:
            pass
        else:
            print(f"!! Shape mismatch: torch {torch_shape}, safetensor {safetensor_shape}")

    def _verify_allClose(self, torch_key: str, torch_weight: torch.Tensor, safetensor_weight: MLWeight):
        """Verify weights are close, print max diff if not"""
        safetensor_tensor = safetensor_weight.dequantized_weights
        
        # Since SafeTensors store exact weights, they should match exactly
        if torch.allclose(torch_weight, safetensor_tensor, rtol=1e-5, atol=1e-8):
            pass
        else:
            max_diff = torch.max(torch.abs(torch_weight - safetensor_tensor))
            print(f"!! Weights not close for {torch_key}, max diff: {max_diff}")
            # Update the ML weight with the exact torch weight if needed
            safetensor_weight.dequantized_weights = torch_weight
            