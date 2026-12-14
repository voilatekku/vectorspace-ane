import torch
import numpy as np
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

class MLWeight:
    def __init__(self, compression_type: int, weights: torch.Tensor, 
                 linear_quantization_meta: Optional[MLLinearQuantizationMeta] = None):
        self._compression_type = torch.tensor([compression_type]) if compression_type != 0 else torch.tensor([])
        self._weights = weights  # Store dequantized weights
        self._linear_quantization_meta = linear_quantization_meta
    
    @property
    def compression_type(self) -> torch.Tensor:
        # Enum. case torch.tensor([3]) means quantization has applied. case torch.tensor([]) means no quantization.
        return self._compression_type
    
    @property
    def linear_quantization_meta(self) -> Optional[MLLinearQuantizationMeta]:
        # None if no quantization
        return self._linear_quantization_meta
    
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
    
    def get_module_by_path(self, model, path):
        path = path.replace(".weight", "")
        """Helper function to get module by path, handling numeric indices"""
        if not path:
            return model
        
        current = model
        for part in path.split('.'):
            if part.isdigit():
                # because model is loaded outside with the hook, only 8 layers will be here.
                if not Constants.loadLaterHalf:
                    if int(part) >= model.config.num_hidden_layers:
                        return None
                    else:
                        newPart = part
                else:
                    if int(part) < model.config.num_hidden_layers:
                        return None
                    else:
                        newPart = int(part) - model.config.num_hidden_layers
                current = current[int(newPart)]  # Use indexing for numbers
            else:
                current = getattr(current, part)  # Use attribute access for names

        return current
    
    def obtainFinalStateDict(self):
        state_dict = {}
        for key, ml_weight in self.mlweights.items():
            state_dict[key] = ml_weight.dequantized_weights
        return state_dict
    
    def loadQuantsToModel(self, model):
        for key, ml_weight in self.mlweights.items():
            module_path = key.replace(".weight", "")
            module = self.get_module_by_path(model, module_path)
            if module is None:
                continue
            
            # If quantization metadata exists, register quantization buffers
            if ml_weight.linear_quantization_meta is not None:
                module.register_buffer("_COREML_/weight/compression_type", ml_weight.compression_type)
                meta = ml_weight.linear_quantization_meta
                module.register_buffer("_COREML_/weight/quantization_n_bits", meta.quantization_n_bits)
                module.register_buffer("_COREML_/weight/quantization_scale", meta.quantization_scale)
        
        # Register metadata version on the model
        model.register_buffer("_COREML_/metadata_version", torch.tensor(1))


        
        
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
            return f.get_tensor(key)
        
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
            value = "model." + key
            res[value] = key
        return res
    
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
                
                # Create ML weight with no quantization
                ml_weight = MLWeight(
                    compression_type=0,  # No quantization
                    weights=weights,
                    linear_quantization_meta=None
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
            