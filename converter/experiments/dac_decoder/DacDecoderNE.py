# THIRD-PARTY NOTICE (added for the public release): the module structure in
# this file (Snake1d activation, weight-normalised convolutions, ResidualUnit,
# DecoderBlock, Decoder) re-implements the decoder of the Descript Audio Codec,
# ``dac/model/dac.py`` and ``dac/nn/layers.py``
# (https://github.com/descriptinc/descript-audio-codec, MIT License,
# Copyright (c) 2023-present, Descript), re-expressed with 4-D tensors,
# chunked convolutions and custom slicing ops for Core ML / the Neural Engine.
# The weight loader copies parameters from an original DAC ``Decoder``.

import torch
import torch.nn as nn
from torch.nn.utils import weight_norm
import math

class Snake1dNE(nn.Module):
    def __init__(self, channels, list_input=False):
        super().__init__()
        self.alpha = nn.Parameter(torch.rand(1, channels, 1, 1))
        self.list_input = list_input
    
    def _snake_transform(self, x):
        # sinSquared = torch.sin(self.alpha * x).pow(2)
        sinSquared = 0.5 * (1.0 - torch.cos(2.0 * self.alpha * x))
        return x + (self.alpha + 1e-9).reciprocal() * sinSquared
        
    def forward(self, x):
        if self.list_input:
            return [self._snake_transform(chunk) for chunk in x]
        else:
            return self._snake_transform(x)
        
def WNConv(*args, **kwargs):
    return weight_norm(nn.Conv2d(*args, **kwargs))

class ResidualUnitNE(nn.Module):
    def __init__(self, dim, dilation):
        super().__init__()
        pad = ((7 - 1) * dilation) // 2
        self.block = nn.Sequential(
            Snake1dNE(dim),
            WNConv(dim, dim, kernel_size=(1, 7), dilation=(1, dilation), padding=(0, pad)),
            Snake1dNE(dim),
            WNConv(dim, dim, kernel_size=(1, 1)),
        )
        
    def forward(self, x):
        y = self.block(x)
        return x + y
    

class ChunkProcessorBase(nn.Module):
    """Base class for models that process chunked sequences with overlap."""
    
    def __init__(self, overlap):
        super().__init__()
        self.overlap = overlap
    
    def process_chunk(self, chunk):
        """Override this method to define chunk processing logic."""
        raise NotImplementedError
    
    def get_valid_output_slice(self, chunk_output, chunk_idx, num_chunks, 
                              chunk_size, has_left_overlap, output_scale=1):
        """Calculate the valid slice of output for a given chunk position."""
        if chunk_idx == 0:
            # First chunk: keep from beginning
            start = 0
            end = chunk_size * output_scale
        elif chunk_idx == num_chunks - 1:
            # Last chunk: keep until end
            start = self.overlap * output_scale if has_left_overlap else 0
            end = chunk_output.size(-1)
        else:
            # Middle chunks: keep the middle part
            start = self.overlap * output_scale
            end = start + chunk_size * output_scale
        
        return torch.tensor([start], dtype=torch.int32), torch.tensor([end], dtype=torch.int32)
    
    def forward(self, x):
        chunks = x
        outputs = []
        
        for i, chunk in enumerate(chunks):
            # Determine overlap needs
            needs_left_overlap = i > 0
            needs_right_overlap = i < len(chunks) - 1
            
            # Build chunk with overlaps
            chunk_parts = []
            
            # Add left overlap
            if needs_left_overlap:
                prev_chunk = chunks[i-1]
                left_start = torch.tensor([prev_chunk.size(-1) - self.overlap], dtype=torch.int32)
                left_end = torch.tensor([prev_chunk.size(-1)], dtype=torch.int32)
                left_overlap = torch.sliceValue(prev_chunk, left_start, left_end)
                chunk_parts.append(left_overlap)
            
            # Add current chunk
            chunk_parts.append(chunk)
            
            # Add right overlap
            if needs_right_overlap:
                next_chunk = chunks[i+1]
                right_start = torch.tensor([0], dtype=torch.int32)
                right_end = torch.tensor([min(self.overlap, next_chunk.size(-1))], dtype=torch.int32)
                right_overlap = torch.sliceValue(next_chunk, right_start, right_end)
                chunk_parts.append(right_overlap)
            
            # Concatenate parts
            full_chunk = torch.cat(chunk_parts, dim=-1) if len(chunk_parts) > 1 else chunk_parts[0]
            
            # Process chunk
            chunk_output = self.process_chunk(full_chunk)
            
            # Extract valid portion
            output_scale = getattr(self, 'output_scale', 1)  # For stride-based scaling
            valid_start, valid_end = self.get_valid_output_slice(
                chunk_output, i, len(chunks), chunk.size(-1), 
                needs_left_overlap, output_scale
            )
            valid_output = torch.sliceValue(chunk_output, valid_start, valid_end)
            
            outputs.append(valid_output)
        
        return outputs
    

class ResidualUnitSplitNE(ChunkProcessorBase):
    def __init__(self, dim, dilation, width=23996, chunk_size=12000):
        self.dim = dim
        self.dilation = dilation
        self.kernel_size = 7
        self.pad = ((self.kernel_size - 1) * dilation) // 2
        overlap = ((self.kernel_size - 1) * dilation) // 2
        super().__init__(overlap)
        
        self.width = width
        self.chunk_size = chunk_size
        self.block = nn.Sequential(
            Snake1dNE(dim),
            WNConv(dim, dim, kernel_size=(1, self.kernel_size),
                   dilation=(1, dilation), padding=(0, self.pad)),
            Snake1dNE(dim),
            WNConv(dim, dim, kernel_size=(1, 1)),
        )
    
    def process_chunk(self, chunk):
        return self.block(chunk)
    
    def forward(self, x):
        residuals = x
        outputs = super().forward(x)
        # Apply residual connection
        outputs = [residuals[i] + outputs[i] for i in range(len(residuals))]
        return outputs

    
def calculate_split_sizes(width, chunk_size):
    split_sizes = []
    remaining = width
    while remaining > 0:
        size = min(chunk_size, remaining)
        split_sizes.append(size)
        remaining -= size
    return split_sizes

class ConvTransposeSplitNE(ChunkProcessorBase):
    def __init__(self, input_dim, output_dim, stride, seq_len=24000, chunk_size=8000, list_input=True):
        self.kernel_size_1 = 2 * stride
        self.stride = stride
        overlap = (self.kernel_size_1 - 1) // stride
        super().__init__(overlap)
        
        self.conv_transpose = weight_norm(nn.ConvTranspose2d(
            input_dim,
            output_dim,
            kernel_size=(1, self.kernel_size_1),
            stride=(1, stride),
            padding=(0, math.ceil(stride / 2))
        ))
        self.chunk_size = chunk_size
        self.seq_len = seq_len
        self.list_input = list_input
        self.output_scale = stride  # Used for valid output calculation
        
        if list_input == False:
            self.split_sizes = calculate_split_sizes(seq_len, chunk_size)
    
    def process_chunk(self, chunk):
        return self.conv_transpose(chunk)
    
    def forward(self, x):
        if not self.list_input:
            x = torch.split(x, self.split_sizes, dim=-1)
        return super().forward(x)


    
class ConvTransposeOddNE(ChunkProcessorBase):
    def __init__(self, input_dim, output_dim, stride, seq_len=3200, chunk_size=800, split_input=True, concat_output=True, **kwargs):
        # For this upsampling approach, we need overlap of 1 in input space
        # (which becomes stride in upsampled space due to zero interleaving)
        super().__init__(overlap=1)
        
        self.stride = stride
        self.input_dim = input_dim
        self.chunk_size = chunk_size
        self.seq_len = seq_len
        
        if stride != 8:
            self.conv_transpose = weight_norm(nn.ConvTranspose2d(
                input_dim,
                output_dim,
                kernel_size=(1, 2 * stride),
                stride=(1, 1),
            ))
        else:
            self.conv_transpose = SplitConvTranspose2d(
                input_dim,
                output_dim,
                kernel_size=2 * stride,
            )
        
        self.pad = math.ceil(self.stride / 2)
        self.output_scale = stride  # Output is stride times larger
        
        # Pre-split the input
        self.split_sizes = self._calculate_split_sizes(seq_len, chunk_size)
        self.split_input = split_input
        self.concat_output = concat_output
    
    def _calculate_split_sizes(self, total_len, chunk_size):
        """Calculate sizes for splitting the input sequence."""
        n_chunks = math.ceil(total_len / chunk_size)
        sizes = [chunk_size] * (n_chunks - 1)
        remaining = total_len - (n_chunks - 1) * chunk_size
        if remaining > 0:
            sizes.append(remaining)
        return sizes
    
    def _upsample_chunk(self, chunk):
        """Upsample chunk by interleaving with zeros."""
        batch_size, channels, height, chunk_len = chunk.shape
        
        # Create tensors list with zeros
        tensors = [chunk]
        zero_tensor = torch.zeros(batch_size, channels, height, chunk_len, 
                                 device=chunk.device, dtype=chunk.dtype)
        for _ in range(self.stride - 1):
            tensors.append(zero_tensor)
        
        # Stack and reshape to interleave
        stacked = torch.stack(tensors, dim=-1)
        new_width = chunk_len * self.stride
        upsampled = stacked.view(batch_size, channels, height, new_width)
        
        # Trim the last stride-1 positions using sliceValue
        trim_start = torch.tensor([0], dtype=torch.int32)
        trim_end = torch.tensor([new_width - (self.stride - 1)], dtype=torch.int32)
        upsampled = torch.sliceValue(upsampled, trim_start, trim_end)
        
        return upsampled
    
    def process_chunk(self, chunk):
        """Process a chunk through upsampling and transposed convolution."""
        # Upsample by interleaving zeros
        upsampled = self._upsample_chunk(chunk)
        
        # Apply transposed convolution
        output = self.conv_transpose(upsampled)
        
        return output
    
    def get_valid_output_slice(self, chunk_output, chunk_idx, num_chunks, 
                              chunk_size, has_left_overlap, output_scale=1):
        """Override to handle padding trimming for this specific convolution."""
        # First get the base valid slice
        start, end = super().get_valid_output_slice(
            chunk_output, chunk_idx, num_chunks, chunk_size, 
            has_left_overlap, output_scale
        )
        
        # Adjust for padding
        if chunk_idx == 0:
            # First chunk: trim left padding
            start = torch.tensor([self.pad], dtype=torch.int32)
        
        if chunk_idx == num_chunks - 1:
            # Last chunk: trim right padding
            end = torch.tensor([chunk_output.size(-1) - self.pad], dtype=torch.int32)
        
        return start, end
    
    def forward(self, x):
        
        if self.split_input:
            chunks = torch.split(x, self.split_sizes, dim=-1)
        else:
            chunks = x
        
        # Process chunks using base class
        outputs = super().forward(chunks)
        
        if self.concat_output:
            outputs = torch.cat(outputs, dim=-1)
        
        return outputs
    

class ConvTransposeNE(nn.Module):
    def __init__(self,input_dim, output_dim, stride, manual_stirde, **kwargs):
        super().__init__()
        self.conv_transpose = WNConvTranspose(
            input_dim, 
            output_dim, 
            kernel_size=(1, 2 * stride), 
            stride=(1, stride), 
            padding=(0, math.ceil(stride / 2))
            )
    def forward(self, x):
        return self.conv_transpose(x)
    

class SplitConvTranspose2d(nn.Module):
    def __init__(self, input_dim, output_dim, kernel_size):
        super().__init__()
        self.k = kernel_size
        self.half_k = kernel_size // 2
        self.output_dim = output_dim
        
        # Create two transposed convolutions with half kernel size
        self.conv_trans1 = nn.ConvTranspose2d(
            input_dim, output_dim,
            kernel_size=(1, self.half_k),
            stride=(1, 1),
            padding=(0, 0),
            bias=False
        )
        self.conv_trans2 = nn.ConvTranspose2d(
            input_dim, output_dim,
            kernel_size=(1, self.half_k),
            stride=(1, 1),
            padding=(0, 0),
            bias=False
        )
        self.bias = nn.Parameter(torch.zeros(output_dim))
    
    def forward(self, x):
        out1 = self.conv_trans1(x)
        out2 = self.conv_trans2(x)
        _,_,_,w1 = out1.shape
        left = out1[:, :, :, :self.half_k]
        middle = out1[:, :, :, self.half_k:] + out2[:, :, :, :w1-self.half_k]
        right = out2[:, :, :, w1-self.half_k:]
        out = torch.cat([left, middle, right], dim=3)
        out += self.bias.view(1, -1, 1, 1)
        return out
    

def WNConvTranspose(*args, **kwargs):
    return weight_norm(nn.ConvTranspose2d(*args, **kwargs))

class DecoderBlockNE(nn.Module):
    def __init__(self, input_dim, output_dim, stride, seq_len, chunk_size):
        super().__init__()
        self.stride = stride
        if stride == 8:
            self.snake = Snake1dNE(input_dim)
            self.conv_transpose = ConvTransposeOddNE(
                input_dim,
                output_dim,
                stride=stride,
                seq_len=seq_len,
                chunk_size=chunk_size,
                concat_output=False
            )
            self.residualUnits = nn.Sequential(
                ResidualUnitSplitNE(output_dim, dilation=1),
                ResidualUnitSplitNE(output_dim, dilation=3),
                ResidualUnitSplitNE(output_dim, dilation=9),
            )
        elif stride == 5:
            self.snake = Snake1dNE(input_dim, list_input=True)
            self.conv_transpose = ConvTransposeOddNE(
                input_dim,
                output_dim,
                stride=stride,
                seq_len=seq_len,
                chunk_size=chunk_size,
                split_input=False,
                concat_output=False
            )
            self.residualUnits = nn.Sequential(
                ResidualUnitSplitNE(output_dim, dilation=1),
                ResidualUnitSplitNE(output_dim, dilation=3),
                ResidualUnitSplitNE(output_dim, dilation=9),
            )
        elif stride == 4:
            self.snake = Snake1dNE(input_dim, list_input=True)
            self.conv_transpose = ConvTransposeOddNE(
                input_dim,
                output_dim,
                stride=stride,
                seq_len=seq_len,
                chunk_size=chunk_size,
                split_input=False,
                concat_output=False,
            )
            self.residualUnits = nn.Sequential(
                ResidualUnitSplitNE(output_dim, dilation=1, width=seq_len*4, chunk_size=chunk_size*4),
                ResidualUnitSplitNE(output_dim, dilation=3, width=seq_len*4, chunk_size=chunk_size*4),
                ResidualUnitSplitNE(output_dim, dilation=9, width=seq_len*4, chunk_size=chunk_size*4),
            )
        elif stride == 2:
            self.snake = Snake1dNE(input_dim, list_input=True)
            self.conv_transpose = ConvTransposeOddNE(
                input_dim,
                output_dim,
                stride=stride,
                seq_len=seq_len,
                chunk_size=chunk_size,
                split_input=False,
                concat_output=False
            )
            self.residualUnits = nn.Sequential(
                ResidualUnitSplitNE(output_dim, dilation=1, width=seq_len*2, chunk_size=chunk_size*2),
                ResidualUnitSplitNE(output_dim, dilation=3, width=seq_len*2, chunk_size=chunk_size*2),
                ResidualUnitSplitNE(output_dim, dilation=9, width=seq_len*2, chunk_size=chunk_size*2),
            )
        else:
            raise ValueError(f"Unsupported stride: {stride}")

    def forward(self, x):
        x = self.snake(x)
        x = self.conv_transpose(x)
        x = self.residualUnits(x)
        return x
    


class ConvSplitList(ChunkProcessorBase):
    def __init__(self, input_channel, channels, width=23996, chunk_size=12000):
        super().__init__(overlap=3)  # overlap matches the padding
        self.width = width
        self.chunk_size = chunk_size
        self.conv = weight_norm(nn.Conv2d(input_channel, channels, 
                                         kernel_size=(1, 7), padding=(0, 3)))
    
    def process_chunk(self, chunk):
        return self.conv(chunk)

class TempNE(nn.Module):
    def __init__(
        self,
    ):
        super().__init__()

        layers = [
            WNConv(1024, 1536, kernel_size=(1, 7), padding=(0, 3)),
            DecoderBlockNE(1536, 768, 8, seq_len=2048, chunk_size=32),
            DecoderBlockNE(768, 384, 5, seq_len=16384, chunk_size=256),
            DecoderBlockNE(384, 192, 4, seq_len=81919, chunk_size=1280),
            DecoderBlockNE(192, 96, 2, seq_len=327676, chunk_size=5120),
            Snake1dNE(96, list_input=True),
            ConvSplitList(96, 1, width=319992, chunk_size=10240),
        ]
        self.model = nn.Sequential(*layers)
        self.tanh = nn.Tanh()

    def forward(self, x):
        xs = self.model(x)
        xs = [self.tanh(x) for x in xs]
        return xs    

class DecoderNE(nn.Module):
    def __init__(
        self,
        input_channel,
        channels,
        rates,
        convRate,
        d_out: int = 1,
    ):
        super().__init__()

        layers = [WNConv(input_channel, channels, kernel_size=(1, 7), padding=(0, 3))]
        for i, info in enumerate(rates):
            stride = info[0]
            seq_len = info[1]
            chunk_size = info[2]
            input_dim = channels // 2**i
            output_dim = channels // 2 ** (i + 1)
            layers += [DecoderBlockNE(input_dim, output_dim, stride, seq_len=seq_len, chunk_size=chunk_size)]
        layers += [
            Snake1dNE(output_dim, list_input=True),
            ConvSplitList(output_dim, d_out, width=convRate[0], chunk_size=convRate[1]),
        ]
        self.tanh = nn.Tanh()
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        xs = self.model(x)
        xs = [self.tanh(x) for x in xs]
        return xs
    
    
class WeightLoader():
    
    @staticmethod
    def unsqueezeWeights(state_dict):
        for key, value in state_dict.items():
            value: torch.Tensor = value
            if value.dim() == 3:
                value = value.unsqueeze(2)
            state_dict[key] = value
        return state_dict
    
    @staticmethod
    def snake1d(from_module, to):
        """Load weights from Snake1d to Snake1dNE"""
        # Snake1d has alpha with shape (1, channels, 1)
        # Snake1dNE has alpha with shape (1, channels, 1, 1)
        alpha_1d = from_module.alpha.data  # Shape: (1, channels, 1)
        alpha_2d = alpha_1d.unsqueeze(2)   # Shape: (1, channels, 1, 1)
        to.alpha.data = alpha_2d
    
    @staticmethod
    def residualUnit(from_module, to):
        # Load Snake1d weights for the first and third Snake1d modules
        WeightLoader.snake1d(from_module.block[0], to.block[0])
        WeightLoader.snake1d(from_module.block[2], to.block[2])
        
        # Load WNConv1d weights
        ori_state_dict = from_module.state_dict()
        # Remove snake alpha parameters since we handled them separately
        ori_state_dict = {k: v for k, v in ori_state_dict.items() if 'alpha' not in k}
        ori_state_dict = WeightLoader.unsqueezeWeights(ori_state_dict)
        
        # Load the remaining weights
        to_state_dict = to.state_dict()
        for key in ori_state_dict:
            if key in to_state_dict:
                to_state_dict[key] = ori_state_dict[key]
        to.load_state_dict(to_state_dict)

    @staticmethod
    def splitConvTranspose2d(from_model, to_model):
        # For weight_norm modules, the weight is computed as g * (v / ||v||)
        # Access the weight_g and weight_v parameters
        weight_v = from_model.weight_v  # shape: (output_dim, input_dim, kernel_size)
        weight_g = from_model.weight_g  # shape: (output_dim, 1, 1)
        
        # Compute the actual weight
        # Normalize v along dimensions 1 and 2 (input_dim and kernel_size)
        norm_dims = [1, 2]
        v_norm = weight_v.norm(p=2, dim=norm_dims, keepdim=True)
        actual_weight = weight_g * (weight_v / v_norm)
        
        # Split the weight and assign to the two conv transposes
        to_model.conv_trans1.weight.data = actual_weight[:, :, :to_model.half_k].unsqueeze(2)
        to_model.conv_trans2.weight.data = actual_weight[:, :, to_model.half_k:].unsqueeze(2)
        
        # Copy bias
        to_model.bias.data = from_model.bias.data
    
    @staticmethod
    def decoderBlock(from_module, to):
        WeightLoader.snake1d(from_module.block[0], to.snake)
        if to.stride != 8:
            oriConvDict = from_module.block[1].state_dict()
            oriConvDict = WeightLoader.unsqueezeWeights(oriConvDict)
            to.conv_transpose.conv_transpose.load_state_dict(oriConvDict)
        else:
            WeightLoader.splitConvTranspose2d(from_module.block[1], to.conv_transpose.conv_transpose)

        # convT = from_module.block[1]
        # weight_v_1d = convT.weight_v  # Shape: (out, in, kernel)
        # weight_g_1d = convT.weight_g  # Shape: (out, 1, 1)
        # weight_v_2d = weight_v_1d.unsqueeze(2)  # Shape: (out, in, 1, kernel)
        # weight_g_2d = weight_g_1d.unsqueeze(2)  # Shape: (out, 1, 1, 1)
        # to.conv_transpose.conv_transpose.weight_v.data = weight_v_2d
        # to.conv_transpose.conv_transpose.weight_g.data = weight_g_2d
        # to.model[0].bias.data = convT.bias.data

        # Load ResidualUnits
        for i in range(3):
            WeightLoader.residualUnit(from_module.block[2+i], to.residualUnits[i])
    
    @staticmethod
    def decoder(from_module, to):
        # First conv layer
        if hasattr(from_module.model[0], 'weight_g'):
            # Handle weight normalization
            weight_v_1d = from_module.model[0].weight_v  # Shape: (out, in, kernel)
            weight_g_1d = from_module.model[0].weight_g  # Shape: (out, 1, 1)
            # Reshape for 2D conv
            weight_v_2d = weight_v_1d.unsqueeze(2)  # Shape: (out, in, 1, kernel)
            weight_g_2d = weight_g_1d.unsqueeze(2)  # Shape: (out, 1, 1, 1)
            to.model[0].weight_v.data = weight_v_2d
            to.model[0].weight_g.data = weight_g_2d
        else:
            weight_1d = from_module.model[0].weight
            weight_2d = weight_1d.unsqueeze(2)
            to.model[0].conv.weight.data = weight_2d
        if hasattr(from_module.model[0], 'bias') and from_module.model[0].bias is not None:
            to.model[0].bias.data = from_module.model[0].bias.data
        
        # Decoder blocks
        decoder_block_count = 4
        from_idx = 1  # Start after first conv
        to_idx = 1    # Start after first conv
        
        for i in range(decoder_block_count):
            WeightLoader.decoderBlock(from_module.model[from_idx], to.model[to_idx])
            from_idx += 1
            to_idx += 1
        
        # Load Snake1d before final conv
        from_idx += 1  # Now pointing to Snake1d
        to_idx += 1    # Now pointing to Snake1dNE
        WeightLoader.snake1d(from_module.model[from_idx-1], to.model[to_idx-1])
        
        # Load final WNConv1d -> ConvSplitList
        # ConvSplitList contains a conv layer inside
        if hasattr(from_module.model[from_idx], 'weight_g'):
            # Handle weight normalization
            weight_v_1d = from_module.model[from_idx].weight_v  # Shape: (out, in, kernel)
            weight_g_1d = from_module.model[from_idx].weight_g  # Shape: (out, 1, 1)
            # Reshape for 2D conv
            weight_v_2d = weight_v_1d.unsqueeze(2)  # Shape: (out, in, 1, kernel)
            weight_g_2d = weight_g_1d.unsqueeze(2)  # Shape: (out, 1, 1, 1)
            to.model[to_idx].conv.weight_v.data = weight_v_2d
            to.model[to_idx].conv.weight_g.data = weight_g_2d
        else:
            weight_1d = from_module.model[from_idx].weight
            weight_2d = weight_1d.unsqueeze(2)
            to.model[to_idx].conv.weight.data = weight_2d
        if hasattr(from_module.model[from_idx], 'bias') and from_module.model[from_idx].bias is not None:
            to.model[to_idx].conv.bias.data = from_module.model[from_idx].bias.data