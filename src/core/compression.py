import torch
import numpy as np
import zstandard as zstd
import lz4.frame
import pickle
from typing import Optional, Tuple, Union
import logging
from enum import Enum

logger = logging.getLogger(__name__)


class CompressionType(Enum):
    NONE = 'none'
    ZSTD = 'zstd'
    LZ4 = 'lz4'


class CompressionModule:
    """Handle compression and decompression of KV cache tensors"""

    def __init__(self, compression_type: str = 'zstd', level: int = 3):
        self.compression_type = CompressionType(compression_type)
        self.level = level

        # Initialize compressors
        if self.compression_type == CompressionType.ZSTD:
            self.compressor = zstd.ZstdCompressor(level=level)
            self.decompressor = zstd.ZstdDecompressor()
        elif self.compression_type == CompressionType.LZ4:
            self.compression_level = level

    def compress_tensor(self, tensor: torch.Tensor) -> Tuple[bytes, dict]:
        """Compress a single tensor

        Args:
            tensor: Input tensor to compress

        Returns:
            Compressed bytes and metadata dict
        """
        if self.compression_type == CompressionType.NONE:
            return pickle.dumps(tensor), {'compression': 'none'}

        # Convert to numpy for better compression
        np_array = tensor.detach().cpu().numpy()

        # Store metadata
        metadata = {
            'shape': list(tensor.shape),
            'dtype': str(tensor.dtype),
            'compression': self.compression_type.value,
            'original_size': tensor.element_size() * tensor.nelement()
        }

        # Serialize numpy array
        serialized = pickle.dumps(np_array)

        # Compress
        if self.compression_type == CompressionType.ZSTD:
            compressed = self.compressor.compress(serialized)
        elif self.compression_type == CompressionType.LZ4:
            compressed = lz4.frame.compress(
                serialized,
                compression_level=self.compression_level
            )
        else:
            compressed = serialized

        metadata['compressed_size'] = len(compressed)
        metadata['compression_ratio'] = metadata['original_size'] / len(compressed)

        logger.debug(
            f"Compressed tensor: {metadata['original_size']} -> {metadata['compressed_size']} "
            f"(ratio: {metadata['compression_ratio']:.2f}x)"
        )

        return compressed, metadata

    def decompress_tensor(self, compressed: bytes, metadata: dict) -> torch.Tensor:
        """Decompress tensor from bytes

        Args:
            compressed: Compressed bytes
            metadata: Metadata dict with shape, dtype, etc.

        Returns:
            Reconstructed tensor
        """
        compression = CompressionType(metadata.get('compression', 'none'))

        if compression == CompressionType.NONE:
            return pickle.loads(compressed)

        # Decompress
        if compression == CompressionType.ZSTD:
            decompressed = self.decompressor.decompress(compressed)
        elif compression == CompressionType.LZ4:
            decompressed = lz4.frame.decompress(compressed)
        else:
            decompressed = compressed

        # Deserialize numpy array
        np_array = pickle.loads(decompressed)

        # Convert back to tensor
        tensor = torch.from_numpy(np_array)

        # Restore dtype if needed
        if 'dtype' in metadata:
            dtype_str = metadata['dtype']
            if 'float16' in dtype_str:
                tensor = tensor.half()
            elif 'float32' in dtype_str:
                tensor = tensor.float()
            elif 'int8' in dtype_str:
                tensor = tensor.char()

        logger.debug(f"Decompressed tensor: shape={tensor.shape}, dtype={tensor.dtype}")

        return tensor

    def compress_kv_cache(self, key_states: torch.Tensor,
                          value_states: torch.Tensor) -> Tuple[bytes, bytes, dict]:
        """Compress both key and value states

        Args:
            key_states: Key tensor
            value_states: Value tensor

        Returns:
            Compressed key bytes, compressed value bytes, and combined metadata
        """
        key_compressed, key_meta = self.compress_tensor(key_states)
        value_compressed, value_meta = self.compress_tensor(value_states)

        combined_meta = {
            'key_metadata': key_meta,
            'value_metadata': value_meta,
            'total_original_size': key_meta['original_size'] + value_meta['original_size'],
            'total_compressed_size': key_meta['compressed_size'] + value_meta['compressed_size'],
            'overall_compression_ratio': (
                (key_meta['original_size'] + value_meta['original_size']) /
                (key_meta['compressed_size'] + value_meta['compressed_size'])
            )
        }

        logger.info(
            f"KV cache compression: {combined_meta['total_original_size']/1024/1024:.2f}MB -> "
            f"{combined_meta['total_compressed_size']/1024/1024:.2f}MB "
            f"(ratio: {combined_meta['overall_compression_ratio']:.2f}x)"
        )

        return key_compressed, value_compressed, combined_meta

    def decompress_kv_cache(self, key_compressed: bytes, value_compressed: bytes,
                            metadata: dict) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decompress KV cache from compressed bytes

        Args:
            key_compressed: Compressed key bytes
            value_compressed: Compressed value bytes
            metadata: Combined metadata dict

        Returns:
            Decompressed key and value tensors
        """
        key_states = self.decompress_tensor(
            key_compressed,
            metadata['key_metadata']
        )
        value_states = self.decompress_tensor(
            value_compressed,
            metadata['value_metadata']
        )

        return key_states, value_states


class QuantizationCompressor:
    """Advanced compression using quantization techniques"""

    def __init__(self, bits: int = 8):
        self.bits = bits
        self.max_val = 2 ** bits - 1

    def quantize_tensor(self, tensor: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        """Quantize tensor to reduce precision

        Args:
            tensor: Input tensor

        Returns:
            Quantized tensor and quantization parameters
        """
        # Calculate scale and zero point
        min_val = tensor.min()
        max_val = tensor.max()
        scale = (max_val - min_val) / self.max_val
        zero_point = min_val

        # Quantize
        quantized = torch.round((tensor - zero_point) / scale).to(torch.uint8)

        quant_params = {
            'scale': scale.item(),
            'zero_point': zero_point.item(),
            'bits': self.bits,
            'original_dtype': str(tensor.dtype),
            'original_shape': list(tensor.shape)
        }

        return quantized, quant_params

    def dequantize_tensor(self, quantized: torch.Tensor, params: dict) -> torch.Tensor:
        """Dequantize tensor back to original precision

        Args:
            quantized: Quantized tensor
            params: Quantization parameters

        Returns:
            Dequantized tensor
        """
        scale = params['scale']
        zero_point = params['zero_point']

        # Dequantize
        dequantized = quantized.float() * scale + zero_point

        # Restore original dtype
        if 'float16' in params['original_dtype']:
            dequantized = dequantized.half()
        elif 'float32' in params['original_dtype']:
            dequantized = dequantized.float()

        return dequantized