import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import pytest
import time
import tempfile
from pathlib import Path

from src.core.cache_manager import CacheManager, KVCacheEntry
from src.core.compression import CompressionModule, QuantizationCompressor
from src.integration.llm_interface import LMCacheInterface, MockLLMInterface
from src.utils.config import LMCacheConfig, StorageConfig


class TestCacheOperations:
    """Test basic cache operations"""

    def setup_method(self):
        """Setup test environment"""
        self.temp_dir = tempfile.mkdtemp()
        config = LMCacheConfig(
            storage=StorageConfig(
                cache_dir=Path(self.temp_dir),
                gpu_capacity=100 * 1024 * 1024,  # 100MB for testing
                cpu_capacity=200 * 1024 * 1024,  # 200MB
                disk_capacity=500 * 1024 * 1024  # 500MB
            )
        )
        self.cache_manager = CacheManager(config)
        self.model_id = "test_model"

    def teardown_method(self):
        """Clean up after tests"""
        self.cache_manager.clear_all()

    def test_cache_store_and_retrieve(self):
        """Test storing and retrieving from cache"""
        prompt = "Hello, world!"
        key_states = torch.randn(12, 12, 100, 64)
        value_states = torch.randn(12, 12, 100, 64)

        # Store in cache
        success = self.cache_manager.put(prompt, self.model_id, key_states, value_states)
        assert success, "Failed to store in cache"

        # Retrieve from cache
        entry = self.cache_manager.get(prompt, self.model_id)
        assert entry is not None, "Failed to retrieve from cache"
        assert torch.allclose(entry.key_states, key_states)
        assert torch.allclose(entry.value_states, value_states)

    def test_cache_miss(self):
        """Test cache miss behavior"""
        entry = self.cache_manager.get("non_existent_prompt", self.model_id)
        assert entry is None

    def test_multi_layer_storage(self):
        """Test automatic migration between storage layers"""
        # Fill GPU cache
        prompts = []
        for i in range(5):
            prompt = f"prompt_{i}"
            prompts.append(prompt)
            key_states = torch.randn(12, 12, 100, 64)
            value_states = torch.randn(12, 12, 100, 64)
            self.cache_manager.put(prompt, self.model_id, key_states, value_states)

        stats = self.cache_manager.get_stats()
        print(f"\nStorage distribution:")
        print(f"  GPU entries: {stats['gpu_entries']}")
        print(f"  CPU entries: {stats['cpu_entries']}")
        print(f"  Disk entries: {stats['disk_entries']}")

        # Verify all prompts are still accessible
        for prompt in prompts:
            entry = self.cache_manager.get(prompt, self.model_id)
            assert entry is not None, f"Lost cache for {prompt}"

    def test_cache_eviction(self):
        """Test LRU eviction policy"""
        config = LMCacheConfig(
            storage=StorageConfig(
                cache_dir=Path(self.temp_dir),
                gpu_capacity=50 * 1024 * 1024,  # Small GPU cache
                eviction_policy='LRU'
            )
        )
        cache = CacheManager(config)

        # Add entries until eviction occurs
        for i in range(10):
            prompt = f"eviction_test_{i}"
            key_states = torch.randn(12, 12, 100, 64)
            value_states = torch.randn(12, 12, 100, 64)
            cache.put(prompt, self.model_id, key_states, value_states)

        stats = cache.get_stats()
        assert stats['evictions'] > 0, "No evictions occurred"
        print(f"\nEviction stats: {stats['evictions']} evictions")


class TestCompression:
    """Test compression functionality"""

    def test_zstd_compression(self):
        """Test ZSTD compression and decompression"""
        compressor = CompressionModule(compression_type='zstd', level=3)

        # Create test tensor
        original = torch.randn(12, 12, 512, 64)

        # Compress
        compressed, metadata = compressor.compress_tensor(original)

        # Check compression ratio
        assert metadata['compression_ratio'] > 1.0, "No compression achieved"
        print(f"\nZSTD Compression ratio: {metadata['compression_ratio']:.2f}x")

        # Decompress
        decompressed = compressor.decompress_tensor(compressed, metadata)

        # Verify data integrity
        assert torch.allclose(original, decompressed, rtol=1e-5)

    def test_lz4_compression(self):
        """Test LZ4 compression"""
        compressor = CompressionModule(compression_type='lz4', level=1)

        original = torch.randn(12, 12, 256, 64)
        compressed, metadata = compressor.compress_tensor(original)

        print(f"\nLZ4 Compression ratio: {metadata['compression_ratio']:.2f}x")

        decompressed = compressor.decompress_tensor(compressed, metadata)
        assert torch.allclose(original, decompressed, rtol=1e-5)

    def test_kv_cache_compression(self):
        """Test compressing KV cache pair"""
        compressor = CompressionModule(compression_type='zstd')

        key_states = torch.randn(12, 12, 512, 64)
        value_states = torch.randn(12, 12, 512, 64)

        # Compress KV cache
        key_comp, val_comp, metadata = compressor.compress_kv_cache(key_states, value_states)

        print(f"\nKV Cache compression:")
        print(f"  Original size: {metadata['total_original_size']/1024/1024:.2f} MB")
        print(f"  Compressed size: {metadata['total_compressed_size']/1024/1024:.2f} MB")
        print(f"  Ratio: {metadata['overall_compression_ratio']:.2f}x")

        # Decompress
        key_decomp, val_decomp = compressor.decompress_kv_cache(key_comp, val_comp, metadata)

        assert torch.allclose(key_states, key_decomp, rtol=1e-5)
        assert torch.allclose(value_states, val_decomp, rtol=1e-5)

    def test_quantization(self):
        """Test quantization compression"""
        quantizer = QuantizationCompressor(bits=8)

        original = torch.randn(12, 12, 256, 64)
        quantized, params = quantizer.quantize_tensor(original)

        # Check size reduction
        original_size = original.element_size() * original.nelement()
        quantized_size = quantized.element_size() * quantized.nelement()
        compression_ratio = original_size / quantized_size

        print(f"\nQuantization (8-bit):")
        print(f"  Compression ratio: {compression_ratio:.2f}x")

        # Dequantize
        dequantized = quantizer.dequantize_tensor(quantized, params)

        # Check reconstruction error
        mse = torch.mean((original - dequantized) ** 2)
        print(f"  Reconstruction MSE: {mse:.6f}")
        assert mse < 0.01, "Quantization error too large"


class TestLMCacheInterface:
    """Test the main LMCache interface"""

    def setup_method(self):
        """Setup test environment"""
        self.temp_dir = tempfile.mkdtemp()
        config = LMCacheConfig(
            storage=StorageConfig(cache_dir=Path(self.temp_dir))
        )
        self.lmcache = LMCacheInterface(config)
        self.mock_llm = MockLLMInterface()
        self.model_id = "mock_model"

    def test_get_or_compute(self):
        """Test get_or_compute functionality"""
        prompt = "Test prompt for caching"

        # First call - should compute
        def compute_fn(p):
            return self.mock_llm.compute_kv_for_prompt(p)

        start = time.time()
        key1, val1 = self.lmcache.get_or_compute(prompt, self.model_id, compute_fn)
        compute_time = time.time() - start

        # Second call - should use cache
        start = time.time()
        key2, val2 = self.lmcache.get_or_compute(prompt, self.model_id, compute_fn)
        cache_time = time.time() - start

        print(f"\nGet or compute:")
        print(f"  Compute time: {compute_time*1000:.2f}ms")
        print(f"  Cache time: {cache_time*1000:.2f}ms")
        print(f"  Speedup: {compute_time/cache_time:.2f}x")

        assert torch.allclose(key1, key2)
        assert torch.allclose(val1, val2)
        assert cache_time < compute_time

    def test_cache_blend(self):
        """Test blending multiple KV caches"""
        # Create multiple KV caches
        kv_caches = []
        for i in range(3):
            key_states = torch.randn(12, 12, 256, 64)
            value_states = torch.randn(12, 12, 256, 64)
            kv_caches.append((key_states, value_states))

        # Blend with equal weights
        blended_key, blended_val = self.lmcache.blend_kv_caches(kv_caches)

        # Verify shape
        assert blended_key.shape == kv_caches[0][0].shape
        assert blended_val.shape == kv_caches[0][1].shape

        # Test with custom weights
        weights = [0.5, 0.3, 0.2]
        blended_key2, blended_val2 = self.lmcache.blend_kv_caches(kv_caches, weights)

        # Verify weighted sum
        expected_key = sum(k * w for (k, _), w in zip(kv_caches, weights))
        assert torch.allclose(blended_key2, expected_key)

    def test_prefetch(self):
        """Test prefetching functionality"""
        prompts = [f"prefetch_test_{i}" for i in range(5)]

        # Store all prompts
        for prompt in prompts:
            key_states = torch.randn(12, 12, 256, 64)
            value_states = torch.randn(12, 12, 256, 64)
            self.lmcache.store_kv_cache(prompt, self.model_id, key_states, value_states)

        # Force some to disk (by filling cache)
        for i in range(20):
            dummy_prompt = f"dummy_{i}"
            key_states = torch.randn(12, 12, 256, 64)
            value_states = torch.randn(12, 12, 256, 64)
            self.lmcache.store_kv_cache(dummy_prompt, self.model_id, key_states, value_states)

        # Prefetch original prompts
        self.lmcache.prefetch(prompts, self.model_id)

        # Check that they're accessible
        for prompt in prompts:
            cached = self.lmcache.get_cached_kv(prompt, self.model_id)
            assert cached is not None, f"Failed to prefetch {prompt}"

    def test_statistics(self):
        """Test statistics collection"""
        # Generate some cache activity
        for i in range(10):
            prompt = f"stats_test_{i}"
            key_states = torch.randn(12, 12, 128, 64)
            value_states = torch.randn(12, 12, 128, 64)
            self.lmcache.store_kv_cache(prompt, self.model_id, key_states, value_states)

        # Access some entries
        for i in range(5):
            self.lmcache.get_cached_kv(f"stats_test_{i}", self.model_id)

        # Get statistics
        stats = self.lmcache.get_statistics()

        print("\nCache Statistics:")
        print(f"  Hit rate: {stats['hit_rate']:.2%}")
        print(f"  Total hits: {stats['hits']}")
        print(f"  Total misses: {stats['misses']}")
        print(f"  GPU usage: {stats['gpu_used_mb']:.2f} MB")
        print(f"  CPU usage: {stats['cpu_used_mb']:.2f} MB")

        assert stats['hits'] == 5
        assert stats['hit_rate'] > 0


if __name__ == "__main__":
    # Run tests
    print("Running LMCache Tests on macOS")
    print("=" * 50)

    # Test cache operations
    print("\n1. Testing Cache Operations...")
    test_cache = TestCacheOperations()
    test_cache.setup_method()
    test_cache.test_cache_store_and_retrieve()
    test_cache.test_cache_miss()
    test_cache.test_multi_layer_storage()
    test_cache.test_cache_eviction()
    test_cache.teardown_method()

    # Test compression
    print("\n2. Testing Compression...")
    test_comp = TestCompression()
    test_comp.test_zstd_compression()
    test_comp.test_lz4_compression()
    test_comp.test_kv_cache_compression()
    test_comp.test_quantization()

    # Test interface
    print("\n3. Testing LMCache Interface...")
    test_interface = TestLMCacheInterface()
    test_interface.setup_method()
    test_interface.test_get_or_compute()
    test_interface.test_cache_blend()
    test_interface.test_prefetch()
    test_interface.test_statistics()

    print("\n" + "=" * 50)
    print("All tests passed! ✅")