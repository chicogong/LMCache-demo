import torch
from typing import Optional, Tuple, List, Dict, Any
import hashlib
import logging
from abc import ABC, abstractmethod

from src.core.cache_manager import CacheManager
from src.core.compression import CompressionModule
from src.utils.config import LMCacheConfig

logger = logging.getLogger(__name__)


class LLMInterface(ABC):
    """Abstract interface for LLM integration"""

    @abstractmethod
    def extract_kv_cache(self, model_output: Any) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract KV cache from model output"""
        pass

    @abstractmethod
    def inject_kv_cache(self, key_states: torch.Tensor, value_states: torch.Tensor) -> Any:
        """Inject KV cache into model"""
        pass


class LMCacheInterface:
    """Main interface for integrating LMCache with LLMs"""

    def __init__(self, config: Optional[LMCacheConfig] = None):
        self.config = config or LMCacheConfig()
        self.cache_manager = CacheManager(self.config)
        self.compression = CompressionModule(
            compression_type=self.config.storage.compression_type,
            level=self.config.storage.compression_level
        )
        self._init_logging()

    def _init_logging(self):
        """Initialize logging"""
        logging.basicConfig(
            level=self.config.log_level,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )

    def cache_exists(self, prompt: str, model_id: str) -> bool:
        """Check if cache exists for given prompt and model"""
        cache_key = self.cache_manager._generate_cache_key(prompt, model_id)
        return (cache_key in self.cache_manager.gpu_cache or
                cache_key in self.cache_manager.cpu_cache or
                cache_key in self.cache_manager.disk_cache)

    def get_cached_kv(self, prompt: str, model_id: str) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Retrieve cached KV states for a prompt

        Args:
            prompt: Input prompt text
            model_id: Model identifier

        Returns:
            Tuple of (key_states, value_states) if found, None otherwise
        """
        entry = self.cache_manager.get(prompt, model_id)
        if entry:
            logger.info(f"Cache hit for prompt (hash: {entry.prompt_hash[:8]})")
            return entry.key_states, entry.value_states
        logger.info(f"Cache miss for prompt")
        return None

    def store_kv_cache(self, prompt: str, model_id: str,
                       key_states: torch.Tensor, value_states: torch.Tensor) -> bool:
        """Store KV cache for a prompt

        Args:
            prompt: Input prompt text
            model_id: Model identifier
            key_states: Key tensor from attention
            value_states: Value tensor from attention

        Returns:
            True if successfully stored
        """
        success = self.cache_manager.put(prompt, model_id, key_states, value_states)
        if success:
            logger.info(f"Stored KV cache for prompt (model: {model_id})")
        else:
            logger.error(f"Failed to store KV cache for prompt")
        return success

    def get_or_compute(self, prompt: str, model_id: str,
                       compute_fn: callable) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get cached KV or compute if not found

        Args:
            prompt: Input prompt text
            model_id: Model identifier
            compute_fn: Function to compute KV if cache miss

        Returns:
            Tuple of (key_states, value_states)
        """
        # Try to get from cache
        cached = self.get_cached_kv(prompt, model_id)
        if cached is not None:
            return cached

        # Compute if not in cache
        logger.info("Computing KV cache...")
        key_states, value_states = compute_fn(prompt)

        # Store in cache
        self.store_kv_cache(prompt, model_id, key_states, value_states)

        return key_states, value_states

    def blend_kv_caches(self, kv_caches: List[Tuple[torch.Tensor, torch.Tensor]],
                        weights: Optional[List[float]] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Blend multiple KV caches (CacheBlend technique)

        Args:
            kv_caches: List of (key_states, value_states) tuples
            weights: Optional weights for blending

        Returns:
            Blended (key_states, value_states)
        """
        if not kv_caches:
            raise ValueError("No KV caches to blend")

        if weights is None:
            weights = [1.0 / len(kv_caches)] * len(kv_caches)

        if len(weights) != len(kv_caches):
            raise ValueError("Number of weights must match number of KV caches")

        # Initialize with zeros
        blended_keys = torch.zeros_like(kv_caches[0][0])
        blended_values = torch.zeros_like(kv_caches[0][1])

        # Weighted sum
        for (keys, values), weight in zip(kv_caches, weights):
            blended_keys += keys * weight
            blended_values += values * weight

        logger.info(f"Blended {len(kv_caches)} KV caches")
        return blended_keys, blended_values

    def prefetch(self, prompts: List[str], model_id: str):
        """Prefetch KV caches for multiple prompts

        Args:
            prompts: List of prompts to prefetch
            model_id: Model identifier
        """
        for prompt in prompts:
            cache_key = self.cache_manager._generate_cache_key(prompt, model_id)

            # If in disk, promote to CPU
            if cache_key in self.cache_manager.disk_cache:
                entry = self.cache_manager._load_from_disk(cache_key)
                if entry:
                    self.cache_manager._add_to_cpu_cache(cache_key, entry)
                    logger.debug(f"Prefetched from disk to CPU: {cache_key[:8]}")

    def get_statistics(self) -> Dict[str, Any]:
        """Get cache statistics"""
        return self.cache_manager.get_stats()

    def clear_cache(self):
        """Clear all caches"""
        self.cache_manager.clear_all()
        logger.info("All caches cleared")


class MockLLMInterface(LLMInterface):
    """Mock LLM interface for testing"""

    def __init__(self, num_layers: int = 12, num_heads: int = 12,
                 seq_len: int = 512, head_dim: int = 64):
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.seq_len = seq_len
        self.head_dim = head_dim

    def extract_kv_cache(self, model_output: Any) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate mock KV cache"""
        key_states = torch.randn(
            self.num_layers, self.num_heads, self.seq_len, self.head_dim
        )
        value_states = torch.randn(
            self.num_layers, self.num_heads, self.seq_len, self.head_dim
        )
        return key_states, value_states

    def inject_kv_cache(self, key_states: torch.Tensor,
                        value_states: torch.Tensor) -> Dict[str, Any]:
        """Mock injection of KV cache"""
        return {
            'injected': True,
            'key_shape': list(key_states.shape),
            'value_shape': list(value_states.shape)
        }

    def compute_kv_for_prompt(self, prompt: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute mock KV cache for a prompt"""
        # In real implementation, this would run the model
        # Here we just generate random tensors
        torch.manual_seed(hash(prompt) % 2**32)
        return self.extract_kv_cache(None)