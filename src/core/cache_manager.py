import hashlib
import time
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple, Any
from pathlib import Path
import torch
import numpy as np
from collections import OrderedDict
import threading
import logging

from src.utils.config import LMCacheConfig


logger = logging.getLogger(__name__)


@dataclass
class KVCacheEntry:
    """Single KV cache entry with metadata"""
    key_states: torch.Tensor      # [layers, heads, seq_len, head_dim]
    value_states: torch.Tensor    # [layers, heads, seq_len, head_dim]
    prompt_hash: str
    model_id: str
    timestamp: float = field(default_factory=time.time)
    access_count: int = 0
    size_bytes: int = 0
    compression_type: str = 'none'

    def __post_init__(self):
        if self.size_bytes == 0:
            self.size_bytes = (
                self.key_states.element_size() * self.key_states.nelement() +
                self.value_states.element_size() * self.value_states.nelement()
            )


class CacheManager:
    """Main cache manager coordinating multi-layer storage"""

    def __init__(self, config: LMCacheConfig):
        self.config = config
        self.gpu_cache: OrderedDict[str, KVCacheEntry] = OrderedDict()
        self.cpu_cache: OrderedDict[str, KVCacheEntry] = OrderedDict()
        self.disk_cache: Dict[str, Path] = {}

        self.gpu_used = 0
        self.cpu_used = 0
        self.disk_used = 0

        self.lock = threading.RLock()
        self.stats = {
            'hits': 0,
            'misses': 0,
            'evictions': 0,
            'gpu_to_cpu': 0,
            'cpu_to_disk': 0,
            'disk_to_cpu': 0,
            'cpu_to_gpu': 0
        }

        self._init_storage()

    def _init_storage(self):
        """Initialize storage directories"""
        disk_cache_dir = self.config.storage.cache_dir / 'disk_cache'
        disk_cache_dir.mkdir(parents=True, exist_ok=True)

    def _generate_cache_key(self, prompt: str, model_id: str) -> str:
        """Generate unique cache key from prompt and model"""
        content = f"{model_id}:{prompt}"
        return hashlib.sha256(content.encode()).hexdigest()

    def get(self, prompt: str, model_id: str) -> Optional[KVCacheEntry]:
        """Retrieve KV cache entry from storage layers"""
        cache_key = self._generate_cache_key(prompt, model_id)

        with self.lock:
            # Check GPU cache
            if cache_key in self.gpu_cache:
                entry = self.gpu_cache[cache_key]
                entry.access_count += 1
                entry.timestamp = time.time()
                self.gpu_cache.move_to_end(cache_key)
                self.stats['hits'] += 1
                logger.debug(f"Cache hit in GPU: {cache_key[:8]}")
                return entry

            # Check CPU cache
            if cache_key in self.cpu_cache:
                entry = self.cpu_cache[cache_key]
                entry.access_count += 1
                entry.timestamp = time.time()
                self.stats['hits'] += 1
                logger.debug(f"Cache hit in CPU: {cache_key[:8]}")

                # Promote to GPU if frequently accessed
                if entry.access_count > 3:
                    self._promote_to_gpu(cache_key, entry)

                return entry

            # Check disk cache
            if cache_key in self.disk_cache:
                entry = self._load_from_disk(cache_key)
                if entry:
                    self.stats['hits'] += 1
                    self.stats['disk_to_cpu'] += 1
                    logger.debug(f"Cache hit in disk: {cache_key[:8]}")

                    # Load to CPU cache
                    self._add_to_cpu_cache(cache_key, entry)
                    return entry

            self.stats['misses'] += 1
            logger.debug(f"Cache miss: {cache_key[:8]}")
            return None

    def put(self, prompt: str, model_id: str, key_states: torch.Tensor,
            value_states: torch.Tensor) -> bool:
        """Store KV cache entry"""
        cache_key = self._generate_cache_key(prompt, model_id)

        entry = KVCacheEntry(
            key_states=key_states,
            value_states=value_states,
            prompt_hash=cache_key,
            model_id=model_id
        )

        with self.lock:
            # Try to add to GPU cache first
            if self.gpu_used + entry.size_bytes <= self.config.storage.gpu_capacity:
                self._add_to_gpu_cache(cache_key, entry)
                return True

            # If GPU is full, add to CPU cache
            elif self.cpu_used + entry.size_bytes <= self.config.storage.cpu_capacity:
                self._add_to_cpu_cache(cache_key, entry)
                return True

            # If CPU is full, save to disk
            else:
                self._save_to_disk(cache_key, entry)
                return True

        return False

    def _add_to_gpu_cache(self, key: str, entry: KVCacheEntry):
        """Add entry to GPU cache with eviction if needed"""
        while (self.gpu_used + entry.size_bytes > self.config.storage.gpu_capacity
               and self.gpu_cache):
            self._evict_from_gpu()

        self.gpu_cache[key] = entry
        self.gpu_used += entry.size_bytes
        logger.debug(f"Added to GPU cache: {key[:8]}, size: {entry.size_bytes/1024/1024:.2f}MB")

    def _add_to_cpu_cache(self, key: str, entry: KVCacheEntry):
        """Add entry to CPU cache with eviction if needed"""
        # Move tensors to CPU
        entry.key_states = entry.key_states.cpu()
        entry.value_states = entry.value_states.cpu()

        while (self.cpu_used + entry.size_bytes > self.config.storage.cpu_capacity
               and self.cpu_cache):
            self._evict_from_cpu()

        self.cpu_cache[key] = entry
        self.cpu_used += entry.size_bytes
        logger.debug(f"Added to CPU cache: {key[:8]}, size: {entry.size_bytes/1024/1024:.2f}MB")

    def _evict_from_gpu(self):
        """Evict least recently used entry from GPU"""
        if not self.gpu_cache:
            return

        if self.config.storage.eviction_policy == 'LRU':
            key, entry = self.gpu_cache.popitem(last=False)
        elif self.config.storage.eviction_policy == 'FIFO':
            key, entry = self.gpu_cache.popitem(last=False)
        else:  # LFU
            key = min(self.gpu_cache, key=lambda k: self.gpu_cache[k].access_count)
            entry = self.gpu_cache.pop(key)

        self.gpu_used -= entry.size_bytes
        self.stats['evictions'] += 1
        self.stats['gpu_to_cpu'] += 1

        # Move to CPU cache
        self._add_to_cpu_cache(key, entry)
        logger.debug(f"Evicted from GPU to CPU: {key[:8]}")

    def _evict_from_cpu(self):
        """Evict least recently used entry from CPU"""
        if not self.cpu_cache:
            return

        if self.config.storage.eviction_policy == 'LRU':
            key, entry = self.cpu_cache.popitem(last=False)
        elif self.config.storage.eviction_policy == 'FIFO':
            key, entry = self.cpu_cache.popitem(last=False)
        else:  # LFU
            key = min(self.cpu_cache, key=lambda k: self.cpu_cache[k].access_count)
            entry = self.cpu_cache.pop(key)

        self.cpu_used -= entry.size_bytes
        self.stats['evictions'] += 1
        self.stats['cpu_to_disk'] += 1

        # Save to disk
        self._save_to_disk(key, entry)
        logger.debug(f"Evicted from CPU to disk: {key[:8]}")

    def _promote_to_gpu(self, key: str, entry: KVCacheEntry):
        """Promote frequently accessed entry from CPU to GPU"""
        if key in self.gpu_cache:
            return

        # Move tensors to GPU
        entry.key_states = entry.key_states.cuda() if torch.cuda.is_available() else entry.key_states
        entry.value_states = entry.value_states.cuda() if torch.cuda.is_available() else entry.value_states

        # Remove from CPU cache
        if key in self.cpu_cache:
            del self.cpu_cache[key]
            self.cpu_used -= entry.size_bytes

        # Add to GPU cache
        self._add_to_gpu_cache(key, entry)
        self.stats['cpu_to_gpu'] += 1
        logger.debug(f"Promoted from CPU to GPU: {key[:8]}")

    def _save_to_disk(self, key: str, entry: KVCacheEntry):
        """Save cache entry to disk"""
        disk_path = self.config.storage.cache_dir / 'disk_cache' / f"{key}.pt"

        torch.save({
            'key_states': entry.key_states.cpu(),
            'value_states': entry.value_states.cpu(),
            'metadata': {
                'prompt_hash': entry.prompt_hash,
                'model_id': entry.model_id,
                'timestamp': entry.timestamp,
                'access_count': entry.access_count,
                'size_bytes': entry.size_bytes,
                'compression_type': entry.compression_type
            }
        }, disk_path)

        self.disk_cache[key] = disk_path
        self.disk_used += entry.size_bytes
        logger.debug(f"Saved to disk: {key[:8]}, path: {disk_path}")

    def _load_from_disk(self, key: str) -> Optional[KVCacheEntry]:
        """Load cache entry from disk"""
        if key not in self.disk_cache:
            return None

        disk_path = self.disk_cache[key]
        if not disk_path.exists():
            del self.disk_cache[key]
            return None

        try:
            data = torch.load(disk_path, map_location='cpu')
            entry = KVCacheEntry(
                key_states=data['key_states'],
                value_states=data['value_states'],
                prompt_hash=data['metadata']['prompt_hash'],
                model_id=data['metadata']['model_id'],
                timestamp=data['metadata']['timestamp'],
                access_count=data['metadata']['access_count'],
                size_bytes=data['metadata']['size_bytes'],
                compression_type=data['metadata']['compression_type']
            )
            logger.debug(f"Loaded from disk: {key[:8]}")
            return entry
        except Exception as e:
            logger.error(f"Failed to load from disk: {key[:8]}, error: {e}")
            return None

    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        with self.lock:
            total_hits = self.stats['hits']
            total_misses = self.stats['misses']
            hit_rate = total_hits / (total_hits + total_misses) if (total_hits + total_misses) > 0 else 0

            return {
                **self.stats,
                'hit_rate': hit_rate,
                'gpu_entries': len(self.gpu_cache),
                'cpu_entries': len(self.cpu_cache),
                'disk_entries': len(self.disk_cache),
                'gpu_used_mb': self.gpu_used / 1024 / 1024,
                'cpu_used_mb': self.cpu_used / 1024 / 1024,
                'disk_used_mb': self.disk_used / 1024 / 1024,
            }

    def clear_all(self):
        """Clear all caches"""
        with self.lock:
            self.gpu_cache.clear()
            self.cpu_cache.clear()

            # Remove disk files
            for key, path in self.disk_cache.items():
                if path.exists():
                    path.unlink()
            self.disk_cache.clear()

            self.gpu_used = 0
            self.cpu_used = 0
            self.disk_used = 0

            logger.info("All caches cleared")