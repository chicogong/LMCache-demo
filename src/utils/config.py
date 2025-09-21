from dataclasses import dataclass
from typing import Optional, Literal
from pathlib import Path


@dataclass
class StorageConfig:
    """Storage configuration for different cache layers"""
    gpu_capacity: int = 4 * 1024**3      # 4GB
    cpu_capacity: int = 16 * 1024**3     # 16GB
    disk_capacity: int = 100 * 1024**3   # 100GB

    cache_dir: Path = Path.home() / '.lmcache'

    eviction_policy: Literal['LRU', 'LFU', 'FIFO'] = 'LRU'
    prefetch_enabled: bool = True

    # Compression settings
    compression_enabled: bool = True
    compression_type: Literal['zstd', 'lz4', 'none'] = 'zstd'
    compression_level: int = 3  # 1-9 for zstd

    def __post_init__(self):
        self.cache_dir.mkdir(parents=True, exist_ok=True)


@dataclass
class CacheConfig:
    """Cache configuration"""
    model_name: str = "default"
    max_sequence_length: int = 2048
    num_layers: int = 12
    num_heads: int = 12
    head_dim: int = 64

    # Cache key settings
    use_prompt_hash: bool = True
    cache_ttl: Optional[int] = None  # Time to live in seconds

    # Performance settings
    async_io: bool = True
    num_io_threads: int = 4
    batch_size: int = 8


@dataclass
class LMCacheConfig:
    """Main configuration for LMCache"""
    storage: StorageConfig = StorageConfig()
    cache: CacheConfig = CacheConfig()

    # Monitoring
    enable_metrics: bool = True
    metrics_interval: int = 10  # seconds

    # Debug
    debug: bool = False
    log_level: str = "INFO"