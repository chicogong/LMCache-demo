import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import time
import numpy as np
import tempfile
from pathlib import Path
from typing import List, Dict, Any
import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json

from src.core.cache_manager import CacheManager
from src.core.compression import CompressionModule
from src.integration.llm_interface import LMCacheInterface, MockLLMInterface
from src.utils.config import LMCacheConfig, StorageConfig


@dataclass
class BenchmarkResult:
    """Store benchmark results"""
    name: str
    metrics: Dict[str, Any]
    timestamp: float


class LMCacheBenchmark:
    """Performance benchmarking for LMCache"""

    def __init__(self, config: LMCacheConfig = None):
        self.config = config or LMCacheConfig()
        self.lmcache = LMCacheInterface(self.config)
        self.mock_llm = MockLLMInterface()
        self.results = []

    def benchmark_latency(self) -> BenchmarkResult:
        """Test access latency for different storage layers"""
        print("\n📊 Benchmarking Access Latency...")

        latencies = {
            'gpu': [],
            'cpu': [],
            'disk': []
        }

        # Prepare test data
        test_prompts = []
        for i in range(100):
            prompt = f"latency_test_{i}"
            test_prompts.append(prompt)
            key_states = torch.randn(12, 12, 256, 64)
            value_states = torch.randn(12, 12, 256, 64)
            self.lmcache.store_kv_cache(prompt, "test_model", key_states, value_states)

        # Force distribution across layers
        # Fill GPU cache
        for i in range(30):
            dummy = f"gpu_dummy_{i}"
            key_states = torch.randn(12, 12, 512, 64)
            value_states = torch.randn(12, 12, 512, 64)
            self.lmcache.store_kv_cache(dummy, "test_model", key_states, value_states)

        # Measure latencies
        cache_mgr = self.lmcache.cache_manager

        # Test GPU cache latency
        for prompt in test_prompts[:10]:
            cache_key = cache_mgr._generate_cache_key(prompt, "test_model")
            if cache_key in cache_mgr.gpu_cache:
                start = time.perf_counter()
                entry = cache_mgr.gpu_cache[cache_key]
                _ = entry.key_states.sum()  # Force tensor operation
                latencies['gpu'].append((time.perf_counter() - start) * 1000)

        # Test CPU cache latency
        for prompt in test_prompts[10:20]:
            cache_key = cache_mgr._generate_cache_key(prompt, "test_model")
            if cache_key in cache_mgr.cpu_cache:
                start = time.perf_counter()
                entry = cache_mgr.cpu_cache[cache_key]
                _ = entry.key_states.sum()
                latencies['cpu'].append((time.perf_counter() - start) * 1000)

        # Test disk cache latency
        for prompt in test_prompts[20:30]:
            cache_key = cache_mgr._generate_cache_key(prompt, "test_model")
            if cache_key in cache_mgr.disk_cache:
                start = time.perf_counter()
                entry = cache_mgr._load_from_disk(cache_key)
                if entry:
                    _ = entry.key_states.sum()
                    latencies['disk'].append((time.perf_counter() - start) * 1000)

        # Calculate statistics
        metrics = {}
        for layer, times in latencies.items():
            if times:
                metrics[f'{layer}_avg_ms'] = np.mean(times)
                metrics[f'{layer}_p50_ms'] = np.percentile(times, 50)
                metrics[f'{layer}_p95_ms'] = np.percentile(times, 95)
                metrics[f'{layer}_p99_ms'] = np.percentile(times, 99)

        print("\nLatency Results (milliseconds):")
        print(f"  GPU Cache: avg={metrics.get('gpu_avg_ms', 0):.2f}, p95={metrics.get('gpu_p95_ms', 0):.2f}")
        print(f"  CPU Cache: avg={metrics.get('cpu_avg_ms', 0):.2f}, p95={metrics.get('cpu_p95_ms', 0):.2f}")
        print(f"  Disk Cache: avg={metrics.get('disk_avg_ms', 0):.2f}, p95={metrics.get('disk_p95_ms', 0):.2f}")

        result = BenchmarkResult("latency", metrics, time.time())
        self.results.append(result)
        return result

    def benchmark_throughput(self) -> BenchmarkResult:
        """Test throughput with concurrent access"""
        print("\n📊 Benchmarking Throughput...")

        # Prepare test data
        test_prompts = [f"throughput_test_{i}" for i in range(200)]
        for prompt in test_prompts[:100]:
            key_states = torch.randn(12, 12, 128, 64)
            value_states = torch.randn(12, 12, 128, 64)
            self.lmcache.store_kv_cache(prompt, "test_model", key_states, value_states)

        def access_cache(prompt):
            start = time.perf_counter()
            result = self.lmcache.get_cached_kv(prompt, "test_model")
            elapsed = time.perf_counter() - start
            return result is not None, elapsed

        # Single-threaded throughput
        start = time.time()
        single_results = []
        for prompt in test_prompts[:100]:
            hit, elapsed = access_cache(prompt)
            single_results.append((hit, elapsed))
        single_time = time.time() - start
        single_throughput = len(single_results) / single_time

        # Multi-threaded throughput
        start = time.time()
        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = [executor.submit(access_cache, prompt) for prompt in test_prompts[:100]]
            multi_results = [f.result() for f in as_completed(futures)]
        multi_time = time.time() - start
        multi_throughput = len(multi_results) / multi_time

        metrics = {
            'single_thread_ops_per_sec': single_throughput,
            'multi_thread_ops_per_sec': multi_throughput,
            'concurrency_speedup': multi_throughput / single_throughput,
            'single_thread_time_sec': single_time,
            'multi_thread_time_sec': multi_time
        }

        print("\nThroughput Results:")
        print(f"  Single-thread: {single_throughput:.1f} ops/sec")
        print(f"  Multi-thread (8): {multi_throughput:.1f} ops/sec")
        print(f"  Concurrency speedup: {metrics['concurrency_speedup']:.2f}x")

        result = BenchmarkResult("throughput", metrics, time.time())
        self.results.append(result)
        return result

    def benchmark_compression(self) -> BenchmarkResult:
        """Test compression performance"""
        print("\n📊 Benchmarking Compression...")

        test_sizes = [
            (6, 6, 128, 32),    # Small
            (12, 12, 256, 64),  # Medium
            (24, 24, 512, 128), # Large
        ]

        compression_types = ['none', 'zstd', 'lz4']
        results = {}

        for comp_type in compression_types:
            compressor = CompressionModule(compression_type=comp_type, level=3)
            results[comp_type] = {
                'ratios': [],
                'compress_times': [],
                'decompress_times': [],
                'sizes_mb': []
            }

            for shape in test_sizes:
                tensor = torch.randn(*shape)
                size_mb = tensor.element_size() * tensor.nelement() / 1024 / 1024

                # Compression
                start = time.perf_counter()
                compressed, metadata = compressor.compress_tensor(tensor)
                compress_time = time.perf_counter() - start

                # Decompression
                start = time.perf_counter()
                decompressed = compressor.decompress_tensor(compressed, metadata)
                decompress_time = time.perf_counter() - start

                # Store results
                results[comp_type]['sizes_mb'].append(size_mb)
                results[comp_type]['compress_times'].append(compress_time)
                results[comp_type]['decompress_times'].append(decompress_time)
                results[comp_type]['ratios'].append(
                    metadata.get('compression_ratio', 1.0)
                )

        # Calculate metrics
        metrics = {}
        for comp_type, data in results.items():
            metrics[f'{comp_type}_avg_ratio'] = np.mean(data['ratios'])
            metrics[f'{comp_type}_compress_speed_mbps'] = np.mean(
                [s/t for s, t in zip(data['sizes_mb'], data['compress_times'])]
            )
            metrics[f'{comp_type}_decompress_speed_mbps'] = np.mean(
                [s/t for s, t in zip(data['sizes_mb'], data['decompress_times'])]
            )

        print("\nCompression Results:")
        for comp_type in compression_types:
            print(f"\n  {comp_type.upper()}:")
            print(f"    Ratio: {metrics[f'{comp_type}_avg_ratio']:.2f}x")
            print(f"    Compress: {metrics[f'{comp_type}_compress_speed_mbps']:.1f} MB/s")
            print(f"    Decompress: {metrics[f'{comp_type}_decompress_speed_mbps']:.1f} MB/s")

        result = BenchmarkResult("compression", metrics, time.time())
        self.results.append(result)
        return result

    def benchmark_rag_scenario(self) -> BenchmarkResult:
        """Benchmark RAG (Retrieval-Augmented Generation) scenario"""
        print("\n📊 Benchmarking RAG Scenario...")

        # Simulate document chunks
        num_documents = 50
        documents = [f"Document chunk {i}: " + "x" * 500 for i in range(num_documents)]

        # Pre-cache document KV states
        print("  Pre-caching document KV states...")
        for i, doc in enumerate(documents):
            key_states = torch.randn(12, 12, 256, 64)
            value_states = torch.randn(12, 12, 256, 64)
            self.lmcache.store_kv_cache(doc, "rag_model", key_states, value_states)

        # Simulate RAG queries
        num_queries = 20
        retrieval_counts = [3, 5, 10]  # Different numbers of retrieved docs

        metrics = {}
        for k in retrieval_counts:
            times_no_cache = []
            times_with_cache = []

            for query_idx in range(num_queries):
                # Select k random documents
                selected_docs = np.random.choice(documents, k, replace=False)

                # Without cache (simulate computation)
                start = time.perf_counter()
                for doc in selected_docs:
                    # Simulate KV computation
                    _ = torch.randn(12, 12, 256, 64)
                    _ = torch.randn(12, 12, 256, 64)
                    time.sleep(0.001)  # Simulate computation time
                times_no_cache.append(time.perf_counter() - start)

                # With cache
                start = time.perf_counter()
                kv_caches = []
                for doc in selected_docs:
                    cached = self.lmcache.get_cached_kv(doc, "rag_model")
                    if cached:
                        kv_caches.append(cached)
                # Blend KV caches
                if kv_caches:
                    blended = self.lmcache.blend_kv_caches(kv_caches)
                times_with_cache.append(time.perf_counter() - start)

            avg_no_cache = np.mean(times_no_cache) * 1000
            avg_with_cache = np.mean(times_with_cache) * 1000
            speedup = avg_no_cache / avg_with_cache if avg_with_cache > 0 else 0

            metrics[f'rag_{k}_docs_no_cache_ms'] = avg_no_cache
            metrics[f'rag_{k}_docs_with_cache_ms'] = avg_with_cache
            metrics[f'rag_{k}_docs_speedup'] = speedup

            print(f"\n  RAG with {k} documents:")
            print(f"    No cache: {avg_no_cache:.2f}ms")
            print(f"    With cache: {avg_with_cache:.2f}ms")
            print(f"    Speedup: {speedup:.2f}x")

        result = BenchmarkResult("rag_scenario", metrics, time.time())
        self.results.append(result)
        return result

    def benchmark_memory_usage(self) -> BenchmarkResult:
        """Benchmark memory usage patterns"""
        print("\n📊 Benchmarking Memory Usage...")

        import psutil
        process = psutil.Process()

        metrics = {}

        # Initial memory
        initial_memory = process.memory_info().rss / 1024 / 1024  # MB

        # Add entries progressively
        memory_points = []
        entry_counts = []

        for i in range(100):
            prompt = f"memory_test_{i}"
            key_states = torch.randn(12, 12, 256, 64)
            value_states = torch.randn(12, 12, 256, 64)
            self.lmcache.store_kv_cache(prompt, "memory_model", key_states, value_states)

            if i % 10 == 0:
                current_memory = process.memory_info().rss / 1024 / 1024
                memory_points.append(current_memory - initial_memory)
                entry_counts.append(i + 1)

        # Get final stats
        stats = self.lmcache.get_statistics()

        metrics['initial_memory_mb'] = initial_memory
        metrics['final_memory_mb'] = memory_points[-1] if memory_points else 0
        metrics['memory_per_entry_mb'] = metrics['final_memory_mb'] / 100 if memory_points else 0
        metrics['gpu_cache_mb'] = stats['gpu_used_mb']
        metrics['cpu_cache_mb'] = stats['cpu_used_mb']
        metrics['disk_cache_mb'] = stats['disk_used_mb']

        print("\nMemory Usage:")
        print(f"  Memory growth: {metrics['final_memory_mb']:.2f} MB")
        print(f"  Per entry: {metrics['memory_per_entry_mb']:.3f} MB")
        print(f"  GPU cache: {metrics['gpu_cache_mb']:.2f} MB")
        print(f"  CPU cache: {metrics['cpu_cache_mb']:.2f} MB")
        print(f"  Disk cache: {metrics['disk_cache_mb']:.2f} MB")

        result = BenchmarkResult("memory_usage", metrics, time.time())
        self.results.append(result)
        return result

    def generate_report(self, output_file: str = "benchmark_report.json"):
        """Generate benchmark report"""
        report = {
            'timestamp': time.time(),
            'config': {
                'gpu_capacity_mb': self.config.storage.gpu_capacity / 1024 / 1024,
                'cpu_capacity_mb': self.config.storage.cpu_capacity / 1024 / 1024,
                'disk_capacity_mb': self.config.storage.disk_capacity / 1024 / 1024,
                'compression': self.config.storage.compression_type,
                'eviction_policy': self.config.storage.eviction_policy
            },
            'results': [
                {
                    'name': r.name,
                    'metrics': r.metrics,
                    'timestamp': r.timestamp
                }
                for r in self.results
            ]
        }

        with open(output_file, 'w') as f:
            json.dump(report, f, indent=2)

        print(f"\n📄 Report saved to {output_file}")
        return report

    def plot_results(self):
        """Generate visualization plots"""
        if not self.results:
            print("No results to plot")
            return

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('LMCache Performance Benchmarks', fontsize=16)

        # Latency comparison
        latency_result = next((r for r in self.results if r.name == 'latency'), None)
        if latency_result:
            ax = axes[0, 0]
            layers = ['GPU', 'CPU', 'Disk']
            avg_latencies = [
                latency_result.metrics.get('gpu_avg_ms', 0),
                latency_result.metrics.get('cpu_avg_ms', 0),
                latency_result.metrics.get('disk_avg_ms', 0)
            ]
            ax.bar(layers, avg_latencies)
            ax.set_ylabel('Latency (ms)')
            ax.set_title('Access Latency by Storage Layer')

        # Compression performance
        comp_result = next((r for r in self.results if r.name == 'compression'), None)
        if comp_result:
            ax = axes[0, 1]
            types = ['None', 'ZSTD', 'LZ4']
            ratios = [
                comp_result.metrics.get('none_avg_ratio', 1),
                comp_result.metrics.get('zstd_avg_ratio', 1),
                comp_result.metrics.get('lz4_avg_ratio', 1)
            ]
            ax.bar(types, ratios)
            ax.set_ylabel('Compression Ratio')
            ax.set_title('Compression Ratios')

        # RAG speedup
        rag_result = next((r for r in self.results if r.name == 'rag_scenario'), None)
        if rag_result:
            ax = axes[1, 0]
            doc_counts = [3, 5, 10]
            speedups = [
                rag_result.metrics.get('rag_3_docs_speedup', 0),
                rag_result.metrics.get('rag_5_docs_speedup', 0),
                rag_result.metrics.get('rag_10_docs_speedup', 0)
            ]
            ax.plot(doc_counts, speedups, marker='o')
            ax.set_xlabel('Number of Documents')
            ax.set_ylabel('Speedup')
            ax.set_title('RAG Scenario Speedup')

        # Cache statistics
        ax = axes[1, 1]
        stats = self.lmcache.get_statistics()
        labels = ['Hits', 'Misses', 'Evictions']
        values = [stats['hits'], stats['misses'], stats['evictions']]
        ax.pie(values, labels=labels, autopct='%1.1f%%')
        ax.set_title('Cache Operation Distribution')

        plt.tight_layout()
        plt.savefig('benchmark_results.png')
        print("\n📊 Plots saved to benchmark_results.png")
        plt.show()


def main():
    """Run all benchmarks"""
    print("=" * 60)
    print("🚀 LMCache Performance Benchmark Suite")
    print("=" * 60)

    # Configure for benchmarking
    temp_dir = tempfile.mkdtemp()
    config = LMCacheConfig(
        storage=StorageConfig(
            cache_dir=Path(temp_dir),
            gpu_capacity=100 * 1024 * 1024,   # 100MB
            cpu_capacity=200 * 1024 * 1024,   # 200MB
            disk_capacity=500 * 1024 * 1024,  # 500MB
            compression_type='zstd',
            compression_level=3
        )
    )

    benchmark = LMCacheBenchmark(config)

    # Run benchmarks
    benchmark.benchmark_latency()
    benchmark.benchmark_throughput()
    benchmark.benchmark_compression()
    benchmark.benchmark_rag_scenario()
    benchmark.benchmark_memory_usage()

    # Generate report
    report = benchmark.generate_report()

    # Display summary
    print("\n" + "=" * 60)
    print("📈 BENCHMARK SUMMARY")
    print("=" * 60)

    for result in benchmark.results:
        print(f"\n{result.name.upper()}:")
        for key, value in result.metrics.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.2f}")
            else:
                print(f"  {key}: {value}")

    # Plot results
    try:
        benchmark.plot_results()
    except Exception as e:
        print(f"Failed to generate plots: {e}")

    print("\n✅ Benchmark complete!")


if __name__ == "__main__":
    main()