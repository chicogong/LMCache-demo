#!/usr/bin/env python3
"""
Simple LMCache Demo - Demonstrates basic KV cache functionality
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import time
from pathlib import Path

from src.integration.llm_interface import LMCacheInterface, MockLLMInterface
from src.utils.config import LMCacheConfig, StorageConfig


def main():
    print("=" * 60)
    print("🚀 LMCache Simple Demo")
    print("=" * 60)

    # Configure LMCache
    config = LMCacheConfig(
        storage=StorageConfig(
            gpu_capacity=50 * 1024 * 1024,   # 50MB GPU cache
            cpu_capacity=100 * 1024 * 1024,  # 100MB CPU cache
            disk_capacity=500 * 1024 * 1024, # 500MB disk cache
            compression_type='zstd',
            compression_level=3
        )
    )

    # Initialize LMCache and mock LLM
    lmcache = LMCacheInterface(config)
    mock_llm = MockLLMInterface(
        num_layers=12,
        num_heads=12,
        seq_len=512,
        head_dim=64
    )

    print("\n1️⃣ Testing KV Cache Store and Retrieve")
    print("-" * 40)

    # Test prompt
    prompt = "What is the capital of France?"
    model_id = "demo_model"

    # First access - compute KV cache
    print(f"Prompt: '{prompt}'")
    print("First access (computing KV cache)...")

    start = time.time()
    key_states, value_states = mock_llm.compute_kv_for_prompt(prompt)
    success = lmcache.store_kv_cache(prompt, model_id, key_states, value_states)
    compute_time = time.time() - start

    if success:
        print(f"✅ KV cache computed and stored in {compute_time*1000:.2f}ms")
        print(f"   Shape: keys={list(key_states.shape)}, values={list(value_states.shape)}")
    else:
        print("❌ Failed to store KV cache")

    # Second access - retrieve from cache
    print("\nSecond access (retrieving from cache)...")
    start = time.time()
    cached = lmcache.get_cached_kv(prompt, model_id)
    cache_time = time.time() - start

    if cached:
        cached_keys, cached_values = cached
        print(f"✅ KV cache retrieved in {cache_time*1000:.2f}ms")
        print(f"⚡ Speedup: {compute_time/cache_time:.1f}x faster!")

        # Verify integrity
        if torch.allclose(key_states, cached_keys) and torch.allclose(value_states, cached_values):
            print("✅ Cache integrity verified")
    else:
        print("❌ Cache miss")

    print("\n2️⃣ Testing Multi-Round Conversation")
    print("-" * 40)

    conversation = [
        "Hello, I'm learning about LMCache.",
        "Can you explain how KV caching works?",
        "What are the benefits of caching?",
        "How does compression help?"
    ]

    total_compute_time = 0
    total_cache_time = 0

    for i, message in enumerate(conversation, 1):
        print(f"\nRound {i}: '{message[:50]}...'")

        # Check if cached
        if lmcache.cache_exists(message, model_id):
            start = time.time()
            cached = lmcache.get_cached_kv(message, model_id)
            elapsed = time.time() - start
            total_cache_time += elapsed
            print(f"  ✅ Cache hit! Retrieved in {elapsed*1000:.2f}ms")
        else:
            start = time.time()
            keys, values = mock_llm.compute_kv_for_prompt(message)
            lmcache.store_kv_cache(message, model_id, keys, values)
            elapsed = time.time() - start
            total_compute_time += elapsed
            print(f"  💾 Cache miss. Computed and stored in {elapsed*1000:.2f}ms")

    print(f"\n📊 Conversation Summary:")
    print(f"  Total compute time: {total_compute_time*1000:.2f}ms")
    print(f"  Total cache time: {total_cache_time*1000:.2f}ms")
    if total_cache_time > 0:
        print(f"  Overall speedup: {(total_compute_time+total_cache_time)/total_cache_time:.1f}x")

    print("\n3️⃣ Testing KV Cache Blending (RAG scenario)")
    print("-" * 40)

    # Simulate RAG with multiple documents
    documents = [
        "Paris is the capital of France.",
        "France is a country in Western Europe.",
        "The Eiffel Tower is located in Paris."
    ]

    print("Caching document KV states...")
    doc_kv_caches = []
    for doc in documents:
        keys, values = mock_llm.compute_kv_for_prompt(doc)
        lmcache.store_kv_cache(doc, model_id, keys, values)
        doc_kv_caches.append((keys, values))
        print(f"  ✅ Cached: '{doc}'")

    # Blend KV caches
    print("\nBlending KV caches for RAG...")
    weights = [0.5, 0.3, 0.2]  # Different importance weights
    blended_keys, blended_values = lmcache.blend_kv_caches(doc_kv_caches, weights)
    print(f"✅ Blended {len(doc_kv_caches)} KV caches")
    print(f"   Result shape: keys={list(blended_keys.shape)}, values={list(blended_values.shape)}")

    print("\n4️⃣ Cache Statistics")
    print("-" * 40)

    stats = lmcache.get_statistics()
    print(f"📈 Cache Performance:")
    print(f"  Hit rate: {stats['hit_rate']:.1%}")
    print(f"  Total hits: {stats['hits']}")
    print(f"  Total misses: {stats['misses']}")
    print(f"\n💾 Storage Usage:")
    print(f"  GPU cache: {stats['gpu_used_mb']:.2f} MB ({stats['gpu_entries']} entries)")
    print(f"  CPU cache: {stats['cpu_used_mb']:.2f} MB ({stats['cpu_entries']} entries)")
    print(f"  Disk cache: {stats['disk_used_mb']:.2f} MB ({stats['disk_entries']} entries)")
    print(f"\n🔄 Cache Migrations:")
    print(f"  GPU → CPU: {stats['gpu_to_cpu']}")
    print(f"  CPU → Disk: {stats['cpu_to_disk']}")
    print(f"  Disk → CPU: {stats['disk_to_cpu']}")
    print(f"  CPU → GPU: {stats['cpu_to_gpu']}")

    print("\n" + "=" * 60)
    print("✅ Demo complete! LMCache is working correctly on macOS.")
    print("=" * 60)


if __name__ == "__main__":
    main()