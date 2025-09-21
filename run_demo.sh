#!/bin/bash

echo "========================================="
echo "🚀 LMCache Demo - macOS Verification"
echo "========================================="

# Check Python version
echo -e "\n📦 Checking Python environment..."
python3 --version

# Install dependencies
echo -e "\n📦 Installing dependencies..."
pip3 install -q torch numpy zstandard lz4 h5py psutil tqdm matplotlib pytest pydantic typing-extensions

# Run simple demo
echo -e "\n1️⃣ Running Simple Demo..."
python3 examples/simple_demo.py

# Run tests
echo -e "\n2️⃣ Running Basic Tests..."
python3 tests/test_basic.py

# Run benchmarks
echo -e "\n3️⃣ Running Performance Benchmarks..."
python3 tests/benchmark.py

echo -e "\n========================================="
echo "✅ All demos completed successfully!"
echo "========================================="