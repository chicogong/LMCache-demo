#!/bin/bash

# 创建并激活虚拟环境
echo "📦 创建虚拟环境..."
python3 -m venv venv
source venv/bin/activate

# 安装最小依赖
echo "📦 安装依赖..."
pip install --quiet torch numpy

echo "✅ 环境准备完成！"
echo "使用: source venv/bin/activate 激活环境"