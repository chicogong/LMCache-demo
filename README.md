# LMCache 极简演示

展示 KV Cache 缓存的核心优势，模拟 12 层 Transformer 模型（类似 BERT-base）。

## 快速开始

```bash
# 1. 设置虚拟环境
./setup.sh
source venv/bin/activate

# 2. 运行演示
python minimal_demo.py
```

## 核心原理

LMCache 通过缓存 Transformer 的 Key-Value 状态来避免重复计算：
- **无缓存**：每次都要通过 12 层网络计算 KV states
- **有缓存**：直接使用已计算的 KV states，跳过前向传播

## 三个真实场景

### 1. 客服聊天 - 重复问题缓存
- 多个用户问"可以退货吗？"
- 缓存命中率 60%，加速 3x

### 2. RAG 文档问答 - 文档预缓存
- 预先缓存产品手册、故障排查等文档
- 查询时直接使用，加速 10x

### 3. 流式生成 - 前缀重用
- 逐步扩展文本时重用前缀 KV cache
- 避免重复计算，加速 4x

## 模型规模

模拟 12 层 Transformer（类似 BERT-base）：
- 层数：12
- 注意力头：12
- 隐藏维度：768
- KV Cache 大小：约 50MB/1000 tokens
