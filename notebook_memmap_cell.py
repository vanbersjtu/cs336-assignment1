# ============================================================
# 📚 使用 np.memmap 高效加载大规模数据集
# ============================================================

"""
为什么使用 memmap？
- ❌ 直接加载: 75M tokens = 150MB 内存占用
- ✅ 使用 memmap: 75M tokens ≈ 0MB 内存占用

关键：在 tokenized indices 上用 memmap，而不是在 txt 上！
"""

import numpy as np
from pathlib import Path

# ============================================================
# 选项 1: 使用预处理好的 .bin 文件 + memmap (推荐)
# ============================================================

preprocessed_dir = Path('/Users/xiaoxiaobo/CS336/assignment1/preprocessed_data')
train_bin = preprocessed_dir / 'train.bin'
val_bin = preprocessed_dir / 'valid.bin'

if train_bin.exists() and val_bin.exists():
    print("✓ 找到预处理文件，使用 memmap 加载")
    print("-" * 60)

    # 使用 memmap - 不占内存！
    real_train_data = np.memmap(train_bin, dtype=np.uint16, mode='r')
    real_val_data = np.memmap(val_bin, dtype=np.uint16, mode='r')

    print(f"✓ 训练数据: {len(real_train_data):,} tokens")
    print(f"✓ 验证数据: {len(real_val_data):,} tokens")
    print(f"✓ 文件大小: {train_bin.stat().st_size / 1024 / 1024:.2f} MB")
    print(f"✓ 内存占用: ~0 MB (memmap 按需加载)")
    print()

else:
    # ============================================================
    # 选项 2: 首次使用 - 需要先预处理
    # ============================================================

    print("⚠️  预处理文件不存在")
    print("-" * 60)
    print("请先运行以下命令进行预处理:")
    print()
    print("  python preprocess_data.py")
    print()
    print("预处理流程:")
    print("  1. 读取 .txt 文件")
    print("  2. Tokenize 成 token IDs")
    print("  3. 保存为 .bin 文件")
    print("  4. 验证完整性")
    print()
    print("预处理完成后，再运行此 cell")
    print()

    # ============================================================
    # 选项 3: 使用虚拟数据进行测试
    # ============================================================

    print("或者，使用虚拟数据进行快速测试:")
    print("-" * 60)

    # 创建虚拟数据（模拟 memmap 的效果）
    real_train_data = np.random.randint(0, 10000, size=500000, dtype=np.int32)
    real_val_data = np.random.randint(0, 10000, size=100000, dtype=np.int32)

    print(f"✓ 训练数据: {len(real_train_data):,} tokens (虚拟)")
    print(f"✓ 验证数据: {len(real_val_data):,} tokens (虚拟)")
    print()

# ============================================================
# 验证数据可用性
# ============================================================

if real_train_data is not None and real_val_data is not None:
    print("=" * 60)
    print("✓ 数据加载完成，可以开始训练")
    print("=" * 60)
    print()
    print("数据统计:")
    print(f"  训练集: {len(real_train_data):,} tokens")
    print(f"  验证集: {len(real_val_data):,} tokens")
    print(f"  Token 范围: [{real_train_data.min()}, {real_train_data.max()}]")
    print()

    # 测试随机访问
    sample = real_train_data[1000:1256]
    print(f"  随机采样测试: {sample[:10]}...")
    print()

else:
    print("❌ 数据未加载")

# ============================================================
# 💡 知识点总结
# ============================================================

print("=" * 60)
print("💡 为什么要用 memmap？")
print("=" * 60)
print()
print("对比:")
print("  普通加载:  加载 75M tokens → 150MB 内存 → 训练")
print("  memmap:    加载 75M tokens → ~0MB 内存 → 训练 ⚡")
print()
print("关键:")
print("  ❌ 不要在 .txt 上用 mmap (无法索引)")
print("  ✅ 在 tokenized .bin 上用 memmap (可以索引)")
print()
print("流程:")
print("  .txt → [预处理一次] → .bin → [每次训练] → memmap")
print()
print("=" * 60)
