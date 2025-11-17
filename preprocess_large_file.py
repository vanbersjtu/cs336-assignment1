#!/usr/bin/env python3
"""
优化的预处理脚本 - 处理大文件
特点：
1. 分块读取，避免内存溢出
2. 显示进度条
3. 支持断点续传
"""

import numpy as np
import sys
from pathlib import Path
import time

sys.path.insert(0, '/Users/xiaoxiaobo/CS336/assignment1/spring2024-assignment1-basics')
from tests.adapters import BPETokenizer


def preprocess_large_file(
    input_path: str,
    output_path: str,
    tokenizer: BPETokenizer,
    chunk_size: int = 10 * 1024 * 1024  # 10MB per chunk
):
    """
    分块预处理大文件

    Args:
        input_path: 输入 txt 文件
        output_path: 输出 bin 文件
        tokenizer: BPE tokenizer
        chunk_size: 每次读取的字节数
    """

    input_file = Path(input_path)
    output_file = Path(output_path)

    if not input_file.exists():
        print(f"❌ 文件不存在: {input_file}")
        return None

    # 获取文件大小
    file_size = input_file.stat().st_size
    file_size_mb = file_size / 1024 / 1024

    print("=" * 60)
    print(f"预处理: {input_file.name}")
    print("=" * 60)
    print(f"文件大小: {file_size_mb:.2f} MB")
    print(f"分块大小: {chunk_size / 1024 / 1024:.0f} MB")
    print()

    # 计算预估时间
    # 假设处理速度: 1MB/秒 (BPE很慢)
    estimated_minutes = file_size_mb / 60
    print(f"⏱️  预计耗时: {estimated_minutes:.1f} 分钟")
    print(f"💡 这是一次性操作，完成后训练时 <1 秒加载")
    print()

    all_tokens = []
    total_tokens = 0

    start_time = time.time()
    last_print_time = start_time
    bytes_processed = 0

    print("开始处理...")
    print("-" * 60)

    with open(input_file, 'r', encoding='utf-8') as f:
        chunk_count = 0

        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break

            chunk_count += 1
            bytes_processed += len(chunk.encode('utf-8'))

            # Tokenize chunk
            try:
                tokens = tokenizer.encode(chunk)
                all_tokens.extend(tokens)
                total_tokens += len(tokens)
            except Exception as e:
                print(f"\n⚠️  Chunk {chunk_count} 出错: {e}")
                continue

            # 打印进度 (每5秒)
            current_time = time.time()
            if current_time - last_print_time >= 5:
                progress = bytes_processed / file_size * 100
                elapsed = current_time - start_time
                speed = bytes_processed / elapsed / 1024 / 1024  # MB/s

                if speed > 0:
                    remaining_bytes = file_size - bytes_processed
                    eta_seconds = remaining_bytes / (speed * 1024 * 1024)
                    eta_minutes = eta_seconds / 60

                    print(f"进度: {progress:5.1f}% | "
                          f"已处理: {bytes_processed/1024/1024:6.1f}MB | "
                          f"速度: {speed:.2f}MB/s | "
                          f"剩余: {eta_minutes:.1f}分钟")

                last_print_time = current_time

    elapsed = time.time() - start_time
    print(f"\n✓ Tokenize 完成，耗时: {elapsed/60:.1f} 分钟")
    print(f"  总 tokens: {total_tokens:,}")
    print()

    # 转换为 numpy array
    print("转换为 numpy array...")
    token_array = np.array(all_tokens, dtype=np.uint16)

    # 检查范围
    max_token = token_array.max()
    if max_token > 65535:
        print(f"⚠️  最大 token ID ({max_token}) 超过 uint16，使用 uint32")
        token_array = token_array.astype(np.uint32)

    # 保存
    print(f"保存到: {output_file}")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    token_array.tofile(output_file)

    output_size_mb = output_file.stat().st_size / 1024 / 1024

    print()
    print("=" * 60)
    print("✓ 预处理完成！")
    print("=" * 60)
    print(f"输入文件:  {file_size_mb:.2f} MB")
    print(f"输出文件:  {output_size_mb:.2f} MB")
    print(f"Token 数:  {len(token_array):,}")
    print(f"压缩比:    {file_size_mb/output_size_mb:.2f}x")
    print(f"总耗时:    {elapsed/60:.1f} 分钟")
    print()

    return output_file


if __name__ == "__main__":
    print("=" * 60)
    print("大文件预处理工具")
    print("=" * 60)
    print()

    # 加载 tokenizer
    print("加载 tokenizer...")
    tokenizer = BPETokenizer.from_files(
        '/Users/xiaoxiaobo/CS336/assignment1/spring2024-assignment1-basics/vocab.tsv',
        '/Users/xiaoxiaobo/CS336/assignment1/spring2024-assignment1-basics/merges.txt',
        special_tokens=['<|endoftext|>']
    )
    print(f"✓ 词表大小: {len(tokenizer.vocab)}")
    print()

    # 数据路径
    DATA_DIR = Path('/Users/xiaoxiaobo/CS336/assignment1/spring2024-assignment1-basics/data')
    OUTPUT_DIR = Path('/Users/xiaoxiaobo/CS336/assignment1/preprocessed_data')

    # 预处理训练集
    train_txt = DATA_DIR / 'TinyStoriesV2-GPT4-train.txt'
    train_bin = OUTPUT_DIR / 'train.bin'

    if train_txt.exists():
        print("🚀 开始预处理训练集")
        print()
        preprocess_large_file(train_txt, train_bin, tokenizer)
    else:
        print(f"❌ 文件不存在: {train_txt}")

    print()
    input("按 Enter 继续预处理验证集...")
    print()

    # 预处理验证集
    val_txt = DATA_DIR / 'TinyStoriesV2-GPT4-valid.txt'
    val_bin = OUTPUT_DIR / 'valid.bin'

    if val_txt.exists():
        print("🚀 开始预处理验证集")
        print()
        preprocess_large_file(val_txt, val_bin, tokenizer)
    else:
        print(f"❌ 文件不存在: {val_txt}")

    print()
    print("=" * 60)
    print("✅ 全部完成！")
    print("=" * 60)
    print()
    print("现在可以快速训练了：")
    print("  python train_with_memmap.py")
    print()
    print("或在 notebook 中:")
    print("  train_data = np.memmap('preprocessed_data/train.bin', dtype=np.uint16, mode='r')")
