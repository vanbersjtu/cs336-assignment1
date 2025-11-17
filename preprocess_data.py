#!/usr/bin/env python3
"""
数据预处理脚本：将文本文件转换为 token indices 的 .bin 文件
这样训练时可以使用 np.memmap 高效加载
"""

import numpy as np
import sys
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, '/Users/xiaoxiaobo/CS336/assignment1/spring2024-assignment1-basics')
from tests.adapters import BPETokenizer

def preprocess_dataset(
    input_path: str,
    output_path: str,
    tokenizer: BPETokenizer,
    chunk_size: int = 1024 * 1024  # 1MB chunks
):
    """
    将文本文件转换为 token indices 的二进制文件

    Args:
        input_path: 输入的 .txt 文件路径
        output_path: 输出的 .bin 文件路径
        tokenizer: BPE tokenizer
        chunk_size: 每次读取的字符数（避免一次性读取整个文件）
    """

    print(f"预处理: {input_path} -> {output_path}")

    input_file = Path(input_path)
    output_file = Path(output_path)

    # 获取文件大小
    file_size = input_file.stat().st_size
    print(f"文件大小: {file_size / 1024 / 1024:.2f} MB")

    all_tokens = []

    # 分块读取文件
    with open(input_file, 'r', encoding='utf-8') as f:
        with tqdm(total=file_size, desc="读取并 tokenize", unit='B', unit_scale=True) as pbar:
            while True:
                chunk = f.read(chunk_size)
                if not chunk:
                    break

                # Tokenize chunk
                tokens = tokenizer.encode(chunk)
                all_tokens.extend(tokens)

                pbar.update(len(chunk))

    print(f"\n总 token 数: {len(all_tokens):,}")

    # 转换为 numpy array
    print("转换为 numpy array...")
    token_array = np.array(all_tokens, dtype=np.uint16)

    # 检查是否超过 uint16 范围
    max_token = token_array.max()
    print(f"最大 token ID: {max_token}")
    if max_token > 65535:
        print("⚠️  警告: token ID 超过 uint16 范围，使用 uint32")
        token_array = np.array(all_tokens, dtype=np.uint32)

    # 保存为二进制文件
    print(f"保存到: {output_path}")
    token_array.tofile(output_file)

    # 验证
    print("\n验证文件...")
    dtype = np.uint16 if max_token <= 65535 else np.uint32
    loaded = np.fromfile(output_file, dtype=dtype)
    assert len(loaded) == len(all_tokens), "验证失败：长度不匹配"
    assert np.array_equal(loaded[:100], token_array[:100]), "验证失败：内容不匹配"

    print("✓ 预处理完成！")
    print(f"  输出文件: {output_file}")
    print(f"  Token 数量: {len(loaded):,}")
    print(f"  文件大小: {output_file.stat().st_size / 1024 / 1024:.2f} MB")

    return output_file


def verify_memmap(bin_path: str, dtype=np.uint16):
    """验证 memmap 是否正常工作"""
    print(f"\n测试 memmap: {bin_path}")

    # 使用 memmap 加载
    data = np.memmap(bin_path, dtype=dtype, mode='r')

    print(f"✓ Memmap 成功")
    print(f"  Shape: {data.shape}")
    print(f"  Dtype: {data.dtype}")
    print(f"  前 20 个 tokens: {data[:20]}")
    print(f"  内存占用: ~0 MB (memmap 不占用内存)")

    # 测试随机访问
    import random
    idx = random.randint(0, len(data) - 100)
    sample = data[idx:idx+10]
    print(f"  随机采样 [{idx}:{idx+10}]: {sample}")

    return data


if __name__ == "__main__":
    print("=" * 60)
    print("数据预处理：txt → bin (支持 memmap)")
    print("=" * 60)
    print()

    # 路径配置
    DATA_DIR = Path('/Users/xiaoxiaobo/CS336/assignment1/spring2024-assignment1-basics/data')
    OUTPUT_DIR = Path('/Users/xiaoxiaobo/CS336/assignment1/preprocessed_data')
    OUTPUT_DIR.mkdir(exist_ok=True)

    # 加载 tokenizer
    print("加载 tokenizer...")
    tokenizer = BPETokenizer.from_files(
        '/Users/xiaoxiaobo/CS336/assignment1/spring2024-assignment1-basics/vocab.tsv',
        '/Users/xiaoxiaobo/CS336/assignment1/spring2024-assignment1-basics/merges.txt',
        special_tokens=['<|endoftext|>']
    )
    print(f"✓ 词表大小: {len(tokenizer.vocab)}\n")

    # 预处理训练集
    print("-" * 60)
    train_txt = DATA_DIR / 'TinyStoriesV2-GPT4-train.txt'
    train_bin = OUTPUT_DIR / 'train.bin'

    if train_txt.exists():
        preprocess_dataset(train_txt, train_bin, tokenizer)
        verify_memmap(train_bin)
    else:
        print(f"❌ 文件不存在: {train_txt}")

    print("\n" + "-" * 60)

    # 预处理验证集
    val_txt = DATA_DIR / 'TinyStoriesV2-GPT4-valid.txt'
    val_bin = OUTPUT_DIR / 'valid.bin'

    if val_txt.exists():
        preprocess_dataset(val_txt, val_bin, tokenizer)
        verify_memmap(val_bin)
    else:
        print(f"❌ 文件不存在: {val_txt}")

    print("\n" + "=" * 60)
    print("✓ 预处理完成！")
    print("=" * 60)
    print("\n使用方法:")
    print("```python")
    print("import numpy as np")
    print()
    print("# 训练时使用 memmap 加载")
    print(f"train_data = np.memmap('{train_bin}', dtype=np.uint16, mode='r')")
    print(f"val_data = np.memmap('{val_bin}', dtype=np.uint16, mode='r')")
    print()
    print("# 随机访问，不占用内存")
    print("batch = train_data[1000:1256]")
    print("```")
