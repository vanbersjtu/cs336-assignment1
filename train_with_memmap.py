#!/usr/bin/env python3
"""
使用 np.memmap 的高效训练脚本
适合大规模数据集，不会占用大量内存
"""

import numpy as np
import torch
import sys
from pathlib import Path
import wandb

sys.path.insert(0, '/Users/xiaoxiaobo/CS336/assignment1/spring2024-assignment1-basics')

from tests.adapters import (
    run_get_batch,
    run_transformer_lm,
    run_cross_entropy,
    AdamW,
    run_gradient_clipping,
    run_get_lr_cosine_schedule,
)

def load_data_with_memmap(bin_path: str, dtype=np.uint16):
    """
    使用 memmap 加载数据 - 不占用内存！

    Args:
        bin_path: .bin 文件路径
        dtype: 数据类型（通常是 uint16）

    Returns:
        np.memmap: 内存映射的数组
    """
    print(f"使用 memmap 加载: {bin_path}")

    data = np.memmap(bin_path, dtype=dtype, mode='r')

    print(f"✓ 数据大小: {len(data):,} tokens")
    print(f"✓ 文件大小: {Path(bin_path).stat().st_size / 1024 / 1024:.2f} MB")
    print(f"✓ 内存占用: ~0 MB (memmap 按需加载)")

    return data


def initialize_weights(config):
    """初始化权重"""
    weights = {}
    weights['token_embeddings.weight'] = torch.randn(config["vocab_size"], config["d_model"]) * 0.02
    weights['position_embeddings.weight'] = torch.randn(config["context_length"], config["d_model"]) * 0.02

    for i in range(config['num_layers']):
        weights[f'layers.{i}.attn.q_proj.weight'] = torch.randn(config["d_model"], config["d_model"]) * 0.02
        weights[f'layers.{i}.attn.k_proj.weight'] = torch.randn(config["d_model"], config["d_model"]) * 0.02
        weights[f'layers.{i}.attn.v_proj.weight'] = torch.randn(config["d_model"], config["d_model"]) * 0.02
        weights[f'layers.{i}.attn.output_proj.weight'] = torch.randn(config["d_model"], config["d_model"]) * 0.02
        weights[f'layers.{i}.ln1.weight'] = torch.ones(config["d_model"])
        weights[f'layers.{i}.ln2.weight'] = torch.ones(config["d_model"])
        weights[f'layers.{i}.ffn.w1.weight'] = torch.randn(config["d_ff"], config["d_model"]) * 0.02
        weights[f'layers.{i}.ffn.w2.weight'] = torch.randn(config["d_model"], config["d_ff"]) * 0.02

    weights['ln_final.weight'] = torch.ones(config["d_model"])
    weights['lm_head.weight'] = torch.randn(config["vocab_size"], config["d_model"]) * 0.02

    for v in weights.values():
        v.requires_grad = True
    return weights


def train_step(weights, optimizer, train_data, config, device, iteration):
    """执行一步训练"""
    lr = run_get_lr_cosine_schedule(
        iteration, config["lr"], config["min_lr"],
        config["warmup_iters"], config["max_iters"]
    )
    optimizer.param_groups[0]['lr'] = lr

    # 注意：run_get_batch 会自动从 memmap 中采样
    # memmap 支持切片操作，不会加载整个数组
    inputs, labels = run_get_batch(
        train_data,  # 这是 memmap 对象
        config["batch_size"],
        config["context_length"],
        device
    )

    logits = run_transformer_lm(
        vocab_size=config["vocab_size"],
        context_length=config["context_length"],
        d_model=config["d_model"],
        num_layers=config["num_layers"],
        num_heads=config["num_heads"],
        d_ff=config["d_ff"],
        attn_pdrop=config["attn_pdrop"],
        residual_pdrop=config["residual_pdrop"],
        weights=weights,
        in_indices=inputs,
    )

    B, T, V = logits.shape
    loss = run_cross_entropy(logits.view(B*T, V), labels.view(B*T))

    optimizer.zero_grad()
    loss.backward()
    run_gradient_clipping(weights.values(), config['grad_clip'])
    optimizer.step()

    return loss.item(), lr


def evaluate(weights, val_data, config, device, num_batches=10):
    """验证评估"""
    total_loss = 0.0
    with torch.no_grad():
        for _ in range(num_batches):
            inputs, labels = run_get_batch(
                val_data,  # memmap 对象
                config["batch_size"],
                config["context_length"],
                device
            )
            logits = run_transformer_lm(
                vocab_size=config["vocab_size"],
                context_length=config["context_length"],
                d_model=config["d_model"],
                num_layers=config["num_layers"],
                num_heads=config["num_heads"],
                d_ff=config["d_ff"],
                attn_pdrop=config["attn_pdrop"],
                residual_pdrop=config["residual_pdrop"],
                weights=weights,
                in_indices=inputs,
            )
            B, T, V = logits.shape
            loss = run_cross_entropy(logits.view(B*T, V), labels.view(B*T))
            total_loss += loss.item()
    return total_loss / num_batches


def save_checkpoint(filepath, weights, optimizer, iteration):
    """保存检查点"""
    checkpoint = {
        'weights': {k: v.cpu() for k, v in weights.items()},
        'optimizer': optimizer.state_dict(),
        'iteration': iteration,
    }
    torch.save(checkpoint, filepath)
    print(f"✓ 检查点已保存: {filepath}")


def train_with_wandb(weights, optimizer, train_data, val_data, config, device):
    """完整训练循环"""

    # 初始化 wandb
    run = None
    if config.get('use_wandb', False):
        try:
            run = wandb.init(
                project=config.get('wandb_project', 'transformer-training'),
                name=config.get('wandb_run_name', 'memmap-training'),
                config=config
            )
            print(f"✓ Wandb: {run.url}")
        except Exception as e:
            print(f"⚠️  Wandb 失败: {e}")

    print("=" * 60)
    print("开始训练 (使用 memmap)")
    print("=" * 60)

    best_val_loss = float('inf')

    for iteration in range(config['max_iters']):
        loss, lr = train_step(weights, optimizer, train_data, config, device, iteration)

        if iteration % config['log_interval'] == 0:
            print(f"[Iter {iteration:5d}] Train Loss: {loss:.4f} | LR: {lr:.6e}")
            if run is not None:
                run.log({"train/loss": loss, "train/lr": lr, "iteration": iteration})

        if iteration % config['eval_interval'] == 0 or iteration == config['max_iters'] - 1:
            val_loss = evaluate(weights, val_data, config, device)
            print(f"[Iter {iteration:5d}] Val Loss: {val_loss:.4f}")

            if run is not None:
                run.log({"val/loss": val_loss, "iteration": iteration})

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                print(f"  ✓ 新最佳: {best_val_loss:.4f}")
                save_checkpoint('best_model.pt', weights, optimizer, iteration)

        if iteration % (config['eval_interval'] * 2) == 0 and iteration > 0:
            save_checkpoint(f'checkpoint_iter_{iteration}.pt', weights, optimizer, iteration)

    print("=" * 60)
    print(f"训练完成! 最佳验证 loss: {best_val_loss:.4f}")
    print("=" * 60)

    if run is not None:
        run.finish()


if __name__ == "__main__":
    print("=" * 60)
    print("高效训练脚本 - 使用 np.memmap")
    print("=" * 60)
    print()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"设备: {device}\n")

    # 配置
    config = {
        'vocab_size': 10000,
        'context_length': 256,
        'd_model': 512,
        'num_layers': 4,
        'num_heads': 16,
        'd_ff': 2048,
        'attn_pdrop': 0.1,
        'residual_pdrop': 0.1,
        'batch_size': 32,
        'max_iters': 5000,
        'lr': 3e-4,
        'min_lr': 3e-5,
        'warmup_iters': 500,
        'weight_decay': 0.1,
        'grad_clip': 1.0,
        'log_interval': 50,
        'eval_interval': 200,
        'use_wandb': True,
        'wandb_project': 'tinystories-gpt',
        'wandb_run_name': 'memmap-baseline',
    }

    print("配置:")
    print(f"  模型: {config['num_layers']}层 x {config['d_model']}维")
    print(f"  训练: {config['max_iters']}步 x batch{config['batch_size']}")
    print()

    # 使用 memmap 加载数据
    print("加载数据 (使用 memmap)...")
    print("-" * 60)

    preprocessed_dir = Path('/Users/xiaoxiaobo/CS336/assignment1/preprocessed_data')

    train_bin = preprocessed_dir / 'train.bin'
    val_bin = preprocessed_dir / 'valid.bin'

    if train_bin.exists() and val_bin.exists():
        # ✅ 使用预处理好的 .bin 文件 + memmap
        train_data = load_data_with_memmap(train_bin)
        val_data = load_data_with_memmap(val_bin)
        print()
    else:
        print(f"⚠️  预处理文件不存在")
        print(f"   请先运行: python preprocess_data.py")
        print(f"   或者使用虚拟数据测试\n")

        # 使用虚拟数据
        print("使用虚拟数据代替...")
        train_data = np.random.randint(0, config['vocab_size'], size=500000, dtype=np.int32)
        val_data = np.random.randint(0, config['vocab_size'], size=100000, dtype=np.int32)
        print(f"✓ 训练: {len(train_data):,} tokens")
        print(f"✓ 验证: {len(val_data):,} tokens")
        print()

    # 初始化模型
    print("初始化模型...")
    weights = initialize_weights(config)
    print(f"✓ 参数量: {sum(p.numel() for p in weights.values()):,}\n")

    # 优化器
    optimizer = AdamW(
        weights.values(),
        lr=config['lr'],
        betas=(0.9, 0.98),
        weight_decay=config['weight_decay']
    )
    print("✓ 优化器已创建\n")

    # 开始训练
    train_with_wandb(weights, optimizer, train_data, val_data, config, device)

    print("\n✅ 训练完成!")
