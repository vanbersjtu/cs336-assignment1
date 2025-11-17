#!/usr/bin/env python3
"""
修复后的完整训练脚本 - 带 wandb 支持
解决了原 notebook 中的所有问题
"""

import numpy as np
import torch
import sys
from pathlib import Path
import wandb

# 添加 adapters 路径
sys.path.insert(0, '/Users/xiaoxiaobo/CS336/assignment1/spring2024-assignment1-basics')

from tests.adapters import (
    run_get_batch,
    run_transformer_lm,
    run_cross_entropy,
    AdamW,
    run_gradient_clipping,
    run_get_lr_cosine_schedule,
    BPETokenizer
)

# ============================================================
# 辅助函数定义
# ============================================================

def initialize_weights(config, device='cpu'):
    """初始化 Transformer 权重字典"""
    weights = {}

    # Token & Position Embeddings
    weights['token_embeddings.weight'] = torch.randn(config["vocab_size"], config["d_model"]) * 0.02
    weights['position_embeddings.weight'] = torch.randn(config["context_length"], config["d_model"]) * 0.02

    # 每层的权重
    for i in range(config['num_layers']):
        weights[f'layers.{i}.attn.q_proj.weight'] = torch.randn(config["d_model"], config["d_model"]) * 0.02
        weights[f'layers.{i}.attn.k_proj.weight'] = torch.randn(config["d_model"], config["d_model"]) * 0.02
        weights[f'layers.{i}.attn.v_proj.weight'] = torch.randn(config["d_model"], config["d_model"]) * 0.02
        weights[f'layers.{i}.attn.output_proj.weight'] = torch.randn(config["d_model"], config["d_model"]) * 0.02

        weights[f'layers.{i}.ln1.weight'] = torch.ones(config["d_model"])
        weights[f'layers.{i}.ln2.weight'] = torch.ones(config["d_model"])

        weights[f'layers.{i}.ffn.w1.weight'] = torch.randn(config["d_ff"], config["d_model"]) * 0.02
        weights[f'layers.{i}.ffn.w2.weight'] = torch.randn(config["d_model"], config["d_ff"]) * 0.02

    # 输出层
    weights['ln_final.weight'] = torch.ones(config["d_model"])
    weights['lm_head.weight'] = torch.randn(config["vocab_size"], config["d_model"]) * 0.02

    # 设置 requires_grad
    for v in weights.values():
        v.requires_grad = True

    return weights


def train_step(weights, optimizer, train_data, config, device, iteration):
    """执行一步训练"""
    # 学习率调度
    lr = run_get_lr_cosine_schedule(
        iteration,
        config["lr"],
        config["min_lr"],
        config["warmup_iters"],
        config["max_iters"]
    )
    optimizer.param_groups[0]['lr'] = lr

    # 获取数据
    inputs, labels = run_get_batch(
        train_data,
        config["batch_size"],
        config["context_length"],
        device
    )

    # 前向传播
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

    # 计算损失
    B, T, V = logits.shape
    logits_flat = logits.view(B * T, V)
    labels_flat = labels.view(B * T)
    loss = run_cross_entropy(logits_flat, labels_flat)

    # 反向传播
    optimizer.zero_grad()
    loss.backward()

    # 梯度裁剪
    run_gradient_clipping(weights.values(), config['grad_clip'])

    # 参数更新
    optimizer.step()

    return loss.item(), lr


def evaluate(weights, val_data, config, device, num_batches=10):
    """在验证集上评估"""
    total_loss = 0.0

    with torch.no_grad():
        for i in range(num_batches):
            inputs, labels = run_get_batch(
                val_data,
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
            logits = logits.view(B * T, V)
            labels = labels.view(B * T)
            loss = run_cross_entropy(logits, labels)
            total_loss += loss.item()

    return total_loss / num_batches


def save_checkpoint(filepath, weights, optimizer, iteration):
    """保存检查点 - 修复了参数顺序"""
    checkpoint = {
        'weights': {k: v.cpu() for k, v in weights.items()},
        'optimizer': optimizer.state_dict(),
        'iteration': iteration,
    }
    torch.save(checkpoint, filepath)
    print(f"✓ 检查点已保存: {filepath}")


def train_with_wandb(weights, optimizer, train_data, val_data, config, device, tokenizer=None):
    """完整训练循环 - 修复版"""

    # 初始化 wandb
    run = None
    if config.get('use_wandb', False):
        try:
            run = wandb.init(
                project=config.get('wandb_project', 'transformer-training'),
                name=config.get('wandb_run_name', 'baseline'),
                config=config
            )
            print(f"✓ Wandb 已初始化: {run.url}")
        except Exception as e:
            print(f"⚠️  Wandb 初始化失败: {e}")
            print("   继续训练但不记录到 wandb")
    else:
        print("ℹ️  未启用 wandb")

    print("=" * 60)
    print("开始训练")
    print("=" * 60)

    best_val_loss = float('inf')

    # 主训练循环
    for iteration in range(config['max_iters']):

        # 训练一步
        loss, lr = train_step(weights, optimizer, train_data, config, device, iteration)

        # 日志记录
        if iteration % config['log_interval'] == 0:
            print(f"[Iter {iteration:5d}] Train Loss: {loss:.4f} | LR: {lr:.6e}")

            if run is not None:
                run.log({
                    "train/loss": loss,
                    "train/lr": lr,
                    "iteration": iteration
                })

        # 验证评估
        if iteration % config['eval_interval'] == 0 or iteration == config['max_iters'] - 1:
            val_loss = evaluate(weights, val_data, config, device)
            print(f"[Iter {iteration:5d}] Val Loss: {val_loss:.4f}")

            if run is not None:
                run.log({
                    "val/loss": val_loss,
                    "iteration": iteration
                })

            # 保存最佳模型
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                print(f"  ✓ 新的最佳验证 loss: {best_val_loss:.4f}")
                save_checkpoint('best_model.pt', weights, optimizer, iteration)

        # 定期保存检查点
        if iteration % (config['eval_interval'] * 2) == 0 and iteration > 0:
            save_checkpoint(f'checkpoint_iter_{iteration}.pt', weights, optimizer, iteration)

    print("=" * 60)
    print("训练完成！")
    print(f"最佳验证 loss: {best_val_loss:.4f}")
    print("=" * 60)

    if run is not None:
        run.finish()
        print("✓ Wandb 会话已结束")


# ============================================================
# 主程序
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("修复后的训练脚本")
    print("=" * 60)

    # 设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}\n")

    # 配置
    config = {
        # 模型超参数
        'vocab_size': 10000,
        'context_length': 256,
        'd_model': 512,
        'num_layers': 4,
        'num_heads': 16,
        'd_ff': 2048,
        'attn_pdrop': 0.1,
        'residual_pdrop': 0.1,

        # 训练超参数
        'batch_size': 8,
        'max_iters': 500,  # 先用少量迭代测试
        'lr': 3e-4,
        'min_lr': 3e-5,
        'warmup_iters': 50,
        'weight_decay': 0.1,
        'grad_clip': 1.0,

        # 日志超参数
        'log_interval': 20,
        'eval_interval': 50,

        # Wandb 配置
        'use_wandb': True,
        'wandb_project': 'tinystories-gpt',
        'wandb_run_name': 'fixed-baseline',
    }

    print("配置:")
    print(f"  模型: {config['num_layers']}层 x {config['d_model']}维")
    print(f"  训练: {config['max_iters']}步 x batch{config['batch_size']}")
    print()

    # 加载 tokenizer
    print("加载 tokenizer...")
    try:
        tokenizer = BPETokenizer.from_files(
            '/Users/xiaoxiaobo/CS336/assignment1/spring2024-assignment1-basics/vocab.tsv',
            '/Users/xiaoxiaobo/CS336/assignment1/spring2024-assignment1-basics/merges.txt',
            special_tokens=['<|endoftext|>']
        )
        print(f"✓ Tokenizer 已加载，词表大小: {len(tokenizer.vocab)}\n")
    except Exception as e:
        print(f"❌ Tokenizer 加载失败: {e}")
        print("   使用虚拟数据代替")
        tokenizer = None

    # 加载数据
    print("加载数据...")
    if tokenizer is not None:
        try:
            train_data_path = '/Users/xiaoxiaobo/CS336/assignment1/spring2024-assignment1-basics/data/TinyStoriesV2-GPT4-train.txt'
            val_data_path = '/Users/xiaoxiaobo/CS336/assignment1/spring2024-assignment1-basics/data/TinyStoriesV2-GPT4-valid.txt'

            # 读取文本文件并 tokenize
            with open(train_data_path, 'r', encoding='utf-8') as f:
                train_text = f.read()
            with open(val_data_path, 'r', encoding='utf-8') as f:
                val_text = f.read()

            real_train_data = np.array(tokenizer.encode(train_text), dtype=np.int32)
            real_val_data = np.array(tokenizer.encode(val_text), dtype=np.int32)

            print(f"✓ 训练数据: {len(real_train_data):,} tokens")
            print(f"✓ 验证数据: {len(real_val_data):,} tokens\n")
        except Exception as e:
            print(f"❌ 真实数据加载失败: {e}")
            print("   使用虚拟数据代替")
            real_train_data = np.random.randint(0, config['vocab_size'], size=50000, dtype=np.int32)
            real_val_data = np.random.randint(0, config['vocab_size'], size=10000, dtype=np.int32)
    else:
        # 使用虚拟数据
        print("使用虚拟数据")
        real_train_data = np.random.randint(0, config['vocab_size'], size=50000, dtype=np.int32)
        real_val_data = np.random.randint(0, config['vocab_size'], size=10000, dtype=np.int32)
        print(f"✓ 训练数据: {len(real_train_data):,} tokens")
        print(f"✓ 验证数据: {len(real_val_data):,} tokens\n")

    # 初始化模型
    print("初始化模型...")
    weights = initialize_weights(config, device)
    num_params = sum(p.numel() for p in weights.values())
    print(f"✓ 模型参数量: {num_params:,}\n")

    # 创建优化器
    print("创建优化器...")
    optimizer = AdamW(
        weights.values(),
        lr=config['lr'],
        betas=(0.9, 0.98),
        eps=1e-9,
        weight_decay=config['weight_decay']
    )
    print(f"✓ 优化器创建完成\n")

    # 开始训练
    print("=" * 60)
    print("准备开始训练...")
    print("=" * 60)
    print()

    train_with_wandb(
        weights=weights,
        optimizer=optimizer,
        train_data=real_train_data,
        val_data=real_val_data,
        config=config,
        device=device,
        tokenizer=tokenizer
    )

    print("\n✅ 训练脚本执行完毕！")
    print("\n查看 wandb 结果:")
    print("  1. 访问 https://wandb.ai")
    print("  2. 进入项目 'tinystories-gpt'")
    print("  3. 查看运行 'fixed-baseline'")
