#!/usr/bin/env python3
"""
函数式训练循环 - 完全使用adapters中的函数
不使用 nn.Module，而是直接管理权重字典
"""

import numpy as np
import torch
import sys
from pathlib import Path

sys.path.insert(0, '/Users/xiaoxiaobo/CS336/assignment1/spring2024-assignment1-basics')

from tests.adapters import (
    run_get_batch,
    run_transformer_lm,
    run_cross_entropy,
    run_gradient_clipping,
    AdamW,
    run_get_lr_cosine_schedule,
)

# ============================================
# 1. 初始化权重字典（替代创建 model 对象）
# ============================================

def initialize_weights(config, device='cpu'):
    """
    初始化Transformer的所有权重

    返回一个字典，键是权重名称，值是张量
    这个字典就是"模型"，替代了 model 对象
    """
    weights = {}

    # Token和位置嵌入
    weights['token_embeddings.weight'] = torch.randn(
        config['vocab_size'], config['d_model'], device=device
    ) * 0.02

    weights['position_embeddings.weight'] = torch.randn(
        config['context_length'], config['d_model'], device=device
    ) * 0.02

    # 每一层的权重
    for i in range(config['num_layers']):
        # 注意力权重
        weights[f'layers.{i}.attn.q_proj.weight'] = torch.randn(
            config['d_model'], config['d_model'], device=device
        ) * 0.02

        weights[f'layers.{i}.attn.k_proj.weight'] = torch.randn(
            config['d_model'], config['d_model'], device=device
        ) * 0.02

        weights[f'layers.{i}.attn.v_proj.weight'] = torch.randn(
            config['d_model'], config['d_model'], device=device
        ) * 0.02

        weights[f'layers.{i}.attn.output_proj.weight'] = torch.randn(
            config['d_model'], config['d_model'], device=device
        ) * 0.02

        # LayerNorm权重
        weights[f'layers.{i}.ln1.weight'] = torch.ones(
            config['d_model'], device=device
        )

        weights[f'layers.{i}.ln2.weight'] = torch.ones(
            config['d_model'], device=device
        )

        # FFN权重
        weights[f'layers.{i}.ffn.w1.weight'] = torch.randn(
            config['d_ff'], config['d_model'], device=device
        ) * 0.02

        weights[f'layers.{i}.ffn.w2.weight'] = torch.randn(
            config['d_model'], config['d_ff'], device=device
        ) * 0.02

    # 最终LayerNorm和输出层
    weights['ln_final.weight'] = torch.ones(config['d_model'], device=device)

    weights['lm_head.weight'] = torch.randn(
        config['vocab_size'], config['d_model'], device=device
    ) * 0.02

    # 设置 requires_grad
    for key in weights:
        weights[key].requires_grad = True

    return weights

# ============================================
# 2. 前向传播函数
# ============================================

def forward(weights, inputs, config):
    """
    前向传播 - 使用 run_transformer_lm

    Args:
        weights: 权重字典（替代 model）
        inputs: 输入token IDs
        config: 配置字典

    Returns:
        logits: 输出预测
    """
    logits = run_transformer_lm(
        vocab_size=config['vocab_size'],
        context_length=config['context_length'],
        d_model=config['d_model'],
        num_layers=config['num_layers'],
        num_heads=config['num_heads'],
        d_ff=config['d_ff'],
        attn_pdrop=config['attn_pdrop'],
        residual_pdrop=config['residual_pdrop'],
        weights=weights,  # ← 传入权重字典
        in_indices=inputs
    )
    return logits

# ============================================
# 3. 保存和加载检查点
# ============================================

def save_checkpoint(filepath, weights, optimizer, iteration):
    """
    保存检查点 - 函数式版本

    Args:
        filepath: 保存路径
        weights: 权重字典（替代 model）
        optimizer: 优化器
        iteration: 迭代次数
    """
    checkpoint = {
        'weights': {k: v.cpu() for k, v in weights.items()},  # 保存权重
        'optimizer': optimizer.state_dict(),                   # 保存优化器状态
        'iteration': iteration
    }
    torch.save(checkpoint, filepath)
    print(f"✓ Checkpoint saved to {filepath}")


def load_checkpoint(filepath, weights, optimizer, device='cpu'):
    """
    加载检查点 - 函数式版本

    Args:
        filepath: 检查点路径
        weights: 权重字典（要更新）
        optimizer: 优化器（要更新）
        device: 设备

    Returns:
        int: 恢复的迭代次数
    """
    checkpoint = torch.load(filepath, map_location=device)

    # 加载权重
    for key, value in checkpoint['weights'].items():
        weights[key].data = value.to(device)

    # 加载优化器状态
    optimizer.load_state_dict(checkpoint['optimizer'])

    iteration = checkpoint['iteration']
    print(f"✓ Checkpoint loaded from {filepath}, resuming from iteration {iteration}")
    return iteration

# ============================================
# 4. 训练一步
# ============================================

def train_step(weights, optimizer, inputs, labels, config):
    """
    执行一步训练

    Args:
        weights: 权重字典（替代 model）
        optimizer: 优化器
        inputs: 输入数据
        labels: 标签
        config: 配置

    Returns:
        float: 损失值
    """
    # 前向传播
    logits = forward(weights, inputs, config)

    # 计算损失
    B, T, V = logits.shape
    loss = run_cross_entropy(
        inputs=logits.view(B*T, V),
        targets=labels.view(B*T)
    )

    # 反向传播
    optimizer.zero_grad()
    loss.backward()

    # 梯度裁剪
    run_gradient_clipping(
        parameters=weights.values(),  # ← 注意：传入权重的values()
        max_l2_norm=config['grad_clip']
    )

    # 参数更新
    optimizer.step()

    return loss.item()

# ============================================
# 5. 评估函数
# ============================================

def evaluate(weights, val_data, config, device, num_batches=10):
    """
    在验证集上评估

    Args:
        weights: 权重字典（替代 model）
        val_data: 验证数据
        config: 配置
        device: 设备
        num_batches: 评估批次数

    Returns:
        float: 平均验证损失
    """
    total_loss = 0.0

    # 保存当前的 requires_grad 状态
    original_requires_grad = {k: v.requires_grad for k, v in weights.items()}

    # 禁用梯度计算
    for v in weights.values():
        v.requires_grad = False

    with torch.no_grad():
        for _ in range(num_batches):
            inputs, labels = run_get_batch(
                dataset=val_data,
                batch_size=config['batch_size'],
                context_length=config['context_length'],
                device=device
            )

            logits = forward(weights, inputs, config)
            B, T, V = logits.shape
            loss = run_cross_entropy(
                inputs=logits.view(B*T, V),
                targets=labels.view(B*T)
            )
            total_loss += loss.item()

    # 恢复 requires_grad 状态
    for k, v in weights.items():
        v.requires_grad = original_requires_grad[k]

    return total_loss / num_batches

# ============================================
# 6. 主训练函数
# ============================================

def train(weights, optimizer, train_data, val_data, config, device):
    """
    主训练循环 - 函数式版本

    Args:
        weights: 权重字典（替代 model）
        optimizer: 优化器
        train_data: 训练数据
        val_data: 验证数据
        config: 配置
        device: 设备
    """
    print("=" * 60)
    print("函数式训练循环 - 使用 run_transformer_lm")
    print("=" * 60)

    for iteration in range(config['max_iters']):

        # 学习率调度
        lr = run_get_lr_cosine_schedule(
            it=iteration,
            max_learning_rate=config['lr'],
            min_learning_rate=config['min_lr'],
            warmup_iters=config['warmup_iters'],
            cosine_cycle_iters=config['max_iters']
        )
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        # 获取数据
        inputs, labels = run_get_batch(
            dataset=train_data,
            batch_size=config['batch_size'],
            context_length=config['context_length'],
            device=device
        )

        # 训练一步
        loss = train_step(
            weights=weights,
            optimizer=optimizer,
            inputs=inputs,
            labels=labels,
            config=config
        )

        # 日志
        if iteration % config['log_interval'] == 0 or iteration == 0:
            print(f"Iter {iteration:4d} | Loss: {loss:.4f} | LR: {lr:.6f}")

        # 验证
        if iteration % config['eval_interval'] == 0:
            val_loss = evaluate(
                weights=weights,
                val_data=val_data,
                config=config,
                device=device
            )
            print(f"  → Val Loss: {val_loss:.4f}")

        # 保存检查点
        if iteration % 1000 == 0 and iteration > 0:
            save_checkpoint(
                filepath=f'checkpoint_functional_{iteration}.pt',
                weights=weights,
                optimizer=optimizer,
                iteration=iteration
            )

    print("=" * 60)
    print("训练完成!")
    print("=" * 60)

# ============================================
# 7. 主程序
# ============================================

def main():
    # 配置
    config = {
        'vocab_size': 1000,
        'context_length': 64,
        'batch_size': 8,
        'd_model': 128,
        'num_layers': 2,  # 小模型，快速测试
        'num_heads': 4,
        'd_ff': 512,
        'attn_pdrop': 0.1,
        'residual_pdrop': 0.1,
        'max_iters': 200,
        'lr': 3e-4,
        'min_lr': 3e-5,
        'warmup_iters': 20,
        'weight_decay': 0.1,
        'grad_clip': 1.0,
        'log_interval': 20,
        'eval_interval': 50,
    }

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")

    # 创建虚拟数据
    train_data = np.random.randint(0, config['vocab_size'], size=5000, dtype=np.uint16)
    val_data = np.random.randint(0, config['vocab_size'], size=1000, dtype=np.uint16)

    # ========== 关键：初始化权重字典（替代创建 model 对象）==========
    print("\n初始化权重...")
    weights = initialize_weights(config, device=device)

    # 统计参数量
    num_params = sum(p.numel() for p in weights.values())
    print(f"模型参数量: {num_params:,}")

    # ========== 创建优化器 ==========
    # 注意：传入 weights.values() 而不是 model.parameters()
    optimizer = AdamW(
        weights.values(),  # ← 传入所有权重张量
        lr=config['lr'],
        weight_decay=config['weight_decay']
    )

    # ========== 可选：从检查点恢复 ==========
    start_iter = 0
    checkpoint_path = 'checkpoint_functional_100.pt'
    if Path(checkpoint_path).exists():
        start_iter = load_checkpoint(
            filepath=checkpoint_path,
            weights=weights,      # ← 传入权重字典
            optimizer=optimizer,
            device=device
        )
        print(f"从迭代 {start_iter} 恢复训练\n")

    # ========== 训练 ==========
    train(
        weights=weights,      # ← 传入权重字典（替代 model）
        optimizer=optimizer,
        train_data=train_data,
        val_data=val_data,
        config=config,
        device=device
    )

    # ========== 保存最终模型 ==========
    save_checkpoint(
        filepath='final_model_functional.pt',
        weights=weights,
        optimizer=optimizer,
        iteration=config['max_iters']
    )

    print("\n✅ 所有步骤完成!")
    print("\n对比:")
    print("  • 面向对象方式: 使用 model 对象")
    print("  • 函数式方式:   使用 weights 字典 ← 我们现在的方式")

if __name__ == '__main__':
    main()
