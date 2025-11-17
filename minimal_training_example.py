#!/usr/bin/env python3
"""
最小训练循环示例 - 用于学习和测试

这个脚本展示了如何把adapters中的所有组件组装成一个可运行的训练循环。
使用小数据和小模型，方便快速测试和理解。
"""

import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
import sys

# 添加adapters路径
sys.path.insert(0, '/Users/xiaoxiaobo/CS336/assignment1/spring2024-assignment1-basics')

from tests.adapters import (
    run_get_batch,
    run_cross_entropy,
    run_gradient_clipping,
    AdamW,
    run_get_lr_cosine_schedule,
    run_save_checkpoint,
    run_load_checkpoint,
)

# ============================================
# 1. 简单的Transformer模型定义
# ============================================

class SimpleLM(nn.Module):
    """超简单的语言模型，用于演示训练循环"""

    def __init__(self, vocab_size, d_model, context_length):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(context_length, d_model)
        self.ln = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids):
        B, T = input_ids.shape

        # 嵌入
        tok_emb = self.token_emb(input_ids)
        pos = torch.arange(0, T, device=input_ids.device)
        pos_emb = self.pos_emb(pos)

        # 简单处理
        x = tok_emb + pos_emb
        x = self.ln(x)
        logits = self.lm_head(x)

        return logits

# ============================================
# 2. 创建虚拟数据集(用于测试)
# ============================================

def create_dummy_data(num_tokens=10000, vocab_size=1000):
    """创建一个小的虚拟数据集用于测试"""
    data = np.random.randint(0, vocab_size, size=num_tokens, dtype=np.uint16)
    return data

# ============================================
# 3. 训练函数
# ============================================

def train():
    print("=" * 60)
    print("最小训练循环示例")
    print("=" * 60)

    # ------------------------
    # 配置参数
    # ------------------------
    config = {
        # 数据参数
        'vocab_size': 1000,
        'context_length': 64,
        'batch_size': 8,

        # 模型参数
        'd_model': 128,

        # 训练参数
        'max_iters': 500,
        'lr': 3e-4,
        'min_lr': 3e-5,
        'warmup_iters': 50,
        'weight_decay': 0.1,
        'grad_clip': 1.0,

        # 日志参数
        'log_interval': 50,
        'eval_interval': 100,
    }

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n使用设备: {device}")

    # ------------------------
    # 准备数据
    # ------------------------
    print("\n创建虚拟数据集...")
    train_data = create_dummy_data(num_tokens=5000, vocab_size=config['vocab_size'])
    val_data = create_dummy_data(num_tokens=1000, vocab_size=config['vocab_size'])
    print(f"训练集: {len(train_data)} tokens")
    print(f"验证集: {len(val_data)} tokens")

    # ------------------------
    # 创建模型
    # ------------------------
    print("\n创建模型...")
    model = SimpleLM(
        vocab_size=config['vocab_size'],
        d_model=config['d_model'],
        context_length=config['context_length']
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {num_params:,}")

    # ------------------------
    # 创建优化器
    # ------------------------
    optimizer = AdamW(
        model.parameters(),
        lr=config['lr'],
        weight_decay=config['weight_decay']
    )

    # ------------------------
    # 主训练循环
    # ------------------------
    print("\n开始训练...")
    print("-" * 60)

    for iteration in range(config['max_iters']):

        # Step 1: 学习率调度
        lr = run_get_lr_cosine_schedule(
            it=iteration,
            max_learning_rate=config['lr'],
            min_learning_rate=config['min_lr'],
            warmup_iters=config['warmup_iters'],
            cosine_cycle_iters=config['max_iters']
        )
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        # Step 2: 获取训练批次
        model.train()
        inputs, labels = run_get_batch(
            dataset=train_data,
            batch_size=config['batch_size'],
            context_length=config['context_length'],
            device=device
        )

        # Step 3: 前向传播
        logits = model(inputs)

        # Step 4: 计算损失
        B, T, V = logits.shape
        loss = run_cross_entropy(
            inputs=logits.view(B*T, V),
            targets=labels.view(B*T)
        )

        # Step 5: 反向传播
        optimizer.zero_grad()
        loss.backward()

        # Step 6: 梯度裁剪
        run_gradient_clipping(
            parameters=model.parameters(),
            max_l2_norm=config['grad_clip']
        )

        # Step 7: 参数更新
        optimizer.step()

        # Step 8: 日志记录
        if iteration % config['log_interval'] == 0 or iteration == 0:
            print(f"Iter {iteration:4d} | Loss: {loss.item():.4f} | LR: {lr:.6f}")

        # Step 9: 验证
        if iteration % config['eval_interval'] == 0:
            val_loss = evaluate(model, val_data, config, device)
            print(f"  → Val Loss: {val_loss:.4f}")

    print("-" * 60)
    print("训练完成!")

    # ------------------------
    # 保存最终模型
    # ------------------------
    print("\n保存模型...")
    checkpoint_dir = Path('checkpoints')
    checkpoint_dir.mkdir(exist_ok=True)

    save_path = checkpoint_dir / 'final_model.pt'
    run_save_checkpoint(
        model=model,
        optimizer=optimizer,
        iteration=config['max_iters'],
        out=str(save_path)
    )
    print(f"模型已保存到: {save_path}")

    return model

# ============================================
# 4. 评估函数
# ============================================

def evaluate(model, val_data, config, device, num_batches=10):
    """在验证集上评估"""
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for _ in range(num_batches):
            inputs, labels = run_get_batch(
                dataset=val_data,
                batch_size=config['batch_size'],
                context_length=config['context_length'],
                device=device
            )

            logits = model(inputs)
            B, T, V = logits.shape
            loss = run_cross_entropy(
                inputs=logits.view(B*T, V),
                targets=labels.view(B*T)
            )
            total_loss += loss.item()

    model.train()
    return total_loss / num_batches

# ============================================
# 5. 演示如何加载检查点
# ============================================

def demo_load_checkpoint():
    """演示如何从检查点恢复训练"""
    print("\n" + "=" * 60)
    print("演示: 从检查点加载")
    print("=" * 60)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 重新创建模型
    model = SimpleLM(
        vocab_size=1000,
        d_model=128,
        context_length=64
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=3e-4)

    # 加载检查点
    checkpoint_path = 'checkpoints/final_model.pt'
    if Path(checkpoint_path).exists():
        iteration = run_load_checkpoint(
            src=checkpoint_path,
            model=model,
            optimizer=optimizer
        )
        print(f"成功加载检查点,恢复到迭代: {iteration}")
    else:
        print(f"检查点不存在: {checkpoint_path}")

# ============================================
# 6. 主程序
# ============================================

if __name__ == '__main__':
    # 训练模型
    model = train()

    # 演示加载
    demo_load_checkpoint()

    print("\n✅ 所有步骤完成!")
    print("\n下一步:")
    print("1. 修改配置参数,尝试不同的超参数")
    print("2. 用真实数据替换虚拟数据")
    print("3. 使用完整的Transformer模型")
    print("4. 添加Weights & Biases日志记录")
