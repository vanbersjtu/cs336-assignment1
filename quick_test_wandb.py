#!/usr/bin/env python3
"""
快速测试版训练脚本 - 验证 wandb 集成
"""

import numpy as np
import torch
import sys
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
    lr = run_get_lr_cosine_schedule(iteration, config["lr"], config["min_lr"],
                                     config["warmup_iters"], config["max_iters"])
    optimizer.param_groups[0]['lr'] = lr

    inputs, labels = run_get_batch(train_data, config["batch_size"],
                                    config["context_length"], device)

    logits = run_transformer_lm(
        vocab_size=config["vocab_size"], context_length=config["context_length"],
        d_model=config["d_model"], num_layers=config["num_layers"],
        num_heads=config["num_heads"], d_ff=config["d_ff"],
        attn_pdrop=config["attn_pdrop"], residual_pdrop=config["residual_pdrop"],
        weights=weights, in_indices=inputs,
    )

    B, T, V = logits.shape
    loss = run_cross_entropy(logits.view(B*T, V), labels.view(B*T))

    optimizer.zero_grad()
    loss.backward()
    run_gradient_clipping(weights.values(), config['grad_clip'])
    optimizer.step()

    return loss.item(), lr

def evaluate(weights, val_data, config, device, num_batches=5):
    """验证评估"""
    total_loss = 0.0
    with torch.no_grad():
        for _ in range(num_batches):
            inputs, labels = run_get_batch(val_data, config["batch_size"],
                                          config["context_length"], device)
            logits = run_transformer_lm(
                vocab_size=config["vocab_size"], context_length=config["context_length"],
                d_model=config["d_model"], num_layers=config["num_layers"],
                num_heads=config["num_heads"], d_ff=config["d_ff"],
                attn_pdrop=config["attn_pdrop"], residual_pdrop=config["residual_pdrop"],
                weights=weights, in_indices=inputs,
            )
            B, T, V = logits.shape
            loss = run_cross_entropy(logits.view(B*T, V), labels.view(B*T))
            total_loss += loss.item()
    return total_loss / num_batches

if __name__ == "__main__":
    print("=" * 60)
    print("快速测试版 - Wandb 集成验证")
    print("=" * 60)

    device = 'cpu'

    # 小模型配置
    config = {
        'vocab_size': 1000,
        'context_length': 64,
        'd_model': 128,
        'num_layers': 2,
        'num_heads': 4,
        'd_ff': 512,
        'attn_pdrop': 0.1,
        'residual_pdrop': 0.1,
        'batch_size': 4,
        'max_iters': 100,
        'lr': 3e-4,
        'min_lr': 3e-5,
        'warmup_iters': 10,
        'weight_decay': 0.1,
        'grad_clip': 1.0,
        'log_interval': 10,
        'eval_interval': 20,
    }

    print(f"配置: {config['num_layers']}层 x {config['d_model']}维")
    print(f"训练: {config['max_iters']}步\n")

    # 虚拟数据
    train_data = np.random.randint(0, config['vocab_size'], size=10000, dtype=np.int32)
    val_data = np.random.randint(0, config['vocab_size'], size=2000, dtype=np.int32)
    print(f"数据: {len(train_data)} 训练 / {len(val_data)} 验证\n")

    # 初始化模型
    weights = initialize_weights(config)
    print(f"参数量: {sum(p.numel() for p in weights.values()):,}\n")

    # 优化器
    optimizer = AdamW(weights.values(), lr=config['lr'],
                     betas=(0.9, 0.98), weight_decay=config['weight_decay'])

    # 初始化 wandb
    run = wandb.init(
        project='tinystories-gpt',
        name='quick-test',
        config=config
    )
    print(f"\n✓ Wandb: {run.url}\n")

    print("=" * 60)
    print("开始训练")
    print("=" * 60)

    best_val_loss = float('inf')

    for iteration in range(config['max_iters']):
        loss, lr = train_step(weights, optimizer, train_data, config, device, iteration)

        if iteration % config['log_interval'] == 0:
            print(f"[Iter {iteration:3d}] Train Loss: {loss:.4f} | LR: {lr:.6e}")
            wandb.log({"train/loss": loss, "train/lr": lr, "iteration": iteration})

        if iteration % config['eval_interval'] == 0 or iteration == config['max_iters'] - 1:
            val_loss = evaluate(weights, val_data, config, device)
            print(f"[Iter {iteration:3d}] Val Loss: {val_loss:.4f}")
            wandb.log({"val/loss": val_loss, "iteration": iteration})

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                print(f"  ✓ 新最佳: {best_val_loss:.4f}")

    print("\n" + "=" * 60)
    print(f"训练完成! 最佳验证 loss: {best_val_loss:.4f}")
    print("=" * 60)

    wandb.finish()
    print("\n✓ Wandb 会话结束")
    print(f"✓ 查看结果: {run.url}")
