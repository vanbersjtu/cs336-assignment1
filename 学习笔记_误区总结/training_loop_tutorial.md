# Training Loop 完整教程 - 从零开始理解

## 📚 目录
1. [整体架构理解](#1-整体架构理解)
2. [训练循环的核心组件](#2-训练循环的核心组件)
3. [Step-by-Step 实现](#3-step-by-step-实现)
4. [完整代码示例](#4-完整代码示例)
5. [常见问题解答](#5-常见问题解答)

---

## 1. 整体架构理解

### 1.1 训练循环的"大图景"

想象训练循环就像一个**工厂流水线**：

```
原材料(数据) → 加工(前向传播) → 质检(计算损失) → 改进(反向传播) → 调整(优化器更新) → 重复
```

具体对应：
```python
for iteration in range(max_iters):
    # 1. 获取数据批次
    inputs, labels = get_batch(dataset, batch_size, context_length, device)

    # 2. 前向传播(模型预测)
    logits = model(inputs)  # shape: (batch_size, seq_len, vocab_size)

    # 3. 计算损失
    loss = criterion(logits, labels)

    # 4. 反向传播(计算梯度)
    loss.backward()

    # 5. 梯度裁剪(防止梯度爆炸)
    gradient_clipping(model.parameters(), max_norm)

    # 6. 优化器更新参数
    optimizer.step()

    # 7. 清零梯度(为下次迭代准备)
    optimizer.zero_grad()
```

---

## 2. 训练循环的核心组件

### 2.1 组件清单

| 组件 | 作用 | 来自adapters的函数 |
|------|------|-------------------|
| **数据加载器** | 提供训练批次 | `run_get_batch` |
| **模型** | 执行前向传播 | `run_transformer_lm` (或封装的类) |
| **损失函数** | 评估预测质量 | `run_cross_entropy` |
| **优化器** | 更新参数 | `AdamW` 类 |
| **学习率调度器** | 动态调整学习率 | `run_get_lr_cosine_schedule` |
| **梯度裁剪** | 防止梯度爆炸 | `run_gradient_clipping` |
| **检查点** | 保存/恢复训练 | `run_save_checkpoint`, `run_load_checkpoint` |

### 2.2 数据流动图

```
                    ┌─────────────────┐
                    │   Dataset       │
                    │  (numpy array)  │
                    └────────┬────────┘
                             │
                    ┌────────▼────────┐
                    │  run_get_batch  │
                    │ (采样batch)     │
                    └────────┬────────┘
                             │
              ┌──────────────┴──────────────┐
              │                             │
       ┌──────▼──────┐            ┌────────▼────────┐
       │   inputs    │            │     labels      │
       │ (batch, seq)│            │   (batch, seq)  │
       └──────┬──────┘            └────────┬────────┘
              │                             │
       ┌──────▼──────────────┐              │
       │ run_transformer_lm  │              │
       │   (模型前向)        │              │
       └──────┬──────────────┘              │
              │                             │
       ┌──────▼─────────┐                   │
       │    logits      │                   │
       │(batch,seq,vocab)◄──────────────────┘
       └──────┬─────────┘
              │
       ┌──────▼──────────┐
       │run_cross_entropy│
       │  (计算损失)     │
       └──────┬──────────┘
              │
       ┌──────▼──────┐
       │    loss     │
       │  (标量)     │
       └──────┬──────┘
              │
       ┌──────▼──────────┐
       │ loss.backward() │
       │  (计算梯度)     │
       └──────┬──────────┘
              │
       ┌──────▼─────────────────┐
       │run_gradient_clipping   │
       │  (裁剪梯度)            │
       └──────┬─────────────────┘
              │
       ┌──────▼──────────┐
       │ optimizer.step()│
       │  (更新参数)     │
       └─────────────────┘
```

---

## 3. Step-by-Step 实现

### Step 1: 准备数据

```python
import numpy as np
import torch

# 1.1 加载数据集 (使用内存映射避免一次性加载到内存)
train_data = np.memmap('train.bin', dtype=np.uint16, mode='r')
val_data = np.memmap('val.bin', dtype=np.uint16, mode='r')

print(f"训练集大小: {len(train_data):,} tokens")
print(f"验证集大小: {len(val_data):,} tokens")

# 1.2 设置设备
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"使用设备: {device}")
```

**为什么用 memmap?**
- 大数据集(几GB)不能一次性加载到内存
- memmap 只在需要时读取数据块
- 详见你的笔记: `学习笔记_误区总结/NumPy_mmap内存映射完全指南.ipynb`

---

### Step 2: 定义模型

你有两个选择：

#### 选择A: 使用函数式接口 (adapters中的函数)

```python
from tests.adapters import run_transformer_lm

# 模型超参数
config = {
    'vocab_size': 50257,      # GPT-2词表大小
    'context_length': 256,     # 序列长度
    'd_model': 512,            # 模型维度
    'num_layers': 6,           # Transformer层数
    'num_heads': 8,            # 注意力头数
    'd_ff': 2048,              # FFN维度 (通常是4*d_model)
    'attn_pdrop': 0.1,         # 注意力dropout
    'residual_pdrop': 0.1,     # 残差dropout
}

# 初始化模型权重
def init_weights(config):
    """初始化Transformer的所有权重"""
    weights = {}

    # Token和位置嵌入
    weights['token_embeddings.weight'] = torch.randn(
        config['vocab_size'], config['d_model']
    ) * 0.02
    weights['position_embeddings.weight'] = torch.randn(
        config['context_length'], config['d_model']
    ) * 0.02

    # 每一层的权重
    for i in range(config['num_layers']):
        # 注意力权重
        weights[f'layers.{i}.attn.q_proj.weight'] = torch.randn(
            config['d_model'], config['d_model']
        ) * 0.02
        weights[f'layers.{i}.attn.k_proj.weight'] = torch.randn(
            config['d_model'], config['d_model']
        ) * 0.02
        weights[f'layers.{i}.attn.v_proj.weight'] = torch.randn(
            config['d_model'], config['d_model']
        ) * 0.02
        weights[f'layers.{i}.attn.output_proj.weight'] = torch.randn(
            config['d_model'], config['d_model']
        ) * 0.02

        # LayerNorm权重
        weights[f'layers.{i}.ln1.weight'] = torch.ones(config['d_model'])
        weights[f'layers.{i}.ln2.weight'] = torch.ones(config['d_model'])

        # FFN权重
        weights[f'layers.{i}.ffn.w1.weight'] = torch.randn(
            config['d_ff'], config['d_model']
        ) * 0.02
        weights[f'layers.{i}.ffn.w2.weight'] = torch.randn(
            config['d_model'], config['d_ff']
        ) * 0.02

    # 最终LayerNorm和输出层
    weights['ln_final.weight'] = torch.ones(config['d_model'])
    weights['lm_head.weight'] = torch.randn(
        config['vocab_size'], config['d_model']
    ) * 0.02

    # 移动到设备并设置requires_grad
    for key in weights:
        weights[key] = weights[key].to(device)
        weights[key].requires_grad = True

    return weights

# 创建权重
model_weights = init_weights(config)

# 前向传播函数
def forward(input_ids):
    return run_transformer_lm(
        vocab_size=config['vocab_size'],
        context_length=config['context_length'],
        d_model=config['d_model'],
        num_layers=config['num_layers'],
        num_heads=config['num_heads'],
        d_ff=config['d_ff'],
        attn_pdrop=config['attn_pdrop'],
        residual_pdrop=config['residual_pdrop'],
        weights=model_weights,
        in_indices=input_ids
    )
```

#### 选择B: 封装成nn.Module (推荐)

```python
import torch.nn as nn

class TransformerLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        # 嵌入层
        self.token_embeddings = nn.Embedding(config['vocab_size'], config['d_model'])
        self.position_embeddings = nn.Embedding(config['context_length'], config['d_model'])

        # Transformer层
        self.layers = nn.ModuleList([
            TransformerBlock(config) for _ in range(config['num_layers'])
        ])

        # 最终层
        self.ln_final = RMSNorm(config['d_model'])
        self.lm_head = nn.Linear(config['d_model'], config['vocab_size'], bias=False)

        # 初始化权重
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids):
        batch_size, seq_len = input_ids.shape

        # 嵌入
        token_emb = self.token_embeddings(input_ids)
        pos = torch.arange(0, seq_len, dtype=torch.long, device=input_ids.device)
        pos_emb = self.position_embeddings(pos)
        x = token_emb + pos_emb

        # Transformer层
        for layer in self.layers:
            x = layer(x)

        # 输出
        x = self.ln_final(x)
        logits = self.lm_head(x)

        return logits

# 创建模型
model = TransformerLM(config).to(device)
print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
```

**推荐使用选择B**，因为：
- ✅ 更符合PyTorch习惯
- ✅ 自动管理参数
- ✅ 方便保存/加载
- ✅ 支持`.train()`和`.eval()`模式

---

### Step 3: 定义损失函数

```python
from tests.adapters import run_cross_entropy

def compute_loss(logits, targets):
    """
    计算语言模型的交叉熵损失

    Args:
        logits: (batch_size, seq_len, vocab_size)
        targets: (batch_size, seq_len)

    Returns:
        loss: 标量
    """
    # 重塑为 (batch_size * seq_len, vocab_size) 和 (batch_size * seq_len,)
    batch_size, seq_len, vocab_size = logits.shape
    logits_flat = logits.view(-1, vocab_size)  # (batch*seq, vocab)
    targets_flat = targets.view(-1)             # (batch*seq,)

    # 计算损失
    loss = run_cross_entropy(logits_flat, targets_flat)

    return loss

# 或者直接用PyTorch的
criterion = nn.CrossEntropyLoss()

def compute_loss_pytorch(logits, targets):
    batch_size, seq_len, vocab_size = logits.shape
    logits_flat = logits.view(-1, vocab_size)
    targets_flat = targets.view(-1)
    return criterion(logits_flat, targets_flat)
```

---

### Step 4: 定义优化器

```python
from tests.adapters import AdamW, run_get_lr_cosine_schedule

# 优化器超参数
optimizer_config = {
    'lr': 6e-4,              # 最大学习率
    'betas': (0.9, 0.95),    # Adam的beta参数
    'eps': 1e-8,
    'weight_decay': 0.1,     # 权重衰减
}

# 创建优化器
optimizer = AdamW(
    model.parameters(),
    lr=optimizer_config['lr'],
    betas=optimizer_config['betas'],
    eps=optimizer_config['eps'],
    weight_decay=optimizer_config['weight_decay']
)

# 学习率调度器参数
lr_schedule_config = {
    'max_lr': 6e-4,
    'min_lr': 6e-5,          # 最大学习率的10%
    'warmup_iters': 2000,    # warmup步数
    'cosine_cycle_iters': 100000,  # 总训练步数
}

def get_lr(iteration):
    """获取当前迭代的学习率"""
    return run_get_lr_cosine_schedule(
        it=iteration,
        max_learning_rate=lr_schedule_config['max_lr'],
        min_learning_rate=lr_schedule_config['min_lr'],
        warmup_iters=lr_schedule_config['warmup_iters'],
        cosine_cycle_iters=lr_schedule_config['cosine_cycle_iters']
    )

def set_lr(optimizer, lr):
    """设置优化器的学习率"""
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
```

---

### Step 5: 编写训练循环

```python
from tests.adapters import run_get_batch, run_gradient_clipping

# 训练超参数
training_config = {
    'batch_size': 64,
    'context_length': 256,
    'max_iters': 100000,
    'eval_interval': 500,    # 每500步评估一次
    'log_interval': 100,     # 每100步打印日志
    'checkpoint_interval': 5000,  # 每5000步保存检查点
    'grad_clip': 1.0,        # 梯度裁剪阈值
}

def train():
    """主训练函数"""

    # 初始化
    iteration = 0
    best_val_loss = float('inf')

    # 训练循环
    for iteration in range(training_config['max_iters']):

        # ========== 1. 学习率调度 ==========
        lr = get_lr(iteration)
        set_lr(optimizer, lr)

        # ========== 2. 获取训练批次 ==========
        model.train()  # 设置为训练模式(启用dropout)
        inputs, labels = run_get_batch(
            dataset=train_data,
            batch_size=training_config['batch_size'],
            context_length=training_config['context_length'],
            device=device
        )

        # ========== 3. 前向传播 ==========
        logits = model(inputs)  # (batch, seq, vocab)
        loss = compute_loss(logits, labels)

        # ========== 4. 反向传播 ==========
        optimizer.zero_grad()
        loss.backward()

        # ========== 5. 梯度裁剪 ==========
        run_gradient_clipping(
            model.parameters(),
            max_l2_norm=training_config['grad_clip']
        )

        # ========== 6. 优化器更新 ==========
        optimizer.step()

        # ========== 7. 日志记录 ==========
        if iteration % training_config['log_interval'] == 0:
            print(f"Iter {iteration:6d} | Loss: {loss.item():.4f} | LR: {lr:.6f}")

        # ========== 8. 验证集评估 ==========
        if iteration % training_config['eval_interval'] == 0:
            val_loss = evaluate()
            print(f"Validation Loss: {val_loss:.4f}")

            # 保存最佳模型
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint('best_model.pt', iteration)

        # ========== 9. 保存检查点 ==========
        if iteration % training_config['checkpoint_interval'] == 0 and iteration > 0:
            save_checkpoint(f'checkpoint_{iteration}.pt', iteration)

    print("Training completed!")

def evaluate(num_batches=100):
    """在验证集上评估"""
    model.eval()  # 设置为评估模式(禁用dropout)
    total_loss = 0.0

    with torch.no_grad():  # 不计算梯度
        for _ in range(num_batches):
            inputs, labels = run_get_batch(
                dataset=val_data,
                batch_size=training_config['batch_size'],
                context_length=training_config['context_length'],
                device=device
            )
            logits = model(inputs)
            loss = compute_loss(logits, labels)
            total_loss += loss.item()

    return total_loss / num_batches

def save_checkpoint(filepath, iteration):
    """保存检查点"""
    from tests.adapters import run_save_checkpoint
    run_save_checkpoint(
        model=model,
        optimizer=optimizer,
        iteration=iteration,
        out=filepath
    )
    print(f"Checkpoint saved to {filepath}")

def load_checkpoint(filepath):
    """加载检查点"""
    from tests.adapters import run_load_checkpoint
    iteration = run_load_checkpoint(
        src=filepath,
        model=model,
        optimizer=optimizer
    )
    print(f"Checkpoint loaded from {filepath}, resuming from iteration {iteration}")
    return iteration
```

---

### Step 6: 运行训练

```python
if __name__ == '__main__':
    # 可选: 从检查点恢复
    start_iteration = 0
    # start_iteration = load_checkpoint('checkpoint_10000.pt')

    # 开始训练
    train()
```

---

## 4. 完整代码示例

### 4.1 使用命令行参数版本

```python
#!/usr/bin/env python3
"""
训练脚本 - 支持命令行参数配置
"""

import argparse
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path

from tests.adapters import (
    run_get_batch,
    run_cross_entropy,
    run_gradient_clipping,
    AdamW,
    run_get_lr_cosine_schedule,
    run_save_checkpoint,
    run_load_checkpoint,
)

def parse_args():
    parser = argparse.ArgumentParser(description='Train Transformer LM')

    # 数据参数
    parser.add_argument('--train_data', type=str, required=True, help='训练数据路径')
    parser.add_argument('--val_data', type=str, required=True, help='验证数据路径')

    # 模型参数
    parser.add_argument('--vocab_size', type=int, default=50257)
    parser.add_argument('--context_length', type=int, default=256)
    parser.add_argument('--d_model', type=int, default=512)
    parser.add_argument('--num_layers', type=int, default=6)
    parser.add_argument('--num_heads', type=int, default=8)
    parser.add_argument('--d_ff', type=int, default=2048)
    parser.add_argument('--attn_pdrop', type=float, default=0.1)
    parser.add_argument('--residual_pdrop', type=float, default=0.1)

    # 训练参数
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--max_iters', type=int, default=100000)
    parser.add_argument('--lr', type=float, default=6e-4)
    parser.add_argument('--min_lr', type=float, default=6e-5)
    parser.add_argument('--warmup_iters', type=int, default=2000)
    parser.add_argument('--weight_decay', type=float, default=0.1)
    parser.add_argument('--grad_clip', type=float, default=1.0)

    # 日志和检查点
    parser.add_argument('--log_interval', type=int, default=100)
    parser.add_argument('--eval_interval', type=int, default=500)
    parser.add_argument('--checkpoint_interval', type=int, default=5000)
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    parser.add_argument('--resume', type=str, default=None, help='从检查点恢复')

    # 其他
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', type=int, default=42)

    return parser.parse_args()

def main():
    args = parse_args()

    # 设置随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # 创建检查点目录
    Path(args.checkpoint_dir).mkdir(exist_ok=True)

    # 加载数据
    print(f"Loading data...")
    train_data = np.memmap(args.train_data, dtype=np.uint16, mode='r')
    val_data = np.memmap(args.val_data, dtype=np.uint16, mode='r')
    print(f"Train: {len(train_data):,} tokens, Val: {len(val_data):,} tokens")

    # 创建模型
    print(f"Creating model...")
    model = TransformerLM({
        'vocab_size': args.vocab_size,
        'context_length': args.context_length,
        'd_model': args.d_model,
        'num_layers': args.num_layers,
        'num_heads': args.num_heads,
        'd_ff': args.d_ff,
        'attn_pdrop': args.attn_pdrop,
        'residual_pdrop': args.residual_pdrop,
    }).to(args.device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")

    # 创建优化器
    optimizer = AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    # 恢复检查点
    start_iter = 0
    if args.resume:
        start_iter = load_checkpoint(args.resume, model, optimizer)
        print(f"Resumed from iteration {start_iter}")

    # 训练
    train_loop(
        model=model,
        optimizer=optimizer,
        train_data=train_data,
        val_data=val_data,
        args=args,
        start_iter=start_iter
    )

def train_loop(model, optimizer, train_data, val_data, args, start_iter=0):
    """主训练循环"""

    best_val_loss = float('inf')

    for iteration in range(start_iter, args.max_iters):

        # 学习率调度
        lr = run_get_lr_cosine_schedule(
            it=iteration,
            max_learning_rate=args.lr,
            min_learning_rate=args.min_lr,
            warmup_iters=args.warmup_iters,
            cosine_cycle_iters=args.max_iters
        )
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        # 训练步骤
        model.train()
        inputs, labels = run_get_batch(
            train_data, args.batch_size, args.context_length, args.device
        )

        logits = model(inputs)
        batch_size, seq_len, vocab_size = logits.shape
        loss = run_cross_entropy(
            logits.view(-1, vocab_size),
            labels.view(-1)
        )

        optimizer.zero_grad()
        loss.backward()
        run_gradient_clipping(model.parameters(), args.grad_clip)
        optimizer.step()

        # 日志
        if iteration % args.log_interval == 0:
            print(f"[{iteration:6d}/{args.max_iters}] Loss: {loss.item():.4f} | LR: {lr:.6f}")

        # 验证
        if iteration % args.eval_interval == 0:
            val_loss = evaluate(model, val_data, args)
            print(f"Validation Loss: {val_loss:.4f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_path = Path(args.checkpoint_dir) / 'best_model.pt'
                run_save_checkpoint(model, optimizer, iteration, str(save_path))
                print(f"New best model saved!")

        # 保存检查点
        if iteration % args.checkpoint_interval == 0 and iteration > 0:
            save_path = Path(args.checkpoint_dir) / f'checkpoint_{iteration}.pt'
            run_save_checkpoint(model, optimizer, iteration, str(save_path))

def evaluate(model, val_data, args, num_batches=100):
    """评估函数"""
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for _ in range(num_batches):
            inputs, labels = run_get_batch(
                val_data, args.batch_size, args.context_length, args.device
            )
            logits = model(inputs)
            batch_size, seq_len, vocab_size = logits.shape
            loss = run_cross_entropy(
                logits.view(-1, vocab_size),
                labels.view(-1)
            )
            total_loss += loss.item()

    model.train()
    return total_loss / num_batches

if __name__ == '__main__':
    main()
```

### 4.2 运行命令示例

```bash
# 基础训练
python train.py \
    --train_data data/train.bin \
    --val_data data/val.bin \
    --batch_size 64 \
    --max_iters 100000

# 自定义模型配置
python train.py \
    --train_data data/train.bin \
    --val_data data/val.bin \
    --d_model 768 \
    --num_layers 12 \
    --num_heads 12 \
    --d_ff 3072 \
    --batch_size 32 \
    --lr 3e-4

# 从检查点恢复
python train.py \
    --train_data data/train.bin \
    --val_data data/val.bin \
    --resume checkpoints/checkpoint_50000.pt
```

---

## 5. 常见问题解答

### Q1: 训练时loss是NaN怎么办?

**可能原因:**
1. 学习率太大
2. 没有梯度裁剪
3. 权重初始化不当

**解决方案:**
```python
# 1. 降低学习率
parser.add_argument('--lr', type=float, default=3e-4)  # 从6e-4降到3e-4

# 2. 确保梯度裁剪
run_gradient_clipping(model.parameters(), max_l2_norm=1.0)

# 3. 检查权重初始化
def _init_weights(self, module):
    if isinstance(module, nn.Linear):
        torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)  # 小的std
```

### Q2: 显存不够怎么办?

**解决方案:**
```python
# 1. 减小batch size
--batch_size 32  # 从64降到32

# 2. 减小序列长度
--context_length 128  # 从256降到128

# 3. 减小模型
--d_model 256 --num_layers 4  # 减小模型维度和层数

# 4. 使用梯度累积
accumulation_steps = 4
if (iteration + 1) % accumulation_steps == 0:
    optimizer.step()
    optimizer.zero_grad()
```

### Q3: 如何监控训练进度?

**使用Weights & Biases (wandb):**

```python
import wandb

# 初始化
wandb.init(project='transformer-lm', config=vars(args))

# 在训练循环中
wandb.log({
    'train/loss': loss.item(),
    'train/lr': lr,
    'iteration': iteration
})

# 验证时
wandb.log({
    'val/loss': val_loss,
    'iteration': iteration
})
```

### Q4: 如何使用多GPU训练?

```python
if torch.cuda.device_count() > 1:
    print(f"Using {torch.cuda.device_count()} GPUs")
    model = nn.DataParallel(model)
```

### Q5: 训练多久合适?

**经验法则:**
- 小模型(10M参数): 10K-50K步
- 中等模型(100M参数): 50K-100K步
- 大模型(1B+参数): 100K-500K步

**判断标准:**
- 验证loss不再下降
- 已达到预期性能
- 开始过拟合(训练loss远低于验证loss)

---

## 6. 调试清单

训练前检查:

- [ ] 数据加载正确 (打印几个batch检查)
- [ ] 模型输出shape正确
- [ ] 损失函数计算正确
- [ ] 梯度正常 (不为None, 不为NaN)
- [ ] 学习率调度正确
- [ ] 检查点保存/加载正确

```python
# 调试代码示例
if iteration == 0:
    # 检查数据
    print(f"Input shape: {inputs.shape}")
    print(f"Labels shape: {labels.shape}")
    print(f"Sample input: {inputs[0, :10]}")

    # 检查模型输出
    print(f"Logits shape: {logits.shape}")

    # 检查梯度
    loss.backward()
    for name, param in model.named_parameters():
        if param.grad is None:
            print(f"WARNING: {name} has no gradient!")
        elif torch.isnan(param.grad).any():
            print(f"WARNING: {name} has NaN gradient!")
```

---

## 总结

训练循环的核心流程：

```
1. 准备数据 → 2. 构建模型 → 3. 定义损失 → 4. 创建优化器 → 5. 训练循环
    ↓              ↓              ↓              ↓               ↓
 memmap         nn.Module    cross_entropy    AdamW      for iteration:
                                                            - get_batch
                                                            - forward
                                                            - backward
                                                            - clip_grad
                                                            - optimizer.step
                                                            - log & save
```

现在你已经掌握了所有组件，可以开始训练你的第一个Transformer模型了！🚀
