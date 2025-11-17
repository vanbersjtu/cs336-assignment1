"""
训练循环可视化图解

这个文件展示了训练循环的各个阶段和数据流动
"""

# ============================================
# 图1: 训练循环的"大循环"视图
# ============================================

TRAINING_LOOP = """
                    开始训练
                       ↓
    ┌──────────────────────────────────────┐
    │                                      │
    │  for iteration in range(max_iters): │
    │                                      │
    │  ┌────────────────────────────┐     │
    │  │ 1. 调整学习率               │     │
    │  │   lr = get_lr(iteration)   │     │
    │  └────────────────────────────┘     │
    │              ↓                       │
    │  ┌────────────────────────────┐     │
    │  │ 2. 获取数据批次             │     │
    │  │   inputs, labels = get_batch()│  │
    │  └────────────────────────────┘     │
    │              ↓                       │
    │  ┌────────────────────────────┐     │
    │  │ 3. 前向传播                 │     │
    │  │   logits = model(inputs)   │     │
    │  └────────────────────────────┘     │
    │              ↓                       │
    │  ┌────────────────────────────┐     │
    │  │ 4. 计算损失                 │     │
    │  │   loss = criterion(logits) │     │
    │  └────────────────────────────┘     │
    │              ↓                       │
    │  ┌────────────────────────────┐     │
    │  │ 5. 反向传播                 │     │
    │  │   loss.backward()          │     │
    │  └────────────────────────────┘     │
    │              ↓                       │
    │  ┌────────────────────────────┐     │
    │  │ 6. 梯度裁剪                 │     │
    │  │   clip_grad(params, max)   │     │
    │  └────────────────────────────┘     │
    │              ↓                       │
    │  ┌────────────────────────────┐     │
    │  │ 7. 优化器更新               │     │
    │  │   optimizer.step()         │     │
    │  └────────────────────────────┘     │
    │              ↓                       │
    │  ┌────────────────────────────┐     │
    │  │ 8. 清零梯度                 │     │
    │  │   optimizer.zero_grad()    │     │
    │  └────────────────────────────┘     │
    │              ↓                       │
    │  ┌────────────────────────────┐     │
    │  │ 9. 日志&检查点(可选)        │     │
    │  │   - print loss             │     │
    │  │   - evaluate on val        │     │
    │  │   - save checkpoint        │     │
    │  └────────────────────────────┘     │
    │              ↓                       │
    └──────────────┼───────────────────────┘
                   ↓
              继续下一次迭代
"""

# ============================================
# 图2: 数据形状变化全流程
# ============================================

DATA_FLOW_WITH_SHAPES = """
1. 原始数据集
   ┌─────────────────────────────────┐
   │ train.bin                       │
   │ [1234, 5678, 910, 1112, ...]    │
   │ Shape: (10,000,000,)  # 1千万tokens │
   └─────────────────────────────────┘
                 ↓
        run_get_batch(batch_size=64, context_length=256)
                 ↓
   ┌─────────────────────────────────┐
   │ inputs: torch.LongTensor        │
   │ Shape: (64, 256)                │
   │ 每行是一个序列的token IDs        │
   └─────────────────────────────────┘
   ┌─────────────────────────────────┐
   │ labels: torch.LongTensor        │
   │ Shape: (64, 256)                │
   │ inputs向右平移1位               │
   └─────────────────────────────────┘
                 ↓
        model(inputs)  # Transformer前向传播
                 ↓
   ┌─────────────────────────────────┐
   │ logits: torch.FloatTensor       │
   │ Shape: (64, 256, 50257)         │
   │        ^^  ^^^  ^^^^^           │
   │      batch seq  vocab           │
   │ 每个位置对下一个token的预测     │
   └─────────────────────────────────┘
                 ↓
        reshape为2D用于计算loss
                 ↓
   ┌─────────────────────────────────┐
   │ logits_flat                     │
   │ Shape: (16384, 50257)           │
   │         ^^^^^ = 64 * 256        │
   └─────────────────────────────────┘
   ┌─────────────────────────────────┐
   │ labels_flat                     │
   │ Shape: (16384,)                 │
   └─────────────────────────────────┘
                 ↓
        cross_entropy(logits_flat, labels_flat)
                 ↓
   ┌─────────────────────────────────┐
   │ loss: torch.FloatTensor         │
   │ Shape: ()  # 标量              │
   │ 平均交叉熵损失                   │
   └─────────────────────────────────┘
                 ↓
        loss.backward()  # 计算所有参数的梯度
                 ↓
   ┌─────────────────────────────────┐
   │ 每个参数的.grad被填充            │
   │ 例如: model.lm_head.weight.grad │
   │ Shape: (50257, 512)             │
   └─────────────────────────────────┘
                 ↓
        gradient_clipping(params, max_norm=1.0)
                 ↓
   ┌─────────────────────────────────┐
   │ 梯度被缩放(如果总范数>1.0)       │
   └─────────────────────────────────┘
                 ↓
        optimizer.step()
                 ↓
   ┌─────────────────────────────────┐
   │ 参数被更新                       │
   │ w = w - lr * grad               │
   └─────────────────────────────────┘
"""

# ============================================
# 图3: Adapters函数在训练中的使用
# ============================================

ADAPTERS_USAGE = """
训练循环中使用的adapters函数映射表:

┌────────────────────┬─────────────────────────┬─────────────────┐
│  训练阶段          │  使用的adapters函数      │  调用时机        │
├────────────────────┼─────────────────────────┼─────────────────┤
│ 初始化             │                         │                 │
│  - 创建模型        │  (nn.Module封装)        │  一次            │
│  - 创建优化器      │  AdamW.__init__         │  一次            │
├────────────────────┼─────────────────────────┼─────────────────┤
│ 每次迭代           │                         │                 │
│  1. 学习率调度     │  run_get_lr_cosine_schedule│ 每步         │
│  2. 获取数据       │  run_get_batch          │  每步            │
│  3. 前向传播       │  run_transformer_lm     │  每步            │
│                    │  或 model.forward()     │                 │
│  4. 计算损失       │  run_cross_entropy      │  每步            │
│  5. 反向传播       │  loss.backward()        │  每步            │
│  6. 梯度裁剪       │  run_gradient_clipping  │  每步            │
│  7. 参数更新       │  AdamW.step()           │  每步            │
├────────────────────┼─────────────────────────┼─────────────────┤
│ 定期操作           │                         │                 │
│  - 验证集评估      │  同上(但eval模式)        │  每N步           │
│  - 保存检查点      │  run_save_checkpoint    │  每M步           │
│  - 加载检查点      │  run_load_checkpoint    │  启动时(可选)    │
└────────────────────┴─────────────────────────┴─────────────────┘
"""

# ============================================
# 图4: 完整的训练流程代码骨架
# ============================================

CODE_SKELETON = """
# ==================== 初始化阶段 ====================
import numpy as np
import torch
from tests.adapters import *

# 1. 加载数据
train_data = np.memmap('train.bin', dtype=np.uint16, mode='r')
val_data = np.memmap('val.bin', dtype=np.uint16, mode='r')

# 2. 创建模型
model = TransformerLM(config).to(device)

# 3. 创建优化器
optimizer = AdamW(model.parameters(), lr=6e-4, weight_decay=0.1)

# 4. 配置
max_iters = 100000
batch_size = 64
context_length = 256
grad_clip = 1.0

# ==================== 训练循环 ====================
for iteration in range(max_iters):

    # -------- Step 1: 学习率调度 --------
    lr = run_get_lr_cosine_schedule(
        it=iteration,
        max_learning_rate=6e-4,
        min_learning_rate=6e-5,
        warmup_iters=2000,
        cosine_cycle_iters=max_iters
    )
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    # -------- Step 2: 获取数据 --------
    inputs, labels = run_get_batch(
        dataset=train_data,
        batch_size=batch_size,
        context_length=context_length,
        device=device
    )
    # inputs: (batch_size, context_length)
    # labels: (batch_size, context_length)

    # -------- Step 3: 前向传播 --------
    model.train()  # 启用dropout
    logits = model(inputs)
    # logits: (batch_size, context_length, vocab_size)

    # -------- Step 4: 计算损失 --------
    B, T, V = logits.shape
    loss = run_cross_entropy(
        inputs=logits.view(B*T, V),   # (batch*seq, vocab)
        targets=labels.view(B*T)       # (batch*seq,)
    )
    # loss: 标量

    # -------- Step 5: 反向传播 --------
    optimizer.zero_grad()  # 清零之前的梯度
    loss.backward()        # 计算梯度

    # -------- Step 6: 梯度裁剪 --------
    run_gradient_clipping(
        parameters=model.parameters(),
        max_l2_norm=grad_clip
    )

    # -------- Step 7: 参数更新 --------
    optimizer.step()

    # -------- Step 8: 日志记录 --------
    if iteration % 100 == 0:
        print(f"Iter {iteration} | Loss: {loss.item():.4f} | LR: {lr:.6f}")

    # -------- Step 9: 验证 --------
    if iteration % 500 == 0:
        model.eval()  # 禁用dropout
        val_loss = evaluate_on_val(model, val_data)
        print(f"Val Loss: {val_loss:.4f}")

    # -------- Step 10: 保存检查点 --------
    if iteration % 5000 == 0 and iteration > 0:
        run_save_checkpoint(
            model=model,
            optimizer=optimizer,
            iteration=iteration,
            out=f'checkpoint_{iteration}.pt'
        )

# ==================== 辅助函数 ====================
def evaluate_on_val(model, val_data, num_batches=100):
    total_loss = 0.0
    with torch.no_grad():
        for _ in range(num_batches):
            inputs, labels = run_get_batch(
                val_data, batch_size, context_length, device
            )
            logits = model(inputs)
            B, T, V = logits.shape
            loss = run_cross_entropy(
                logits.view(B*T, V),
                labels.view(B*T)
            )
            total_loss += loss.item()
    return total_loss / num_batches
"""

# ============================================
# 图5: 关键概念对比
# ============================================

CONCEPTS_COMPARISON = """
┌─────────────────────────────────────────────────────────────────┐
│                  训练 vs 验证 vs 测试                            │
├──────────────┬──────────────┬──────────────┬────────────────────┤
│ 模式         │ model.train()│ model.eval() │  model.eval()      │
│ Dropout      │ 启用          │ 禁用          │  禁用              │
│ 梯度计算     │ 需要          │ 不需要        │  不需要            │
│ 参数更新     │ 是            │ 否            │  否                │
│ 数据集       │ train_data   │ val_data     │  test_data         │
│ 目的         │ 学习参数      │ 调整超参数    │  最终评估          │
│ 频率         │ 每步          │ 每N步         │  训练结束后1次     │
└──────────────┴──────────────┴──────────────┴────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│              学习率调度: Warmup + Cosine Decay                   │
├─────────────────────────────────────────────────────────────────┤
│  LR                                                              │
│   ↑                                                              │
│   │        ╱────╲                                                │
│   │       ╱      ────╲                                           │
│   │      ╱           ────╲                                       │
│   │     ╱                 ───╲                                   │
│   │    ╱                      ──╲___                             │
│   │   ╱                            ───────                       │
│   │  ╱                                    ────────               │
│   │ ╱                                             ─────────      │
│   ├────────────────────────────────────────────────────────→    │
│   0      warmup              cosine decay                 max    │
│       (线性增长)             (余弦衰减)                   iters   │
│                                                                  │
│  Phase 1 [0, warmup):        lr = max_lr * (it / warmup)        │
│  Phase 2 [warmup, max):      lr = min_lr + 0.5*(max_lr-min_lr)* │
│                                   (1 + cos(π*(it-warmup)/cycle))│
│  Phase 3 [max, ∞):           lr = min_lr                         │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                  梯度裁剪: 为什么需要?                            │
├─────────────────────────────────────────────────────────────────┤
│  问题: 训练时梯度可能爆炸(特别是RNN/Transformer)                 │
│                                                                  │
│  没有裁剪:                   有裁剪:                             │
│   grad = [1000, 2000, ...]    grad = [1.0, 2.0, ...]            │
│   参数更新过大 → NaN           参数稳定更新                       │
│                                                                  │
│  实现逻辑:                                                       │
│   1. 计算所有梯度的L2范数: norm = sqrt(Σ grad²)                  │
│   2. 如果 norm > max_norm:                                      │
│      grad = grad * (max_norm / norm)  # 缩放到max_norm          │
│                                                                  │
│  典型值: max_norm = 1.0                                         │
└─────────────────────────────────────────────────────────────────┘
"""

# ============================================
# 图6: 常见错误和解决方案
# ============================================

COMMON_MISTAKES = """
┌─────────────────────────────────────────────────────────────────┐
│                      常见错误排查表                              │
├──────────────────────┬──────────────────────────────────────────┤
│ 症状                 │ 可能原因和解决方案                        │
├──────────────────────┼──────────────────────────────────────────┤
│ Loss是NaN            │ ✗ 学习率太大 → 降低到1e-4                 │
│                      │ ✗ 没有梯度裁剪 → 添加gradient_clipping   │
│                      │ ✗ 权重初始化太大 → std=0.02              │
├──────────────────────┼──────────────────────────────────────────┤
│ Loss不下降           │ ✗ 学习率太小 → 提高学习率                 │
│                      │ ✗ 数据有问题 → 检查inputs/labels         │
│                      │ ✗ 模型bug → 打印中间输出                 │
├──────────────────────┼──────────────────────────────────────────┤
│ 显存不足(OOM)        │ ✗ batch_size太大 → 降低batch_size        │
│                      │ ✗ 序列太长 → 降低context_length          │
│                      │ ✗ 模型太大 → 降低d_model或num_layers     │
├──────────────────────┼──────────────────────────────────────────┤
│ 训练太慢             │ ✗ 没用GPU → 检查device='cuda'            │
│                      │ ✗ 数据加载慢 → 使用memmap                │
│                      │ ✗ 日志太频繁 → 降低log_interval          │
├──────────────────────┼──────────────────────────────────────────┤
│ 过拟合               │ ✗ dropout太小 → 增加到0.1-0.2            │
│ (train loss << val)  │ ✗ 训练太久 → 提前停止                    │
│                      │ ✗ 数据太少 → 增加训练数据                │
└──────────────────────┴──────────────────────────────────────────┘

调试检查清单:
□ 打印第一个batch的shape
□ 检查loss在合理范围(初始应该是-log(1/vocab_size) ≈ 10.8)
□ 检查所有参数都有梯度
□ 检查学习率调度曲线
□ 在小数据上过拟合测试(应该能让loss降到很低)
"""

if __name__ == '__main__':
    print("=" * 60)
    print("训练循环可视化图解")
    print("=" * 60)

    print("\n【图1: 训练循环总览】")
    print(TRAINING_LOOP)

    print("\n【图2: 数据形状变化】")
    print(DATA_FLOW_WITH_SHAPES)

    print("\n【图3: Adapters函数使用】")
    print(ADAPTERS_USAGE)

    print("\n【图4: 代码骨架】")
    print(CODE_SKELETON)

    print("\n【图5: 关键概念对比】")
    print(CONCEPTS_COMPARISON)

    print("\n【图6: 常见错误排查】")
    print(COMMON_MISTAKES)
