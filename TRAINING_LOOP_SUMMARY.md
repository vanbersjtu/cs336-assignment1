# 🎯 Training Loop 学习总结

## ✅ 你已经完成了什么

恭喜！你已经成功实现了adapters中的所有函数，包括：

- ✅ Transformer的所有核心组件 (attention, FFN, blocks)
- ✅ 优化器 AdamW
- ✅ 学习率调度器
- ✅ 梯度裁剪
- ✅ 检查点管理
- ✅ BPE分词器

现在你需要的是：**把这些组件组装成完整的训练循环**

---

## 📖 核心概念速查

### 1. 训练循环的本质

训练循环就是一个**重复的优化过程**：

```
每一步(iteration):
    1. 从数据集采样一个batch
    2. 用当前模型预测
    3. 计算预测与真实标签的差距(loss)
    4. 根据loss计算梯度
    5. 用梯度更新模型参数
    6. 重复...直到模型收敛
```

### 2. 关键组件对应关系

| 训练步骤 | 对应的函数/类 | 作用 |
|---------|--------------|------|
| 采样batch | `run_get_batch()` | 从大数据集中随机采样小批次 |
| 前向传播 | `model(inputs)` 或 `run_transformer_lm()` | 得到预测logits |
| 计算损失 | `run_cross_entropy()` | 衡量预测好坏 |
| 反向传播 | `loss.backward()` | 计算每个参数的梯度 |
| 梯度裁剪 | `run_gradient_clipping()` | 防止梯度爆炸 |
| 参数更新 | `optimizer.step()` (AdamW) | 根据梯度改进参数 |
| 学习率调度 | `run_get_lr_cosine_schedule()` | 动态调整学习速度 |

---

## 🔄 数据流动全景图

```
磁盘数据 → 内存映射 → 采样batch → 模型 → 损失 → 梯度 → 参数更新
   ↓          ↓           ↓         ↓      ↓      ↓        ↓
train.bin  memmap()  run_get_batch model() cross_ backward optimizer
                                           entropy          .step()

具体shape变化:
(10M,)  → (10M,)  → (64,256) → (64,256,50K) → () → .grad → params更新
数据文件   不占内存   输入输出    预测logits   标量  填充     每步改进
```

---

## 🎬 训练循环完整流程(带注释)

```python
# ============ 初始化(只做一次) ============
import numpy as np
import torch
from tests.adapters import *

# 1. 加载数据(使用memmap避免内存溢出)
train_data = np.memmap('train.bin', dtype=np.uint16, mode='r')

# 2. 创建模型
model = TransformerLM(config).to('cuda')

# 3. 创建优化器
optimizer = AdamW(model.parameters(), lr=6e-4, weight_decay=0.1)

# ============ 训练循环(重复执行) ============
for iteration in range(max_iters):  # 例如100,000次

    # --- Phase 1: 准备 ---
    # 调整学习率(warmup → 余弦衰减)
    lr = run_get_lr_cosine_schedule(...)
    set_lr(optimizer, lr)

    # --- Phase 2: 数据 ---
    # 随机采样一个batch
    inputs, labels = run_get_batch(
        train_data,          # 从训练集采样
        batch_size=64,       # 每次64个样本
        context_length=256,  # 每个样本256个token
        device='cuda'
    )
    # inputs:  (64, 256)    - 输入序列
    # labels:  (64, 256)    - 对应的标签(inputs右移1位)

    # --- Phase 3: 前向传播 ---
    model.train()            # 启用dropout
    logits = model(inputs)   # 模型预测
    # logits: (64, 256, 50257) - 每个位置对vocab中所有token的打分

    # --- Phase 4: 计算损失 ---
    B, T, V = logits.shape
    loss = run_cross_entropy(
        logits.view(B*T, V),  # 展平: (16384, 50257)
        labels.view(B*T)      # 展平: (16384,)
    )
    # loss: 标量 - 平均交叉熵损失

    # --- Phase 5: 反向传播 ---
    optimizer.zero_grad()    # 清空旧梯度
    loss.backward()          # 计算新梯度(自动填充每个参数的.grad)

    # --- Phase 6: 梯度裁剪 ---
    run_gradient_clipping(
        model.parameters(),
        max_l2_norm=1.0      # 如果总梯度范数>1.0,缩放到1.0
    )

    # --- Phase 7: 参数更新 ---
    optimizer.step()         # AdamW更新所有参数
    # w_new = w_old - lr * (m / sqrt(v) + weight_decay * w_old)

    # --- Phase 8: 日志和检查点 ---
    if iteration % 100 == 0:
        print(f"Iter {iteration} | Loss: {loss.item():.4f}")

    if iteration % 500 == 0:
        val_loss = evaluate_on_validation()
        print(f"Val Loss: {val_loss:.4f}")

    if iteration % 5000 == 0:
        run_save_checkpoint(model, optimizer, iteration, 'checkpoint.pt')
```

---

## 🧩 把adapters函数组装成训练脚本的步骤

### Step 1: 创建训练脚本文件

```bash
touch train.py
```

### Step 2: 导入所有需要的函数

```python
from tests.adapters import (
    run_get_batch,
    run_cross_entropy,
    run_gradient_clipping,
    AdamW,
    run_get_lr_cosine_schedule,
    run_save_checkpoint,
    run_load_checkpoint,
)
```

### Step 3: 定义配置参数

```python
config = {
    # 数据
    'train_data_path': 'data/train.bin',
    'val_data_path': 'data/val.bin',
    'vocab_size': 50257,

    # 模型
    'd_model': 512,
    'num_layers': 6,
    'num_heads': 8,
    'd_ff': 2048,
    'context_length': 256,

    # 训练
    'batch_size': 64,
    'max_iters': 100000,
    'lr': 6e-4,
    'min_lr': 6e-5,
    'warmup_iters': 2000,
    'weight_decay': 0.1,
    'grad_clip': 1.0,

    # 日志
    'log_interval': 100,
    'eval_interval': 500,
    'checkpoint_interval': 5000,
}
```

### Step 4: 写训练循环

参考 `minimal_training_example.py` 中的完整示例！

### Step 5: 运行训练

```bash
python train.py
```

---

## 🎨 可视化理解

### 训练循环的"循环"

```
      ┌─────────────────────────────────────┐
      │                                     │
      │   主循环: for i in range(100000)    │
      │                                     │
      │   ┌──────────┐                      │
start │   │ 获取batch │                      │
  ────┼──→│ 前向传播  │                      │
      │   │ 计算损失  │                      │
      │   │ 反向传播  │                      │
      │   │ 梯度裁剪  │                      │
      │   │ 参数更新  │                      │
      │   └─────┬────┘                      │
      │         │                           │
      │         ↓                           │
      │   i += 1 (下一次迭代)               │
      │         │                           │
      └─────────┼───────────────────────────┘
                ↓
            继续循环...
```

### Adapters函数的调用时机

```
初始化阶段(一次):
├─ AdamW.__init__()          # 创建优化器
└─ (可选) run_load_checkpoint()  # 从断点恢复

每次迭代(100k次):
├─ run_get_lr_cosine_schedule()  # 获取当前学习率
├─ run_get_batch()               # 采样数据
├─ model(inputs)                 # 前向传播
├─ run_cross_entropy()           # 计算损失
├─ loss.backward()               # 反向传播
├─ run_gradient_clipping()       # 裁剪梯度
└─ optimizer.step()              # 更新参数

定期操作(每N次):
├─ evaluate() [每500步]
└─ run_save_checkpoint() [每5000步]
```

---

## 🔧 实践建议

### 初学者建议的训练流程

1. **先用小模型小数据测试**
   ```python
   # 超小配置,几分钟就能跑完
   config = {
       'd_model': 128,
       'num_layers': 2,
       'batch_size': 8,
       'max_iters': 1000,
   }
   ```

2. **检查第一个iteration的输出**
   ```python
   if iteration == 0:
       print(f"Input shape: {inputs.shape}")
       print(f"Logits shape: {logits.shape}")
       print(f"Loss: {loss.item()}")
       print(f"Expected loss (random): {-np.log(1/vocab_size):.4f}")
   ```

3. **验证能过拟合小数据**
   ```python
   # 用100个样本训练,看loss能否降到接近0
   # 如果不能,说明模型或训练有bug
   ```

4. **逐步增大规模**
   ```
   小模型小数据 → 小模型大数据 → 大模型大数据
   ```

### 调试清单

- [ ] 第一个batch的loss在合理范围(~10.8对于50K词表)
- [ ] Loss在下降
- [ ] 验证loss和训练loss相近(说明没过拟合)
- [ ] 学习率在warmup阶段增长
- [ ] 梯度不是NaN
- [ ] 检查点能正常保存和加载

---

## 📚 完整示例代码位置

我为你创建了3个文件:

1. **理论教程**: [training_loop_tutorial.md](training_loop_tutorial.md)
   - 详细解释每个组件
   - 包含完整的命令行参数版本

2. **可视化图解**: [training_loop_visualization.py](training_loop_visualization.py)
   - 数据流动图
   - 常见错误排查

3. **最小可运行示例**: [minimal_training_example.py](minimal_training_example.py)
   - 可以直接运行的完整代码
   - 已经测试通过 ✅

---

## 🚀 下一步行动

### 立即可以做的:

1. **运行最小示例**
   ```bash
   python minimal_training_example.py
   ```
   观察输出,理解每一步

2. **修改参数实验**
   ```python
   # 试试不同的学习率
   'lr': 1e-3,  # 会怎样?
   'lr': 1e-5,  # 会怎样?

   # 试试不同的batch size
   'batch_size': 32,  # vs 64
   ```

3. **添加你自己的功能**
   - 添加训练曲线绘图
   - 添加Weights & Biases日志
   - 生成文本样本

### 后续学习路径:

```
1. 完成基础训练 (当前阶段)
   └─ 理解训练循环的每个步骤

2. 优化训练效率
   ├─ 使用混合精度训练(AMP)
   ├─ 使用多GPU训练(DDP)
   └─ 使用梯度累积

3. 改进模型性能
   ├─ 调整超参数
   ├─ 尝试不同的学习率调度
   └─ 添加更多正则化

4. 高级技术
   ├─ 实现PPO(强化学习微调)
   ├─ 知识蒸馏
   └─ 模型量化
```

---

## 💡 关键要点回顾

### 训练循环的本质

> 训练就是不断重复"预测→犯错→改进"的过程

### 数据流向

> 磁盘数据 → batch → 模型 → loss → 梯度 → 参数

### Adapters的作用

> 你实现的每个函数都是训练循环的一个零件,现在要把它们组装起来

### 最重要的3行代码

```python
loss.backward()        # 计算梯度
optimizer.step()       # 更新参数
optimizer.zero_grad()  # 清空梯度
```

这3行是训练的核心,其他都是辅助!

---

## ❓ FAQ

**Q: 为什么需要optimizer.zero_grad()?**
A: PyTorch默认会累积梯度。如果不清零,第N步的梯度会加到第N-1步的梯度上,导致错误。

**Q: 训练和验证有什么区别?**
A: 训练时会更新参数、启用dropout;验证时不更新参数、禁用dropout。

**Q: 什么时候保存检查点?**
A: 定期保存(如每5000步)以防中断,在验证loss最低时保存最佳模型。

**Q: 初始loss应该是多少?**
A: 随机初始化时,对于vocab_size=50257,期望loss ≈ -log(1/50257) ≈ 10.8

**Q: 如何判断训练是否正常?**
A: Loss应该稳定下降。如果震荡剧烈或不降,检查学习率和梯度。

---

## 🎓 总结

你现在应该能够:

- ✅ 理解训练循环的每个步骤
- ✅ 知道如何把adapters函数组装起来
- ✅ 运行一个完整的训练脚本
- ✅ 调试常见的训练问题
- ✅ 修改超参数进行实验

**恭喜你完成了从组件到系统的最后一步! 🎉**

现在去运行 `minimal_training_example.py`,亲手训练你的第一个语言模型吧!
