# 🎯 训练循环学习清单 - 逐步掌握

## 📋 使用方法

每完成一个任务就打勾 ✓，按顺序完成效果最佳！

---

## 第一阶段: 理解概念 (预计30分钟)

### 阅读材料

- [ ] 阅读 [TRAINING_LOOP_SUMMARY.md](TRAINING_LOOP_SUMMARY.md) - 整体理解
- [ ] 阅读 [training_loop_tutorial.md](training_loop_tutorial.md) - 详细教程
- [ ] 运行 `python training_loop_visualization.py` 查看可视化图解

### 概念测试

回答以下问题(在脑海中或写下来):

- [ ] 训练循环包含哪几个核心步骤?
- [ ] `inputs` 和 `labels` 有什么关系?
- [ ] 为什么需要 `optimizer.zero_grad()`?
- [ ] 梯度裁剪的作用是什么?
- [ ] 学习率调度的目的是什么?

**✓ 完成标准**: 能用自己的话解释上述5个问题

---

## 第二阶段: 运行示例 (预计15分钟)

### 最小示例

- [ ] 运行最小示例:
  ```bash
  python minimal_training_example.py
  ```

- [ ] 观察输出,确认以下内容:
  - [ ] Loss在下降
  - [ ] 学习率在变化
  - [ ] 验证loss被定期打印
  - [ ] 检查点被保存

### 理解输出

```
Iter    0 | Loss: 7.0900 | LR: 0.000000  ← 初始loss,warmup前lr=0
  → Val Loss: 7.0752                      ← 验证集loss
Iter   50 | Loss: 6.9935 | LR: 0.000300  ← warmup后lr增长
Iter  100 | Loss: 6.8517 | LR: 0.000292  ← 余弦衰减开始
```

- [ ] 理解为什么初始lr是0
- [ ] 理解为什么loss从7.09开始
- [ ] 理解为什么训练loss和验证loss接近

**✓ 完成标准**: 能解释每一行输出的含义

---

## 第三阶段: 动手修改 (预计30分钟)

### 实验1: 修改学习率

- [ ] 将学习率从 `3e-4` 改为 `1e-3` (更大)
  ```python
  'lr': 1e-3,
  ```

- [ ] 运行并观察:
  - [ ] Loss变化是否更快?
  - [ ] 是否出现震荡?
  - [ ] 记录最终loss

- [ ] 将学习率改为 `1e-5` (更小)
  - [ ] Loss变化是否更慢?
  - [ ] 记录最终loss

- [ ] **思考**: 学习率太大和太小分别有什么问题?

### 实验2: 修改batch size

- [ ] 将batch_size从 `8` 改为 `16`
  ```python
  'batch_size': 16,
  ```

- [ ] 观察:
  - [ ] 训练速度变化
  - [ ] Loss变化是否更平滑?
  - [ ] 内存使用变化

### 实验3: 关闭梯度裁剪

- [ ] 将 `grad_clip` 设为 `None` 或者注释掉梯度裁剪代码
- [ ] 观察:
  - [ ] Loss是否变成NaN?
  - [ ] 如果变成NaN,在哪一步?
- [ ] **思考**: 梯度裁剪的重要性

### 实验4: 修改模型大小

- [ ] 将 `d_model` 从 `128` 改为 `256`
  ```python
  'd_model': 256,
  ```

- [ ] 观察:
  - [ ] 参数量变化
  - [ ] 训练速度变化
  - [ ] 最终loss是否更低?

**✓ 完成标准**: 完成至少3个实验并理解结果

---

## 第四阶段: 代码理解 (预计45分钟)

### 逐行理解训练循环

打开 `minimal_training_example.py`,对照注释理解:

#### 数据流

- [ ] 理解 `run_get_batch()` 如何工作
  - [ ] 输入: 完整数据集 `(10000,)`
  - [ ] 输出: batch `(8, 64)`
  - [ ] 如何采样随机位置?

- [ ] 在代码中添加debug打印:
  ```python
  if iteration == 0:
      print(f"Input sample: {inputs[0, :10]}")
      print(f"Label sample: {labels[0, :10]}")
      print(f"Notice: labels = inputs shifted by 1")
  ```

#### 前向传播

- [ ] 理解 `model(inputs)` 发生了什么
  - [ ] 嵌入层做什么?
  - [ ] LayerNorm做什么?
  - [ ] lm_head做什么?

- [ ] 添加debug:
  ```python
  if iteration == 0:
      print(f"Logits shape: {logits.shape}")
      print(f"Each position predicts: {logits.shape[-1]} classes")
  ```

#### 损失计算

- [ ] 理解为什么要reshape
  ```python
  # Before: (B, T, V) = (8, 64, 1000)
  logits.view(B*T, V)  # After: (512, 1000)
  ```

- [ ] 理解交叉熵的含义
  - [ ] 对每个位置的预测打分
  - [ ] 正确token的概率越高,loss越低

#### 反向传播

- [ ] 理解 `loss.backward()` 做了什么
  - [ ] 计算loss对每个参数的导数
  - [ ] 填充 `.grad` 属性

- [ ] 添加debug:
  ```python
  if iteration == 0:
      for name, param in model.named_parameters():
          print(f"{name}: grad shape = {param.grad.shape}")
  ```

#### 优化器更新

- [ ] 理解 AdamW 如何更新参数
  - [ ] 维护一阶矩 m (momentum)
  - [ ] 维护二阶矩 v (variance)
  - [ ] 偏差修正
  - [ ] 权重衰减

**✓ 完成标准**: 能独立解释每个步骤的作用

---

## 第五阶段: 自己编写 (预计1-2小时)

### 从头编写训练脚本

**挑战**: 不看 `minimal_training_example.py`,从头编写一个训练脚本

提示框架:
```python
# 1. 导入
from tests.adapters import ...

# 2. 准备数据
train_data = ...

# 3. 创建模型
model = ...

# 4. 创建优化器
optimizer = ...

# 5. 训练循环
for iteration in range(max_iters):
    # 5.1 学习率
    # 5.2 获取数据
    # 5.3 前向
    # 5.4 损失
    # 5.5 反向
    # 5.6 裁剪
    # 5.7 更新
    # 5.8 日志
```

**检查清单**:

- [ ] 代码能运行
- [ ] Loss在下降
- [ ] 学习率按warmup+cosine变化
- [ ] 验证集评估正常
- [ ] 检查点能保存和加载

**✓ 完成标准**: 你的脚本能成功训练模型

---

## 第六阶段: 添加功能 (预计1-2小时)

### 基础功能

- [ ] 添加命令行参数解析
  ```python
  import argparse
  parser = argparse.ArgumentParser()
  parser.add_argument('--lr', type=float, default=3e-4)
  ```

- [ ] 添加训练曲线保存
  ```python
  train_losses = []
  val_losses = []

  # 训练后绘图
  import matplotlib.pyplot as plt
  plt.plot(train_losses)
  plt.savefig('loss_curve.png')
  ```

- [ ] 添加进度条
  ```python
  from tqdm import tqdm
  for iteration in tqdm(range(max_iters)):
      ...
  ```

### 高级功能

- [ ] 添加Weights & Biases日志
  ```python
  import wandb
  wandb.init(project='my-lm')
  wandb.log({'loss': loss.item()})
  ```

- [ ] 添加early stopping
  ```python
  if val_loss > best_val_loss:
      patience_counter += 1
  if patience_counter > max_patience:
      break
  ```

- [ ] 添加文本生成功能
  ```python
  def generate(model, prompt, max_length=50):
      # 实现采样生成
      ...
  ```

**✓ 完成标准**: 至少实现2个基础功能和1个高级功能

---

## 第七阶段: 真实数据训练 (预计根据数据大小)

### 准备真实数据

- [ ] 下载或准备真实文本数据
- [ ] 使用BPE分词器处理
  ```python
  from tests.adapters import run_train_bpe, get_tokenizer

  vocab, merges = run_train_bpe(
      input_path='data/text.txt',
      vocab_size=10000,
      special_tokens=['<|endoftext|>']
  )

  tokenizer = get_tokenizer(vocab, merges, special_tokens)
  ```

- [ ] 将文本转换为token IDs
- [ ] 保存为 .bin 文件(numpy memmap格式)

### 训练真实模型

- [ ] 使用真实数据训练
- [ ] 调整超参数:
  - [ ] 学习率
  - [ ] Batch size
  - [ ] 模型大小
  - [ ] Dropout率

- [ ] 监控训练进度
- [ ] 在验证集上评估
- [ ] 生成一些样本检查质量

**✓ 完成标准**: 在真实数据上训练出能生成连贯文本的模型

---

## 第八阶段: 优化和调试 (进阶)

### 性能优化

- [ ] 使用混合精度训练(AMP)
  ```python
  from torch.cuda.amp import autocast, GradScaler
  scaler = GradScaler()

  with autocast():
      logits = model(inputs)
      loss = criterion(logits, labels)
  ```

- [ ] 使用梯度累积(模拟大batch)
  ```python
  accumulation_steps = 4
  if (iteration + 1) % accumulation_steps == 0:
      optimizer.step()
      optimizer.zero_grad()
  ```

- [ ] 使用编译模式(PyTorch 2.0+)
  ```python
  model = torch.compile(model)
  ```

### 调试技巧

- [ ] 在小数据上过拟合测试
  - [ ] 用100个样本训练
  - [ ] Loss应该能降到接近0

- [ ] 检查梯度
  ```python
  for name, param in model.named_parameters():
      if param.grad is not None:
          grad_norm = param.grad.norm()
          print(f"{name}: {grad_norm:.4f}")
  ```

- [ ] 可视化注意力权重
- [ ] 检查token embedding的相似度

**✓ 完成标准**: 掌握至少2种优化技巧和2种调试方法

---

## 🎖️ 最终挑战

完成以下任务证明你真正掌握了训练循环:

### 挑战1: 复现GPT-2 Small

- [ ] 配置与GPT-2 Small相同的架构:
  - 12层, 768维, 12头
  - Vocab size: 50257
  - Context length: 1024

- [ ] 在大规模数据集上训练
- [ ] 达到合理的性能指标

### 挑战2: 实现自己的改进

选择一个方向深入:
- [ ] 实现Flash Attention
- [ ] 实现Rotary Position Embedding
- [ ] 实现MoE (Mixture of Experts)
- [ ] 实现RLHF微调

### 挑战3: 写一篇博客

- [ ] 记录你的训练经验
- [ ] 分享遇到的问题和解决方案
- [ ] 展示训练结果和生成样本

---

## 📊 进度追踪

统计你完成的阶段:

- [ ] 第一阶段: 理解概念 ✓
- [ ] 第二阶段: 运行示例 ✓
- [ ] 第三阶段: 动手修改 ✓
- [ ] 第四阶段: 代码理解 ✓
- [ ] 第五阶段: 自己编写 ✓
- [ ] 第六阶段: 添加功能 ✓
- [ ] 第七阶段: 真实数据训练 ✓
- [ ] 第八阶段: 优化和调试 ✓

**完成度**: __ / 8 阶段

---

## 🎓 学习资源

### 推荐阅读

1. **Attention Is All You Need** (原始Transformer论文)
2. **Language Models are Unsupervised Multitask Learners** (GPT-2论文)
3. **Andrej Karpathy的博客** - "The Unreasonable Effectiveness of RNNs"
4. **Lil'Log** - "The Transformer Family"

### 推荐视频

1. Andrej Karpathy - "Let's build GPT from scratch"
2. Stanford CS224N - Natural Language Processing with Deep Learning

### 推荐项目

1. **nanoGPT** by Andrej Karpathy - 简洁的GPT实现
2. **minGPT** by Andrej Karpathy - 教学用GPT实现
3. **Hugging Face Transformers** - 工业级实现

---

## 💬 需要帮助?

遇到问题时的调试流程:

1. **看错误信息** - 大多数问题都在错误栈中
2. **打印shape** - `print(tensor.shape)` 解决90%的问题
3. **检查数值** - loss是NaN? 梯度太大?
4. **简化问题** - 用更小的配置重现
5. **对比代码** - 和 `minimal_training_example.py` 对比

---

## ✨ 结语

训练循环的本质很简单:

```python
for 很多次:
    预测
    计算错误
    改进
```

但魔鬼在细节中 - 学习率调度、梯度裁剪、检查点管理等都很重要。

**祝你训练愉快! 🚀**

记住: 每个大模型训练专家都是从第一次运行 `loss.backward()` 开始的!
