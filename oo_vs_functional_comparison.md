# 🔄 两种训练方式对比：面向对象 vs 函数式

## 📚 核心区别

### 方式A：面向对象（使用 nn.Module）

```python
# "模型" 是一个对象
model = TransformerLM(config).to(device)

# 前向传播很简单
logits = model(inputs)
```

### 方式B：函数式（使用 run_transformer_lm）

```python
# "模型" 是一个字典
weights = {
    'token_embeddings.weight': Tensor(...),
    'position_embeddings.weight': Tensor(...),
    'layers.0.attn.q_proj.weight': Tensor(...),
    ...
}

# 前向传播需要显式调用函数
logits = run_transformer_lm(
    vocab_size=...,
    context_length=...,
    ...
    weights=weights,
    in_indices=inputs
)
```

---

## 📊 详细对比表

| 操作 | 面向对象方式 | 函数式方式 |
|------|-------------|-----------|
| **创建模型** | `model = TransformerLM(config)` | `weights = initialize_weights(config)` |
| **前向传播** | `logits = model(inputs)` | `logits = run_transformer_lm(..., weights, inputs)` |
| **获取参数** | `model.parameters()` | `weights.values()` |
| **创建优化器** | `AdamW(model.parameters(), lr=...)` | `AdamW(weights.values(), lr=...)` |
| **训练/评估模式** | `model.train()` / `model.eval()` | 手动管理 `requires_grad` |
| **保存检查点** | `torch.save(model.state_dict(), ...)` | `torch.save(weights, ...)` |
| **加载检查点** | `model.load_state_dict(...)` | 手动更新 `weights` 字典 |
| **代码复杂度** | ⭐ 简单 | ⭐⭐ 稍复杂 |
| **灵活性** | ⭐⭐ 中等 | ⭐⭐⭐ 很灵活 |

---

## 🔍 代码对比

### 1. 初始化

#### 面向对象
```python
import torch.nn as nn

class TransformerLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.token_emb = nn.Embedding(config['vocab_size'], config['d_model'])
        self.pos_emb = nn.Embedding(config['context_length'], config['d_model'])
        # ... 其他层

    def forward(self, input_ids):
        x = self.token_emb(input_ids) + self.pos_emb(positions)
        # ... 处理
        return logits

# 使用
model = TransformerLM(config).to(device)
```

#### 函数式
```python
def initialize_weights(config, device='cpu'):
    weights = {}

    # Token嵌入
    weights['token_embeddings.weight'] = torch.randn(
        config['vocab_size'], config['d_model'], device=device
    ) * 0.02

    # Position嵌入
    weights['position_embeddings.weight'] = torch.randn(
        config['context_length'], config['d_model'], device=device
    ) * 0.02

    # 每一层的权重
    for i in range(config['num_layers']):
        weights[f'layers.{i}.attn.q_proj.weight'] = ...
        weights[f'layers.{i}.attn.k_proj.weight'] = ...
        # ... 更多权重

    # 设置 requires_grad
    for v in weights.values():
        v.requires_grad = True

    return weights

# 使用
weights = initialize_weights(config, device=device)
```

---

### 2. 前向传播

#### 面向对象
```python
# 简单直接
logits = model(inputs)
```

#### 函数式
```python
# 需要显式传入所有参数
logits = run_transformer_lm(
    vocab_size=config['vocab_size'],
    context_length=config['context_length'],
    d_model=config['d_model'],
    num_layers=config['num_layers'],
    num_heads=config['num_heads'],
    d_ff=config['d_ff'],
    attn_pdrop=config['attn_pdrop'],
    residual_pdrop=config['residual_pdrop'],
    weights=weights,
    in_indices=inputs
)
```

---

### 3. 创建优化器

#### 面向对象
```python
optimizer = AdamW(
    model.parameters(),  # ✅ 自动获取所有参数
    lr=3e-4,
    weight_decay=0.1
)
```

#### 函数式
```python
optimizer = AdamW(
    weights.values(),    # ✅ 手动提供所有权重
    lr=3e-4,
    weight_decay=0.1
)
```

---

### 4. 训练/评估模式切换

#### 面向对象
```python
# 训练模式（启用dropout）
model.train()
logits = model(inputs)

# 评估模式（禁用dropout）
model.eval()
with torch.no_grad():
    logits = model(inputs)
```

#### 函数式
```python
# 训练模式 - dropout会自动工作（因为 requires_grad=True）
logits = run_transformer_lm(..., weights=weights, in_indices=inputs)

# 评估模式 - 需要手动管理
# 方法1: 使用 torch.no_grad()
with torch.no_grad():
    logits = run_transformer_lm(..., weights=weights, in_indices=inputs)

# 方法2: 临时禁用 requires_grad
for v in weights.values():
    v.requires_grad = False
# ... 评估
for v in weights.values():
    v.requires_grad = True
```

---

### 5. 保存检查点

#### 面向对象
```python
def save_checkpoint(filepath, model, optimizer, iteration):
    torch.save({
        'model': model.state_dict(),      # ✅ 自动序列化
        'optimizer': optimizer.state_dict(),
        'iteration': iteration
    }, filepath)
```

#### 函数式
```python
def save_checkpoint(filepath, weights, optimizer, iteration):
    checkpoint = {
        'weights': {k: v.cpu() for k, v in weights.items()},  # 手动处理
        'optimizer': optimizer.state_dict(),
        'iteration': iteration
    }
    torch.save(checkpoint, filepath)
```

---

### 6. 加载检查点

#### 面向对象
```python
def load_checkpoint(filepath, model, optimizer):
    checkpoint = torch.load(filepath)

    model.load_state_dict(checkpoint['model'])      # ✅ 自动加载
    optimizer.load_state_dict(checkpoint['optimizer'])

    return checkpoint['iteration']

# 使用
iteration = load_checkpoint('checkpoint.pt', model, optimizer)
```

#### 函数式
```python
def load_checkpoint(filepath, weights, optimizer, device='cpu'):
    checkpoint = torch.load(filepath, map_location=device)

    # 手动更新每个权重
    for key, value in checkpoint['weights'].items():
        weights[key].data = value.to(device)

    optimizer.load_state_dict(checkpoint['optimizer'])

    return checkpoint['iteration']

# 使用
iteration = load_checkpoint('checkpoint.pt', weights, optimizer, device)
```

---

### 7. 完整训练循环对比

#### 面向对象
```python
def train(model, optimizer, train_data, config, device):
    for iteration in range(config['max_iters']):
        # 获取数据
        inputs, labels = run_get_batch(train_data, ...)

        # 前向传播
        model.train()
        logits = model(inputs)

        # 计算损失
        loss = compute_loss(logits, labels)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()

        # 梯度裁剪
        run_gradient_clipping(model.parameters(), max_norm=1.0)

        # 更新参数
        optimizer.step()

# 使用
model = TransformerLM(config).to(device)
optimizer = AdamW(model.parameters(), lr=3e-4)
train(model, optimizer, train_data, config, device)
```

#### 函数式
```python
def train(weights, optimizer, train_data, config, device):
    for iteration in range(config['max_iters']):
        # 获取数据
        inputs, labels = run_get_batch(train_data, ...)

        # 前向传播
        logits = run_transformer_lm(
            vocab_size=config['vocab_size'],
            context_length=config['context_length'],
            d_model=config['d_model'],
            num_layers=config['num_layers'],
            num_heads=config['num_heads'],
            d_ff=config['d_ff'],
            attn_pdrop=config['attn_pdrop'],
            residual_pdrop=config['residual_pdrop'],
            weights=weights,
            in_indices=inputs
        )

        # 计算损失
        loss = compute_loss(logits, labels)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()

        # 梯度裁剪
        run_gradient_clipping(weights.values(), max_norm=1.0)

        # 更新参数
        optimizer.step()

# 使用
weights = initialize_weights(config, device=device)
optimizer = AdamW(weights.values(), lr=3e-4)
train(weights, optimizer, train_data, config, device)
```

---

## 🎯 关键区别总结

### 1. "模型"的表示

| 概念 | 面向对象 | 函数式 |
|------|---------|--------|
| 模型是什么 | 一个 `nn.Module` 对象 | 一个 `dict[str, Tensor]` |
| 参数存储 | 封装在对象内部 | 直接在字典中 |
| 访问方式 | `model.parameters()` | `weights.values()` |

### 2. 函数调用差异

#### 面向对象：隐式传递

```python
class Model(nn.Module):
    def __init__(self):
        self.weight = nn.Parameter(...)  # 权重存在 self 中

    def forward(self, x):
        return x @ self.weight  # ✅ 自动使用 self.weight

model = Model()
output = model(x)  # 不需要传 weight
```

#### 函数式：显式传递

```python
def forward(x, weight):
    return x @ weight

weight = torch.randn(...)
output = forward(x, weight)  # ✅ 必须显式传 weight
```

### 3. 训练模式管理

| 功能 | 面向对象 | 函数式 |
|------|---------|--------|
| 启用dropout | `model.train()` | 自动（`requires_grad=True`） |
| 禁用dropout | `model.eval()` | 手动管理或用 `torch.no_grad()` |
| 实现方式 | 内置的训练模式标志 | 依赖梯度计算状态 |

---

## ✅ 选择建议

### 使用面向对象（推荐用于生产环境）

**优点：**
- ✅ 代码简洁
- ✅ 更符合PyTorch习惯
- ✅ 自动管理参数
- ✅ 易于调试
- ✅ 社区支持好

**适用场景：**
- 实际项目开发
- 需要快速迭代
- 团队协作
- 使用预训练模型

### 使用函数式（适合教学和特殊需求）

**优点：**
- ✅ 完全透明，理解底层机制
- ✅ 灵活性高
- ✅ 适合教学演示
- ✅ 方便做底层优化

**适用场景：**
- 学习PyTorch原理
- 需要特殊的权重管理
- 研究新的模型架构
- 作业要求使用adapters函数

---

## 🎓 实践建议

### 对于你的作业

如果作业**要求使用 adapters 中的函数**：
```python
# ✅ 使用函数式方式
weights = initialize_weights(config)
optimizer = AdamW(weights.values(), lr=3e-4)

for iteration in range(max_iters):
    logits = run_transformer_lm(..., weights=weights, in_indices=inputs)
    # ... 其余训练逻辑
```

如果作业**允许自由实现**：
```python
# ✅ 推荐面向对象方式
model = TransformerLM(config).to(device)
optimizer = AdamW(model.parameters(), lr=3e-4)

for iteration in range(max_iters):
    logits = model(inputs)
    # ... 其余训练逻辑
```

### 混合使用也可以

```python
# 使用 nn.Module 封装，内部调用 adapters 函数
class TransformerLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        # 初始化权重
        self.weights = initialize_weights(config)

        # 注册参数（让 PyTorch 知道这些是可训练参数）
        for name, param in self.weights.items():
            self.register_parameter(name, nn.Parameter(param))

    def forward(self, input_ids):
        # 调用 adapters 的函数
        return run_transformer_lm(
            vocab_size=self.config['vocab_size'],
            ...
            weights={k: getattr(self, k) for k in self.weights.keys()},
            in_indices=input_ids
        )

# 这样既能用 model(inputs)，又能用 adapters 函数
model = TransformerLM(config).to(device)
logits = model(inputs)  # ✅ 简洁！
```

---

## 📝 总结

| 特性 | 面向对象 | 函数式 |
|------|---------|--------|
| **学习曲线** | 简单 | 稍陡 |
| **代码量** | 少 | 稍多 |
| **灵活性** | 中等 | 很高 |
| **工程实践** | ⭐⭐⭐ 推荐 | ⭐ 特殊场景 |
| **教学价值** | ⭐⭐ | ⭐⭐⭐ 理解原理 |
| **调试难度** | 容易 | 稍难 |
| **性能** | 相同 | 相同 |

**核心要点：**
- 两种方式本质上做的事情一样，只是**组织代码的方式不同**
- 面向对象用 `model` 对象，函数式用 `weights` 字典
- 根据你的需求（作业要求、个人偏好、项目需求）选择合适的方式
- **理解两种方式都很重要！** 这样你才能真正掌握PyTorch的训练流程

现在你明白了吗？使用 `run_transformer_lm` 时，就用 `weights` 字典代替 `model` 对象！🎓
