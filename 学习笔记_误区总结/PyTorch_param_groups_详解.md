# 🎓 PyTorch param_groups 完全图解

## 🔍 什么是 param_groups？

### 1. 数据结构

```
optimizer.param_groups  ← 这是一个列表 (list)
        │
        ├─ [0] ─────────────────────────────────────────┐
        │                                                │
        │   {  ← 这是一个字典 (dict)                    │
        │       'params': [tensor1, tensor2, tensor3],   │ 第一组参数
        │       'lr': 0.001,                             │
        │       'weight_decay': 0.01,                    │
        │       'betas': (0.9, 0.999)                    │
        │   }                                            │
        │                                                │
        └────────────────────────────────────────────────┘
        │
        ├─ [1] ─────────────────────────────────────────┐
        │                                                │
        │   {                                            │
        │       'params': [tensor4, tensor5],            │ 第二组参数
        │       'lr': 0.01,      ← 不同的学习率!         │
        │       'weight_decay': 0.1,                     │
        │       'betas': (0.9, 0.999)                    │
        │   }                                            │
        │                                                │
        └────────────────────────────────────────────────┘
```

### 2. 为什么叫"参数组"（param_groups）？

因为可以给**不同的参数设置不同的超参数**！

---

## 💡 实际示例

### 示例 1：单组参数（最常见）

```python
import torch
from torch.optim import Adam

# 创建一个简单模型
model = torch.nn.Linear(10, 5)

# 创建优化器 - 只有一组参数
optimizer = Adam(
    model.parameters(),  # 所有参数在一组
    lr=0.001,
    weight_decay=0.01
)

# 查看 param_groups
print(f"参数组数量: {len(optimizer.param_groups)}")
# 输出: 参数组数量: 1

print("\n第0组参数:")
group = optimizer.param_groups[0]
print(f"  学习率: {group['lr']}")
print(f"  权重衰减: {group['weight_decay']}")
print(f"  参数数量: {len(group['params'])}")
# 输出:
#   学习率: 0.001
#   权重衰减: 0.01
#   参数数量: 2  (weight 和 bias)
```

**param_groups 内容：**
```python
[
    {
        'params': [model.weight, model.bias],  # 2个参数
        'lr': 0.001,
        'weight_decay': 0.01,
        'betas': (0.9, 0.999),
        'eps': 1e-08
    }
]
```

---

### 示例 2：多组参数（不同学习率）

```python
import torch
import torch.nn as nn
from torch.optim import Adam

# 创建一个两层模型
class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(10, 20)  # 编码器
        self.decoder = nn.Linear(20, 5)   # 解码器

    def forward(self, x):
        h = self.encoder(x)
        return self.decoder(h)

model = MyModel()

# 创建优化器 - 两组参数，不同学习率
optimizer = Adam([
    {'params': model.encoder.parameters(), 'lr': 1e-4},  # 第一组: 编码器，小学习率
    {'params': model.decoder.parameters(), 'lr': 1e-3},  # 第二组: 解码器，大学习率
], weight_decay=0.01)  # 共享的超参数

# 查看 param_groups
print(f"参数组数量: {len(optimizer.param_groups)}")
# 输出: 参数组数量: 2

print("\n第0组 (encoder):")
print(f"  学习率: {optimizer.param_groups[0]['lr']}")
print(f"  参数数量: {len(optimizer.param_groups[0]['params'])}")

print("\n第1组 (decoder):")
print(f"  学习率: {optimizer.param_groups[1]['lr']}")
print(f"  参数数量: {len(optimizer.param_groups[1]['params'])}")
```

**param_groups 内容：**
```python
[
    {  # 第0组
        'params': [encoder.weight, encoder.bias],
        'lr': 0.0001,          # ← 小学习率
        'weight_decay': 0.01,
        'betas': (0.9, 0.999)
    },
    {  # 第1组
        'params': [decoder.weight, decoder.bias],
        'lr': 0.001,           # ← 大学习率
        'weight_decay': 0.01,
        'betas': (0.9, 0.999)
    }
]
```

---

## 🎨 形象比喻

把优化器想象成一个**健身教练**：

```
健身教练（optimizer）
    │
    ├─ 学员组1（param_group[0]）
    │   ├─ 成员：小明、小红、小华（params）
    │   ├─ 训练强度：低强度（lr=1e-4）
    │   └─ 训练计划：有氧为主（weight_decay=0.01）
    │
    └─ 学员组2（param_group[1]）
        ├─ 成员：大壮、二虎（params）
        ├─ 训练强度：高强度（lr=1e-3）
        └─ 训练计划：力量训练（weight_decay=0.01）
```

---

## 🔍 访问 param_groups

### 访问方式对比

```python
# 假设有两组参数的优化器
optimizer = Adam([
    {'params': model.layer1.parameters(), 'lr': 1e-4},
    {'params': model.layer2.parameters(), 'lr': 1e-3},
], betas=(0.9, 0.999))

# 方式1: 访问整个列表
print(optimizer.param_groups)
# 输出: [{...}, {...}]  两个字典

# 方式2: 访问第0组
group0 = optimizer.param_groups[0]
print(group0['lr'])          # 0.0001
print(group0['betas'])       # (0.9, 0.999)
print(len(group0['params'])) # 该组参数数量

# 方式3: 访问第1组
group1 = optimizer.param_groups[1]
print(group1['lr'])          # 0.001

# 方式4: 遍历所有组
for i, group in enumerate(optimizer.param_groups):
    print(f"第{i}组:")
    print(f"  学习率: {group['lr']}")
    print(f"  参数数量: {len(group['params'])}")
```

---

## 📖 完整示例：理解访问路径

```python
optimizer = Adam([
    {'params': [weight1, weight2], 'lr': 0.001},
    {'params': [weight3, weight4], 'lr': 0.01},
], betas=(0.9, 0.999))

# 访问路径示意图
optimizer.param_groups                    # 列表: [{...}, {...}]
    │
    ├─ [0]                               # 字典: {'params': [...], 'lr': 0.001, ...}
    │   │
    │   ├─ ['lr']                        # 浮点数: 0.001
    │   ├─ ['betas']                     # 元组: (0.9, 0.999)
    │   │   ├─ [0]                       # 浮点数: 0.9 (beta1)
    │   │   └─ [1]                       # 浮点数: 0.999 (beta2)
    │   └─ ['params']                    # 列表: [weight1, weight2]
    │       ├─ [0]                       # Tensor: weight1
    │       └─ [1]                       # Tensor: weight2
    │
    └─ [1]                               # 字典: {'params': [...], 'lr': 0.01, ...}
        ├─ ['lr']                        # 浮点数: 0.01
        └─ ['params']                    # 列表: [weight3, weight4]

# 代码示例
print(optimizer.param_groups[0]['lr'])         # 0.001
print(optimizer.param_groups[0]['betas'][0])   # 0.9
print(optimizer.param_groups[1]['lr'])         # 0.01
print(optimizer.param_groups[0]['params'][0])  # weight1
```

---

## ⚠️ 常见错误

### 错误 1: 只处理第一组

```python
# ❌ 错误写法
def step(self):
    lr = self.param_groups[0]['lr']  # 只取第0组的lr

    for p in self.param_groups[0]['params']:  # 只处理第0组的参数
        # 更新参数...

    # 问题: 第1组、第2组... 的参数永远不会被更新！
```

### 错误 2: 假设只有一组

```python
# ❌ 错误写法
def step(self):
    # 假设只有一组参数
    params = self.param_groups[0]['params']
    lr = self.param_groups[0]['lr']

    # 如果用户传了多组参数，这段代码会忽略其他组
```

### ✅ 正确写法

```python
def step(self):
    # ✅ 遍历所有参数组
    for group in self.param_groups:
        lr = group['lr']
        weight_decay = group['weight_decay']
        betas = group['betas']

        # 处理该组中的所有参数
        for p in group['params']:
            if p.grad is None:
                continue

            # 使用该组的超参数更新参数
            # p = p - lr * grad ...
```

---

## 🎯 为什么需要多个参数组？

### 场景 1: 微调预训练模型

```python
# 预训练模型的早期层用小学习率（保持稳定）
# 新添加的层用大学习率（快速学习）

optimizer = Adam([
    {'params': pretrained_model.parameters(), 'lr': 1e-5},  # 小lr
    {'params': new_head.parameters(), 'lr': 1e-3},          # 大lr
])
```

### 场景 2: 不同类型的参数

```python
# 词嵌入层用较大学习率
# 其他参数用正常学习率

optimizer = Adam([
    {'params': model.embeddings.parameters(), 'lr': 1e-3},
    {'params': model.encoder.parameters(), 'lr': 1e-4},
    {'params': model.decoder.parameters(), 'lr': 1e-4},
])
```

### 场景 3: 不同的正则化

```python
# 某些层不需要权重衰减（如 LayerNorm、bias）
# 其他层需要权重衰减

no_decay = ['bias', 'LayerNorm.weight']
optimizer_grouped_parameters = [
    {
        'params': [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
        'weight_decay': 0.01
    },
    {
        'params': [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
        'weight_decay': 0.0  # 不衰减
    }
]
optimizer = AdamW(optimizer_grouped_parameters, lr=5e-5)
```

---

## 🔧 实用技巧

### 技巧 1: 查看优化器配置

```python
# 打印所有参数组的信息
for i, group in enumerate(optimizer.param_groups):
    print(f"\n第{i}组:")
    print(f"  学习率: {group['lr']}")
    print(f"  权重衰减: {group.get('weight_decay', 0)}")
    print(f"  参数数量: {len(group['params'])}")
    print(f"  参数总量: {sum(p.numel() for p in group['params']):,}")
```

### 技巧 2: 动态调整学习率

```python
# 方法1: 调整所有组
for group in optimizer.param_groups:
    group['lr'] *= 0.1  # 学习率减半

# 方法2: 只调整某一组
optimizer.param_groups[0]['lr'] = 1e-5

# 方法3: 使用学习率调度器
from torch.optim.lr_scheduler import StepLR
scheduler = StepLR(optimizer, step_size=10, gamma=0.1)
```

### 技巧 3: 统计参数

```python
# 统计每组的参数量
for i, group in enumerate(optimizer.param_groups):
    num_params = sum(p.numel() for p in group['params'])
    print(f"第{i}组: {num_params:,} 个参数")

# 总参数量
total = sum(p.numel() for group in optimizer.param_groups for p in group['params'])
print(f"总共: {total:,} 个参数")
```

---

## 📊 对比表格

| 特性 | 单组参数 | 多组参数 |
|------|---------|---------|
| **param_groups 长度** | 1 | > 1 |
| **学习率** | 所有参数相同 | 可以不同 |
| **权重衰减** | 所有参数相同 | 可以不同 |
| **使用场景** | 普通训练 | 微调、特殊需求 |
| **代码复杂度** | 简单 | 稍复杂 |
| **灵活性** | 低 | 高 |

---

## 🎓 总结

### 核心要点

1. **`param_groups` 是一个列表**
   ```python
   optimizer.param_groups  # list[dict]
   ```

2. **每个元素是一个字典**
   ```python
   {
       'params': [参数列表],
       'lr': 学习率,
       'weight_decay': 权重衰减,
       ...
   }
   ```

3. **可以有多个参数组**
   - 不同的参数可以有不同的学习率
   - 不同的参数可以有不同的正则化策略

4. **optimizer.step() 必须处理所有组**
   ```python
   for group in self.param_groups:  # 遍历所有组
       for p in group['params']:     # 遍历每组的参数
           # 更新参数
   ```

### 记忆口诀

```
param_groups 是个列表装
每组参数配置放
不同学习率可以装
遍历所有别遗忘
```

---

## 🔗 相关资源

- [PyTorch 官方文档: Optimizer](https://pytorch.org/docs/stable/optim.html)
- [Parameter Groups 详解](https://pytorch.org/docs/stable/optim.html#per-parameter-options)
