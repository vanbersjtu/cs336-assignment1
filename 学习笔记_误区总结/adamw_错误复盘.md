# AdamW 优化器实现错误复盘

## 错误总结

### 错误 1: `self.state` 的使用方式完全错误 ❌

**错误代码：**
```python
if self.state['t'] == 0:
    self.state['m'] = torch.zeros_like(...)
    self.state['v'] = torch.zeros_like(...)
```

**问题分析：**
- `self.state` **不是**直接存储 `'t'`, `'m'`, `'v'` 的字典！
- `self.state` 的正确结构是：
  ```python
  self.state = {
      参数1: {'step': 0, 'exp_avg': ..., 'exp_avg_sq': ...},
      参数2: {'step': 0, 'exp_avg': ..., 'exp_avg_sq': ...},
      参数3: {'step': 0, 'exp_avg': ..., 'exp_avg_sq': ...}
  }
  ```

**正确方式：**
```python
for p in group['params']:
    state = self.state[p]  # 获取参数 p 的专属状态字典
    if len(state) == 0:    # 第一次调用时初始化
        state['step'] = 0
        state['exp_avg'] = torch.zeros_like(p.data)
        state['exp_avg_sq'] = torch.zeros_like(p.data)
```

**核心理解：**
- `self.state` 是一个**两层嵌套**的字典
- 第一层：键是参数对象，值是该参数的状态字典
- 第二层：键是状态名称（'step', 'exp_avg' 等），值是具体的值

---

### 错误 2: 所有参数共享同一个 m, v ❌

**错误代码：**
```python
m = self.state['m']  # 所有参数共享同一个 m
v = self.state['v']  # 所有参数共享同一个 v

for p in params:
    # 所有参数都用同一个 m, v 更新
    p.data -= ...
```

**问题分析：**
- 每个参数（weight, bias）应该有**自己独立**的一阶矩和二阶矩
- 共享会导致：
  - 不同形状的参数无法使用同一个动量
  - 优化历史信息混乱
  - 无法正确收敛

**正确方式：**
```python
for p in group['params']:
    state = self.state[p]  # 每个参数有自己的 state
    exp_avg = state['exp_avg']      # 该参数的一阶矩
    exp_avg_sq = state['exp_avg_sq'] # 该参数的二阶矩

    # 更新该参数的动量
    exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
```

**类比理解：**
- 就像每个学生有自己的成绩单，不能所有学生共用一张成绩单
- 每个参数有自己的优化历史，不能所有参数共用同一份历史

---

### 错误 3: 列表不能直接做数学运算 ❌

**错误代码：**
```python
g = [p.grad for p in self.param_groups[0]['params']]  # g 是列表 [tensor1, tensor2, ...]
m = beta1 * m + (1 - beta1) * g
# ❌ TypeError: unsupported operand type(s) for *: 'float' and 'list'
```

**问题分析：**
- `g` 是一个**列表**，包含多个梯度张量
- 不能直接用 `float * list` 进行运算
- Python 不知道如何将浮点数乘以列表

**错误思路：**
```python
# 你想要的效果（但这是错误的）
g = [grad1, grad2, grad3]
beta * g  # 期望：[beta*grad1, beta*grad2, beta*grad3]
# 实际：TypeError!
```

**正确方式：**
```python
# 在循环中逐个处理
for p in group['params']:
    grad = p.grad.data  # 单个张量，不是列表

    # 现在可以进行数学运算
    exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
```

**类型对比：**
| 变量 | 类型 | 能否直接运算 |
|------|------|------------|
| `g = [p.grad for p in params]` | `list` | ❌ 不能 |
| `grad = p.grad.data` | `torch.Tensor` | ✅ 可以 |

---

### 错误 4: 只处理 `param_groups[0]`，不够通用 ❌

**错误代码：**
```python
for p in self.param_groups[0]['params']:  # 只处理第一组
    ...
```

**问题分析：**
- 如果优化器有多个参数组（不同学习率），会忽略其他组
- 不符合 PyTorch 优化器的标准实现

**场景示例：**
```python
# 用户可能这样定义优化器
optimizer = AdamW([
    {'params': model.encoder.parameters(), 'lr': 1e-4},  # 第一组
    {'params': model.decoder.parameters(), 'lr': 1e-3},  # 第二组
], betas=(0.9, 0.999))

# 如果只处理 param_groups[0]，decoder 的参数永远不会更新！
```

**正确方式：**
```python
for group in self.param_groups:  # 遍历所有参数组
    lr = group['lr']
    beta1, beta2 = group['betas']

    for p in group['params']:  # 遍历该组中的所有参数
        # 更新参数...
```

---

## 正确实现的完整流程

```python
def step(self, closure=None):
    loss = None if closure is None else closure()

    # 步骤 1: 遍历每个参数组
    for group in self.param_groups:
        # 步骤 2: 提取该组的超参数
        beta1, beta2 = group['betas']
        lr = group['lr']
        eps = group['eps']
        weight_decay = group['weight_decay']

        # 步骤 3: 遍历该组中的每个参数
        for p in group['params']:
            if p.grad is None:
                continue

            grad = p.grad.data

            # 步骤 4: 获取该参数的专属状态
            state = self.state[p]

            # 步骤 5: 初始化（第一次调用时）
            if len(state) == 0:
                state['step'] = 0
                state['exp_avg'] = torch.zeros_like(p.data)
                state['exp_avg_sq'] = torch.zeros_like(p.data)

            # 步骤 6: 读取状态
            exp_avg = state['exp_avg']
            exp_avg_sq = state['exp_avg_sq']
            state['step'] += 1

            # 步骤 7: 更新一阶矩和二阶矩
            exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

            # 步骤 8: 偏差修正
            bias_correction1 = 1 - beta1 ** state['step']
            bias_correction2 = 1 - beta2 ** state['step']
            step_size = lr / bias_correction1

            # 步骤 9: 计算分母
            denom = (exp_avg_sq.sqrt() / (bias_correction2 ** 0.5)).add_(eps)

            # 步骤 10: AdamW 更新
            p.data.mul_(1 - lr * weight_decay)               # 权重衰减
            p.data.addcdiv_(exp_avg, denom, value=-step_size) # Adam 更新

    return loss
```

---

## 核心概念总结

### 1. `self.param_groups` 结构
```python
self.param_groups = [
    {
        'params': [参数1, 参数2, ...],
        'lr': 0.001,
        'betas': (0.9, 0.999),
        'eps': 1e-8,
        'weight_decay': 0.01
    }
]
```

### 2. `self.state` 结构
```python
self.state = {
    参数1: {
        'step': 100,
        'exp_avg': torch.Tensor(...),     # 一阶矩 m_t
        'exp_avg_sq': torch.Tensor(...)   # 二阶矩 v_t
    },
    参数2: {
        'step': 100,
        'exp_avg': ...,
        'exp_avg_sq': ...
    }
}
```

### 3. 访问方式
```python
# 访问超参数
lr = group['lr']
beta1, beta2 = group['betas']

# 访问参数状态
state = self.state[p]
exp_avg = state['exp_avg']
step_count = state['step']
```

---

## 记忆口诀

**三层循环要记牢：**
1. `for group in self.param_groups:` - 遍历参数组
2. `for p in group['params']:` - 遍历参数
3. `state = self.state[p]` - 获取该参数的状态

**状态管理三步走：**
1. 获取状态：`state = self.state[p]`
2. 检查初始化：`if len(state) == 0: ...`
3. 使用状态：`exp_avg = state['exp_avg']`

**数据类型要分清：**
- `self.param_groups` → list（列表）
- `group` → dict（字典）
- `group['params']` → list（参数列表）
- `p` → Tensor（单个参数）
- `self.state` → dict（字典）
- `self.state[p]` → dict（该参数的状态字典）

---

## 调试技巧

### 1. 打印数据类型
```python
print(f"type(g) = {type(g)}")  # 发现是 list 而不是 Tensor
print(f"g = {g}")               # 查看具体内容
```

### 2. 检查状态结构
```python
print(f"self.state.keys() = {self.state.keys()}")  # 查看有哪些参数
for k, v in self.state.items():
    print(f"参数: {k.shape}, 状态: {v.keys()}")
```

### 3. 验证形状
```python
print(f"p.shape = {p.shape}")
print(f"grad.shape = {grad.shape}")
print(f"exp_avg.shape = {exp_avg.shape}")
# 确保形状匹配
```

---

## 关键要点

1. **每个参数独立管理**：不要所有参数共享状态
2. **逐个处理**：在循环中处理单个参数，不要收集成列表再处理
3. **两层字典**：`self.state[参数][状态名]`
4. **通用性**：遍历所有参数组，不要硬编码 `[0]`

希望这份复盘文档能帮助你深入理解 AdamW 优化器的实现！
