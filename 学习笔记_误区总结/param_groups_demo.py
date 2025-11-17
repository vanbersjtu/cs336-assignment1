#!/usr/bin/env python3
"""
param_groups 交互式演示
运行这个脚本可以直观理解 param_groups 的结构
"""

import torch
import torch.nn as nn
from torch.optim import Adam, SGD

print("=" * 70)
print("PyTorch param_groups 交互式演示")
print("=" * 70)

# ============================================
# 示例 1: 单组参数（最常见）
# ============================================

print("\n" + "=" * 70)
print("示例 1: 单组参数")
print("=" * 70)

# 创建简单模型
model1 = nn.Linear(10, 5)

# 创建优化器 - 单组参数
optimizer1 = Adam(
    model1.parameters(),  # 所有参数在一组
    lr=0.001,
    weight_decay=0.01
)

print(f"\n✓ 创建了优化器")
print(f"  参数组数量: {len(optimizer1.param_groups)}")

print(f"\n第 0 组参数:")
group0 = optimizer1.param_groups[0]
print(f"  学习率:       {group0['lr']}")
print(f"  权重衰减:     {group0['weight_decay']}")
print(f"  betas:        {group0['betas']}")
print(f"  参数数量:     {len(group0['params'])}")

print(f"\n该组参数详情:")
for i, param in enumerate(group0['params']):
    print(f"  参数 {i}: shape={param.shape}, numel={param.numel()}")

# ============================================
# 示例 2: 多组参数（不同学习率）
# ============================================

print("\n" + "=" * 70)
print("示例 2: 多组参数（不同学习率）")
print("=" * 70)

# 创建多层模型
class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(10, 20)
        self.layer2 = nn.Linear(20, 30)
        self.layer3 = nn.Linear(30, 5)

    def forward(self, x):
        x = torch.relu(self.layer1(x))
        x = torch.relu(self.layer2(x))
        return self.layer3(x)

model2 = MyModel()

# 创建优化器 - 三组参数，不同学习率
optimizer2 = Adam([
    {'params': model2.layer1.parameters(), 'lr': 1e-4, 'weight_decay': 0.01},
    {'params': model2.layer2.parameters(), 'lr': 1e-3, 'weight_decay': 0.001},
    {'params': model2.layer3.parameters(), 'lr': 1e-2, 'weight_decay': 0.0},
])

print(f"\n✓ 创建了优化器")
print(f"  参数组数量: {len(optimizer2.param_groups)}")

for i, group in enumerate(optimizer2.param_groups):
    print(f"\n第 {i} 组参数:")
    print(f"  学习率:       {group['lr']}")
    print(f"  权重衰减:     {group['weight_decay']}")
    print(f"  参数数量:     {len(group['params'])}")
    total_params = sum(p.numel() for p in group['params'])
    print(f"  参数总量:     {total_params:,}")

# ============================================
# 示例 3: 访问和修改 param_groups
# ============================================

print("\n" + "=" * 70)
print("示例 3: 访问和修改 param_groups")
print("=" * 70)

print("\n原始学习率:")
for i, group in enumerate(optimizer2.param_groups):
    print(f"  第 {i} 组: lr = {group['lr']}")

# 修改第 0 组的学习率
print("\n修改第 0 组的学习率...")
optimizer2.param_groups[0]['lr'] = 5e-5

print("\n修改后的学习率:")
for i, group in enumerate(optimizer2.param_groups):
    print(f"  第 {i} 组: lr = {group['lr']}")

# 修改所有组的学习率（学习率衰减）
print("\n对所有组应用学习率衰减 (×0.1)...")
for group in optimizer2.param_groups:
    group['lr'] *= 0.1

print("\n衰减后的学习率:")
for i, group in enumerate(optimizer2.param_groups):
    print(f"  第 {i} 组: lr = {group['lr']}")

# ============================================
# 示例 4: 实际训练中的使用
# ============================================

print("\n" + "=" * 70)
print("示例 4: 训练中如何使用 param_groups")
print("=" * 70)

# 重新创建优化器
optimizer3 = Adam([
    {'params': model2.layer1.parameters(), 'lr': 1e-4},
    {'params': model2.layer2.parameters(), 'lr': 1e-3},
    {'params': model2.layer3.parameters(), 'lr': 1e-2},
])

print("\n模拟训练循环...")

# 生成假数据
x = torch.randn(5, 10)
y = torch.randn(5, 5)

# 训练一步
output = model2(x)
loss = ((output - y) ** 2).mean()

print(f"初始 loss: {loss.item():.4f}")

optimizer3.zero_grad()
loss.backward()

# 检查每组参数的梯度
print("\n每组参数的梯度状态:")
for i, group in enumerate(optimizer3.param_groups):
    has_grad = all(p.grad is not None for p in group['params'])
    print(f"  第 {i} 组: {'✓ 有梯度' if has_grad else '✗ 无梯度'}")

optimizer3.step()

# 再次前向传播查看loss
output = model2(x)
loss_after = ((output - y) ** 2).mean()
print(f"\n更新后 loss: {loss_after.item():.4f}")
print(f"Loss 变化: {loss.item() - loss_after.item():.6f}")

# ============================================
# 示例 5: 常见使用模式
# ============================================

print("\n" + "=" * 70)
print("示例 5: 常见使用模式")
print("=" * 70)

# 模式 1: 微调预训练模型
print("\n模式 1: 微调预训练模型")
print("-" * 50)

pretrained_layers = nn.Sequential(
    nn.Linear(10, 20),
    nn.ReLU(),
    nn.Linear(20, 30)
)
new_head = nn.Linear(30, 5)

optimizer_finetune = Adam([
    {'params': pretrained_layers.parameters(), 'lr': 1e-5},  # 小lr保持稳定
    {'params': new_head.parameters(), 'lr': 1e-3},           # 大lr快速学习
])

print("预训练层学习率:", optimizer_finetune.param_groups[0]['lr'])
print("新头部学习率:  ", optimizer_finetune.param_groups[1]['lr'])

# 模式 2: 不同的正则化策略
print("\n模式 2: 不同的正则化策略")
print("-" * 50)

# 分离 bias 和 weight
params_with_decay = []
params_no_decay = []

for name, param in model2.named_parameters():
    if 'bias' in name:
        params_no_decay.append(param)
    else:
        params_with_decay.append(param)

optimizer_decay = Adam([
    {'params': params_with_decay, 'weight_decay': 0.01},  # 权重衰减
    {'params': params_no_decay, 'weight_decay': 0.0},     # 无衰减
], lr=1e-3)

print("权重参数数量:", len(optimizer_decay.param_groups[0]['params']))
print("偏置参数数量:", len(optimizer_decay.param_groups[1]['params']))

# ============================================
# 示例 6: 遍历 param_groups 的正确方式
# ============================================

print("\n" + "=" * 70)
print("示例 6: 如何正确遍历 param_groups")
print("=" * 70)

print("\n✓ 正确方式:")
print("-" * 50)
print("""
for group in self.param_groups:  # 遍历所有组
    lr = group['lr']
    for p in group['params']:     # 遍历每组的所有参数
        # 更新参数
        p.data -= lr * p.grad
""")

print("\n✗ 错误方式:")
print("-" * 50)
print("""
# 只处理第一组，其他组的参数不会更新！
group = self.param_groups[0]
for p in group['params']:
    p.data -= lr * p.grad
""")

# ============================================
# 示例 7: 调试技巧
# ============================================

print("\n" + "=" * 70)
print("示例 7: 调试技巧")
print("=" * 70)

def print_optimizer_info(optimizer, name="优化器"):
    """打印优化器的详细信息"""
    print(f"\n{name} 信息:")
    print("-" * 50)
    print(f"参数组数量: {len(optimizer.param_groups)}")

    total_params = 0
    for i, group in enumerate(optimizer.param_groups):
        num_params = sum(p.numel() for p in group['params'])
        total_params += num_params

        print(f"\n第 {i} 组:")
        print(f"  学习率:         {group['lr']}")
        print(f"  权重衰减:       {group.get('weight_decay', 0)}")
        print(f"  参数数量:       {len(group['params'])}")
        print(f"  参数总量:       {num_params:,}")

    print(f"\n总参数量: {total_params:,}")

# 使用调试函数
print_optimizer_info(optimizer2, "多组参数优化器")

# ============================================
# 总结
# ============================================

print("\n" + "=" * 70)
print("总结")
print("=" * 70)

print("""
1. param_groups 是一个列表 (list)
   optimizer.param_groups = [{...}, {...}, ...]

2. 每个元素是一个字典 (dict)
   {'params': [...], 'lr': 0.001, 'weight_decay': 0.01, ...}

3. 可以给不同参数设置不同的超参数
   - 不同的学习率
   - 不同的权重衰减
   - 不同的 momentum 等

4. optimizer.step() 必须处理所有组
   for group in self.param_groups:
       for p in group['params']:
           # 更新参数

5. 常见用途:
   - 微调预训练模型（不同层不同lr）
   - 不同正则化策略（bias 不衰减）
   - 学习率调度（动态调整某组lr）
""")

print("\n✓ 演示完成！")
print("=" * 70)
