"""
理解 torch.nn.Parameter 和 .grad 属性
"""
import torch
import torch.nn as nn

print("=" * 60)
print("1. 什么是 Parameter？")
print("=" * 60)

# 创建一个简单的神经网络层
layer = nn.Linear(3, 2)  # 输入3维，输出2维

print(f"\n这个 Linear 层有以下参数：")
for name, param in layer.named_parameters():
    print(f"  {name}: shape={param.shape}, 是tensor吗? {isinstance(param, torch.Tensor)}")
    print(f"         类型: {type(param)}")
    print(f"         值:\n{param.data}\n")

# 每个 parameter 就是一个 tensor
# weight 的 shape 是 (2, 3)，因为输出2维，输入3维
# bias 的 shape 是 (2,)，因为输出2维

print("=" * 60)
print("2. 什么时候 parameter 会有 .grad？")
print("=" * 60)

# 初始状态：没有梯度
print(f"\n初始状态（训练前）：")
for name, param in layer.named_parameters():
    print(f"  {name}.grad = {param.grad}")  # 都是 None

# 进行一次前向传播和反向传播
input_data = torch.randn(1, 3)  # batch_size=1, 输入维度=3
output = layer(input_data)

# 假设我们的损失是输出的平方和
loss = (output ** 2).sum()

print(f"\n前向传播：")
print(f"  输入: {input_data}")
print(f"  输出: {output}")
print(f"  损失: {loss.item()}")

# 反向传播 - 这会计算梯度！
loss.backward()

print(f"\n反向传播后（现在有梯度了）：")
for name, param in layer.named_parameters():
    print(f"  {name}.grad 的 shape = {param.grad.shape}")
    print(f"  {name}.grad =\n{param.grad}\n")

# 所以：parameter.grad 是在 backward() 之后才有值的！

print("=" * 60)
print("3. 多个 parameter 的情况")
print("=" * 60)

# 创建一个有多层的网络
model = nn.Sequential(
    nn.Linear(4, 3),  # 第1层：weight (3,4) + bias (3,)
    nn.ReLU(),
    nn.Linear(3, 2),  # 第2层：weight (2,3) + bias (2,)
    nn.Linear(2, 1),  # 第3层：weight (1,2) + bias (1,)
)

print(f"\n这个模型有 {len(list(model.parameters()))} 个参数：")
for i, param in enumerate(model.parameters()):
    print(f"  参数 {i}: shape={param.shape}")

# 前向传播 + 反向传播
input_data = torch.randn(5, 4)  # batch_size=5, 输入维度=4
output = model(input_data)
loss = output.sum()
loss.backward()

print(f"\n反向传播后，每个参数都有梯度：")
for i, param in enumerate(model.parameters()):
    if param.grad is not None:
        print(f"  参数 {i}: grad.shape={param.grad.shape}, grad 的 L2 范数={torch.norm(param.grad).item():.4f}")

print("\n" + "=" * 60)
print("4. 关键理解")
print("=" * 60)
print("""
- 每个 Parameter 就是一个 tensor（存储权重或偏置）
- parameter.grad 也是一个 tensor（存储对应参数的梯度）
- parameter.grad 在 loss.backward() 之后才有值
- 一个模型有多个 parameters（比如每层的 weight 和 bias）
- 梯度裁剪要处理的是"所有这些 parameters 的所有 grads"
""")

print("=" * 60)
print("5. 梯度裁剪要做什么？")
print("=" * 60)

print("\n假设我们要把总梯度限制在 L2 范数 = 1.0")

# 计算总 L2 范数
total_norm = torch.sqrt(
    sum(torch.sum(p.grad ** 2) for p in model.parameters() if p.grad is not None)
)

print(f"\n当前所有参数的总 L2 范数 = {total_norm.item():.4f}")

max_l2_norm = 1.0
if total_norm > max_l2_norm:
    print(f"超过限制！需要裁剪")
    clip_coef = max_l2_norm / total_norm
    print(f"缩放系数 = {clip_coef.item():.4f}")

    for p in model.parameters():
        if p.grad is not None:
            p.grad.mul_(clip_coef)  # 原地乘以缩放系数

    # 验证
    new_total_norm = torch.sqrt(
        sum(torch.sum(p.grad ** 2) for p in model.parameters() if p.grad is not None)
    )
    print(f"裁剪后的总 L2 范数 = {new_total_norm.item():.4f}")
else:
    print(f"未超过限制，无需裁剪")
