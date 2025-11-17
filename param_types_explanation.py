"""
详细解释 param_groups 和参数 p 的类型
"""
import torch

# 创建一个简单的模型
model = torch.nn.Sequential(
    torch.nn.Linear(10, 5),  # 第一层：weight 形状 (5, 10), bias 形状 (5,)
    torch.nn.Linear(5, 2),   # 第二层：weight 形状 (2, 5),  bias 形状 (2,)
)

# 创建优化器
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, betas=(0.9, 0.999))

print("=" * 70)
print("1. param_groups 的类型和内容")
print("=" * 70)

print(f"\ntype(optimizer.param_groups) = {type(optimizer.param_groups)}")
print(f"len(optimizer.param_groups) = {len(optimizer.param_groups)}")
print(f"\n第一个参数组的类型:")
print(f"type(optimizer.param_groups[0]) = {type(optimizer.param_groups[0])}")

print(f"\n第一个参数组的键:")
print(f"optimizer.param_groups[0].keys() = {optimizer.param_groups[0].keys()}")

print(f"\n第一个参数组的内容（除了 params）:")
for key, value in optimizer.param_groups[0].items():
    if key != 'params':
        print(f"  {key}: {value} (type: {type(value).__name__})")

print("\n" + "=" * 70)
print("2. 'params' 列表中的参数")
print("=" * 70)

params_list = optimizer.param_groups[0]['params']
print(f"\ntype(optimizer.param_groups[0]['params']) = {type(params_list)}")
print(f"len(optimizer.param_groups[0]['params']) = {len(params_list)}")

print(f"\n模型有 {len(params_list)} 个参数:")
for i, p in enumerate(params_list):
    print(f"\n参数 {i}:")
    print(f"  类型: {type(p)}")
    print(f"  形状: {p.shape}")
    print(f"  数据类型: {p.dtype}")
    print(f"  是 Tensor: {isinstance(p, torch.Tensor)}")
    print(f"  元素总数: {p.numel()}")

    # 判断是权重还是偏置
    if len(p.shape) == 2:
        print(f"  这是一个权重矩阵")
    elif len(p.shape) == 1:
        print(f"  这是一个偏置向量")

print("\n" + "=" * 70)
print("3. 可视化整体结构")
print("=" * 70)

print("""
optimizer.param_groups
    │
    └─── [0] ────────────────────> {'params': [...], 'lr': 0.001, 'betas': (0.9, 0.999), ...}
              ↑                                │
              字典 (dict)                       │
                                               │
                                               └─── ['params'] ──> [param0, param1, param2, param3]
                                                                      ↑       ↑       ↑       ↑
                                                                    Tensor  Tensor  Tensor  Tensor
                                                                    (5,10)  (5,)    (2,5)   (2,)
                                                                    权重    偏置    权重    偏置
""")

print("\n" + "=" * 70)
print("4. 在优化器中如何访问")
print("=" * 70)

print("""
for group in self.param_groups:
    # group 是字典，包含 'params', 'lr', 'betas' 等

    for p in group['params']:
        # p 是单个 Tensor（可能是权重矩阵或偏置向量）
        # p.shape 可能是 (5, 10) 或 (5,) 等

        state = self.state[p]
        # state 是该参数 p 的状态字典
        # state['exp_avg'] 的形状和 p 完全一样
        # state['exp_avg_sq'] 的形状也和 p 完全一样
""")

print("\n" + "=" * 70)
print("5. 每个参数独立维护状态的含义")
print("=" * 70)

# 模拟第一次调用 step()
for group in optimizer.param_groups:
    for p in group['params']:
        state = optimizer.state[p]

        if len(state) == 0:  # 初始化
            state['step'] = 0
            state['exp_avg'] = torch.zeros_like(p)
            state['exp_avg_sq'] = torch.zeros_like(p)

            print(f"\n参数形状: {p.shape}")
            print(f"  exp_avg 形状: {state['exp_avg'].shape}")
            print(f"  exp_avg_sq 形状: {state['exp_avg_sq'].shape}")
            print(f"  ✅ 一阶矩和二阶矩的形状与参数完全一致！")

print("\n" + "=" * 70)
print("6. 数值 vs 矩阵 vs 字典 总结")
print("=" * 70)

print("""
类型对比：
┌─────────────────────────────────┬──────────────┬─────────────────┐
│ 表达式                          │ 类型         │ 示例/说明       │
├─────────────────────────────────┼──────────────┼─────────────────┤
│ param_groups                    │ list         │ [字典1, 字典2]  │
│ param_groups[0]                 │ dict         │ {'params': ...} │
│ param_groups[0]['lr']           │ float        │ 0.001           │
│ param_groups[0]['betas']        │ tuple        │ (0.9, 0.999)    │
│ param_groups[0]['params']       │ list         │ [张量1, 张量2]  │
│ param_groups[0]['params'][0]    │ Tensor       │ 形状 (5, 10)    │
│ p (循环中)                      │ Tensor       │ 形状 (5, 10)    │
│ p.shape                         │ torch.Size   │ (5, 10)         │
│ self.state                      │ dict         │ {参数: 状态}    │
│ self.state[p]                   │ dict         │ {'step': 0, ...}│
│ self.state[p]['exp_avg']        │ Tensor       │ 形状 (5, 10)    │
└─────────────────────────────────┴──────────────┴─────────────────┘
""")

print("\n关键理解：")
print("1. param_groups[0] 是一个字典，不是数值也不是矩阵")
print("2. 'p' 是一个 Tensor（张量），可能是矩阵或向量")
print("3. 每个参数 p 都有自己形状相同的 exp_avg 和 exp_avg_sq")
print("4. 一个模型有多个参数（每一层的权重和偏置都是独立的参数）")
