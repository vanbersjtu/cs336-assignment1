"""
验证 params[i] 代表什么
"""
import torch

# 创建一个两层神经网络
model = torch.nn.Sequential(
    torch.nn.Linear(10, 5),  # 第一层
    torch.nn.Linear(5, 2),   # 第二层
)

print("=" * 70)
print("模型结构")
print("=" * 70)
print(model)

print("\n" + "=" * 70)
print("参数详情")
print("=" * 70)

params = list(model.parameters())
print(f"\n总共有 {len(params)} 个参数张量\n")

for i, p in enumerate(params):
    print(f"params[{i}]:")
    print(f"  形状: {p.shape}")
    print(f"  类型: {type(p)}")

    # 判断是哪一层的哪个参数
    if i == 0:
        print(f"  说明: 第一层的权重矩阵 (model[0].weight)")
    elif i == 1:
        print(f"  说明: 第一层的偏置向量 (model[0].bias)")
    elif i == 2:
        print(f"  说明: 第二层的权重矩阵 (model[1].weight)")
    elif i == 3:
        print(f"  说明: 第二层的偏置向量 (model[1].bias)")
    print()

print("=" * 70)
print("验证：params[i] 是单个张量，不是一层的所有参数")
print("=" * 70)

print(f"\nparams[0] 是否等于 model[0].weight? {params[0] is model[0].weight}")
print(f"params[1] 是否等于 model[0].bias?  {params[1] is model[0].bias}")
print(f"params[2] 是否等于 model[1].weight? {params[2] is model[1].weight}")
print(f"params[3] 是否等于 model[1].bias?  {params[3] is model[1].bias}")

print("\n" + "=" * 70)
print("一层有多少个参数？")
print("=" * 70)

print(f"\n第一层 (Linear(10, 5)) 有 {len(list(model[0].parameters()))} 个参数张量:")
for i, p in enumerate(model[0].parameters()):
    print(f"  参数 {i}: 形状 {p.shape}")

print(f"\n第二层 (Linear(5, 2)) 有 {len(list(model[1].parameters()))} 个参数张量:")
for i, p in enumerate(model[1].parameters()):
    print(f"  参数 {i}: 形状 {p.shape}")

print("\n" + "=" * 70)
print("在优化器中的遍历方式")
print("=" * 70)

optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

print(f"\noptimizer.param_groups[0]['params'] 有 {len(optimizer.param_groups[0]['params'])} 个参数:")

for i, p in enumerate(optimizer.param_groups[0]['params']):
    print(f"\n第 {i} 个参数 (p):")
    print(f"  形状: {p.shape}")
    print(f"  这是一个单独的张量，不是一层的所有参数")

    # 在优化器中，我们逐个处理每个张量
    print(f"  优化器会为这个张量创建:")
    print(f"    - exp_avg: 形状 {p.shape}")
    print(f"    - exp_avg_sq: 形状 {p.shape}")

print("\n" + "=" * 70)
print("总结")
print("=" * 70)
print("""
关键理解：
1. params[i] 是单个张量（Tensor），不是一层的参数
2. 一层 Linear 有 2 个参数张量：weight 和 bias
3. 两层网络共有 4 个参数张量：weight1, bias1, weight2, bias2
4. 优化器遍历时，for p in group['params'] 中的 p 是单个张量
5. 每个张量 p 都有自己独立的 exp_avg 和 exp_avg_sq

参数索引对应关系：
  params[0] = 第一层的 weight (单个张量)
  params[1] = 第一层的 bias   (单个张量)
  params[2] = 第二层的 weight (单个张量)
  params[3] = 第二层的 bias   (单个张量)

NOT:
  params[0] = 第一层的所有参数 ❌ (这是错误的理解)
""")
