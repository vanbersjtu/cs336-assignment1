import torch
import matplotlib.pyplot as plt
import math

class SGD(torch.optim.Optimizer):
    def __init__(self, params, lr: float = 1e-3):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr}
        super().__init__(params, defaults)

    def step(self, closure=None):
        loss = None if closure is None else closure()

        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p]
                t = state.get("t", 0)          # 迭代次数
                grad = p.grad.data             # 梯度
                p.data -= lr / math.sqrt(t + 1) * grad  # 原地更新
                state["t"] = t + 1             # 计数 +1

        return loss


# 测试不同的学习率
learning_rates = [10, 100, 1000]
num_iterations = 30
results = {}

# 设置随机种子以确保初始权重相同
torch.manual_seed(42)
initial_weights = 5 * torch.randn((10, 10))

for lr in learning_rates:
    # 为每个学习率创建新的权重副本
    weights = torch.nn.Parameter(initial_weights.clone())
    opt = SGD([weights], lr=lr)

    losses = []

    for t in range(num_iterations):
        opt.zero_grad()
        loss = (weights ** 2).mean()
        losses.append(loss.cpu().item())
        loss.backward()
        opt.step()

    results[lr] = losses
    print(f"lr={lr}: 最终 loss = {losses[-1]:.6f}")

# 绘制结果
plt.figure(figsize=(10, 6))

for lr in learning_rates:
    plt.plot(range(num_iterations), results[lr], marker='o', label=f'lr={lr}')

plt.xlabel('Iteration (t)', fontsize=12)
plt.ylabel('Loss', fontsize=12)
plt.title('Loss vs Iteration for Different Learning Rates', fontsize=14)
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)
plt.yscale('log')  # 使用对数坐标便于观察

# 保存图像
plt.savefig('/Users/xiaoxiaobo/CS336/assignment1/lr_comparison.png', dpi=300, bbox_inches='tight')
print("\n图像已保存到: /Users/xiaoxiaobo/CS336/assignment1/lr_comparison.png")

plt.show()
