from collections.abc import Callable
from typing import Optional
import torch
import math

class SGD(torch.optim.Optimizer):
    def __init__(self, params, lr: float = 1e-3):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr}
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None) -> Optional[float]:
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

import torch
  # 把上面提供的 SGD 类存为 your_sgd_file.py

weights = torch.nn.Parameter(5 * torch.randn((10, 10)))
opt = SGD([weights], lr=1e1)

for t in range(10):          # 原图写成 10o → 100
    opt.zero_grad()           # 清空梯度
    loss = (weights ** 2).mean()
    print(loss.cpu().item()) 
     # 观察收敛
    loss.backward()           # 反向传播
    opt.step()                # 自定义更新