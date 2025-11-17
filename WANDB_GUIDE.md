# 🎯 Wandb 训练结果查看指南

## ✅ 训练已成功 - 数据已上传!

你的训练已经成功完成,所有数据都已上传到 Wandb。

---

## 📊 查看训练结果的三种方式

### 方式 1: 直接访问链接 (最快)

点击这个链接直接查看:
```
https://wandb.ai/friedenbrono-shanghai-jiaoda-onlly-co-/tinystories-gpt/runs/4bzzou81
```

### 方式 2: 通过 Wandb 网站

1. 访问 https://wandb.ai
2. 登录你的账号 (friedenbrono-shanghai-jiaoda-onlly-co-)
3. 点击左侧导航栏的 **"Projects"**
4. 找到并点击 **"tinystories-gpt"** 项目
5. 查看运行记录 **"quick-test"**

### 方式 3: 查看项目总览

项目总览页面:
```
https://wandb.ai/friedenbrono-shanghai-jiaoda-onlly-co-/tinystories-gpt
```

---

## 📈 你能看到的可视化内容

### 1. **训练曲线 (Charts)**

#### Train Loss
- X轴: Iteration (0-99)
- Y轴: Loss 值
- 趋势: 应该看到loss逐渐下降

#### Validation Loss
- 每20步评估一次
- 用于监控模型是否过拟合

#### Learning Rate
- 显示学习率调度策略
- 包含 warmup 阶段(前10步)

### 2. **系统指标 (System)**
- CPU 使用率
- 内存占用
- 运行时间

### 3. **配置信息 (Overview → Config)**
```yaml
vocab_size: 1000
context_length: 64
d_model: 128
num_layers: 2
num_heads: 4
d_ff: 512
batch_size: 4
max_iters: 100
lr: 0.0003
...
```

### 4. **摘要统计 (Overview → Summary)**
```
最终迭代: 99
最终 train/loss: 6.78726
最终 val/loss: 6.94713
最终 learning rate: 4e-05
```

---

## 🐛 为什么之前找不到数据?

### 问题1: Notebook Cell 18 训练失败
```python
# ❌ 错误代码(第31行):
save_checkpoint(weights, iteration, optimizer, config)

# ✅ 正确应该是:
save_checkpoint(savePath, weights, optimizer, iteration)
```
**结果**: 参数顺序错误导致训练崩溃在第0步

### 问题2: Notebook Cell 21/23 训练未执行
```python
# ❌ train_with_wandb 函数中:
loss, lr = None, None  # TODO: train_step(...)

if loss is None:
    print("⚠️  train_step 未实现，跳过训练")
    break
```
**结果**: 训练直接跳过,wandb 没有收到任何数据

---

## ✅ 修复方案

我创建了两个可用的脚本:

### 1. `quick_test_wandb.py` ✅ 已验证成功
- 小模型 (2层, 128维)
- 100步训练
- **可以立即运行**
- 约2分钟完成
- wandb 结果: https://wandb.ai/.../tinystories-gpt/runs/4bzzou81

运行方式:
```bash
python quick_test_wandb.py
```

### 2. `fixed_training_with_wandb.py`
- 完整模型 (4层, 512维)
- 支持真实数据或虚拟数据
- 修复了所有bug
- 适合长时间训练

运行方式:
```bash
python fixed_training_with_wandb.py
```

---

## 📊 Wandb 界面功能介绍

### 左侧导航栏
- **Overview**: 运行摘要和配置
- **Charts**: 所有可视化图表
- **System**: 系统资源监控
- **Logs**: 控制台输出
- **Files**: 上传的文件

### 顶部工具栏
- **Compare**: 对比多次运行
- **Sweep**: 超参数扫描
- **Reports**: 生成报告
- **Share**: 分享结果

### 图表交互
- **缩放**: 鼠标滚轮
- **平移**: 拖动图表
- **下载**: 点击图表右上角的下载按钮
- **全屏**: 双击图表

---

## 🔧 常见问题

### Q1: 为什么我看不到图表?
A:
1. 确认已登录 wandb.ai
2. 检查网络连接
3. 刷新页面 (Ctrl+R)

### Q2: 如何对比多次训练?
A:
1. 在项目页面选中多个运行
2. 点击 **Compare** 按钮
3. 所有图表会叠加显示

### Q3: 如何下载数据?
A:
1. 进入运行详情页
2. 点击 **Files** 标签
3. 下载 `wandb-history.jsonl` 或 `wandb-summary.json`

### Q4: 训练中断了怎么办?
A: Wandb 会保存中断前的所有数据,你可以:
- 查看已记录的部分
- 使用 `wandb.init(resume="allow")` 恢复训练

---

## 🎯 下一步

### 运行完整训练
```bash
python fixed_training_with_wandb.py
```

### 实验不同配置
修改 `config` 字典中的超参数:
```python
config = {
    'd_model': 256,  # 尝试不同的模型大小
    'lr': 1e-3,      # 尝试不同的学习率
    'batch_size': 16, # 尝试不同的batch size
    ...
}
```

### 对比结果
在 wandb 中对比不同配置的效果,找到最佳超参数!

---

## 📚 更多资源

- Wandb 文档: https://docs.wandb.ai
- 教程: https://www.wandb.courses
- 社区: https://wandb.ai/site/community

---

**🎉 恭喜! 你已经成功完成了训练并使用 wandb 记录数据!**
