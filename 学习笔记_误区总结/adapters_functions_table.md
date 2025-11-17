# Adapters.py 函数详细表格

## 1. 基础激活和归一化函数

| 函数名 | 输入参数 | 输入Shape | 输出 | 输出Shape | 功能说明 |
|--------|----------|-----------|------|-----------|----------|
| **run_gelu** | `in_features: FloatTensor` | `(*)` 任意shape | `FloatTensor` | `(*)` 与输入相同 | GELU激活函数: 0.5 * x * (1 + erf(x/√2)) |
| **run_softmax** | `in_features: FloatTensor`<br>`dim: int` | `(*)` 任意shape<br>标量 | `FloatTensor` | `(*)` 与输入相同 | 在指定维度进行softmax归一化 |
| **run_rmsnorm** | `d_model: int`<br>`eps: float`<br>`weights: dict[str, FloatTensor]`<br>`in_features: FloatTensor` | 标量<br>标量<br>`{'weight': (d_model,)}`<br>`(*, d_model)` | `FloatTensor` | `(*, d_model)` | RMS归一化: x / sqrt(mean(x²) + eps) * weight |

---

## 2. 前馈网络

| 函数名 | 输入参数 | 输入Shape | 输出 | 输出Shape | 功能说明 |
|--------|----------|-----------|------|-----------|----------|
| **run_positionwise_feedforward** | `d_model: int`<br>`d_ff: int`<br>`weights: dict[str, FloatTensor]`<br>`in_features: FloatTensor` | 标量<br>标量<br>`{'w1.weight': (d_ff, d_model),`<br>`'w2.weight': (d_model, d_ff)}`<br>`(batch, seq_len, d_model)` | `FloatTensor` | `(batch, seq_len, d_model)` | 两层FFN: W2(GELU(W1(x))) |

---

## 3. 注意力机制

| 函数名 | 输入参数 | 输入Shape | 输出 | 输出Shape | 功能说明 |
|--------|----------|-----------|------|-----------|----------|
| **run_scaled_dot_product_attention** | `K: FloatTensor`<br>`Q: FloatTensor`<br>`V: FloatTensor`<br>`mask: Optional[BoolTensor]`<br>`pdrop: Optional[float]` | `(batch, ..., seq_len, d_key)`<br>`(batch, ..., seq_len, d_key)`<br>`(batch, ..., seq_len, d_value)`<br>`(seq_len, seq_len)` 或 None<br>标量 或 None | `FloatTensor` | `(batch, ..., seq_len, d_value)` | 缩放点积注意力:<br>softmax(QK^T/√d_k)V<br>支持mask和dropout |
| **run_multihead_self_attention** | `d_model: int`<br>`num_heads: int`<br>`attn_pdrop: float`<br>`weights: dict[str, FloatTensor]`<br>`in_features: FloatTensor` | 标量<br>标量<br>标量<br>`{'q_heads.{i}.weight': (d_key, d_model),`<br>`'k_heads.{i}.weight': (d_key, d_model),`<br>`'v_heads.{i}.weight': (d_value, d_model),`<br>`'output_proj.weight': (d_model, d_value*num_heads)}`<br>其中 i ∈ [0, num_heads-1]<br>`(batch, seq_len, d_model)` | `FloatTensor` | `(batch, seq_len, d_model)` | 多头自注意力:<br>1. 批量QKV投影<br>2. 分头计算attention<br>3. 拼接并输出投影 |

---

## 4. Transformer模块

| 函数名 | 输入参数 | 输入Shape | 输出 | 输出Shape | 功能说明 |
|--------|----------|-----------|------|-----------|----------|
| **run_transformer_block** | `d_model: int`<br>`num_heads: int`<br>`d_ff: int`<br>`attn_pdrop: float`<br>`residual_pdrop: float`<br>`weights: dict[str, FloatTensor]`<br>`in_features: FloatTensor` | 标量<br>标量<br>标量<br>标量<br>标量<br>`{'attn.q_proj.weight': (num_heads*d_key, d_model),`<br>`'attn.k_proj.weight': (num_heads*d_key, d_model),`<br>`'attn.v_proj.weight': (num_heads*d_value, d_model),`<br>`'attn.output_proj.weight': (d_model, num_heads*d_value),`<br>`'ln1.weight': (d_model,),`<br>`'ffn.w1.weight': (d_ff, d_model),`<br>`'ffn.w2.weight': (d_model, d_ff),`<br>`'ln2.weight': (d_model,)}`<br>`(batch, seq_len, d_model)` | `FloatTensor` | `(batch, seq_len, d_model)` | Pre-norm Transformer块:<br>1. x = x + dropout(MHA(norm(x)))<br>2. x = x + dropout(FFN(norm(x))) |
| **run_transformer_lm** | `vocab_size: int`<br>`context_length: int`<br>`d_model: int`<br>`num_layers: int`<br>`num_heads: int`<br>`d_ff: int`<br>`attn_pdrop: float`<br>`residual_pdrop: float`<br>`weights: dict[str, FloatTensor]`<br>`in_indices: LongTensor` | 标量<br>标量<br>标量<br>标量<br>标量<br>标量<br>标量<br>标量<br>`{'token_embeddings.weight': (vocab_size, d_model),`<br>`'position_embeddings.weight': (context_length, d_model),`<br>`'layers.{i}.attn.*': 同上transformer_block,`<br>`'ln_final.weight': (d_model,),`<br>`'lm_head.weight': (vocab_size, d_model)}`<br>其中 i ∈ [0, num_layers-1]<br>`(batch, seq_len)` | `FloatTensor` | `(batch, seq_len, vocab_size)` | 完整Transformer语言模型:<br>1. Token+Position Embedding<br>2. num_layers个Transformer块<br>3. 最终norm和输出投影 |

---

## 5. 损失和优化

| 函数名 | 输入参数 | 输入Shape | 输出 | 输出Shape | 功能说明 |
|--------|----------|-----------|------|-----------|----------|
| **run_cross_entropy** | `inputs: FloatTensor`<br>`targets: LongTensor` | `(batch, num_classes)`<br>`(batch,)` | `FloatTensor` | `()` 标量 | 交叉熵损失:<br>-log(softmax(inputs)[targets])<br>使用log-sum-exp技巧保证数值稳定 |
| **run_gradient_clipping** | `parameters: Iterable[Parameter]`<br>`max_l2_norm: float` | 参数列表<br>标量 | `None` | - | 梯度裁剪:<br>如果 ||grad||_2 > max_norm,<br>则 grad *= max_norm / ||grad||_2<br>**原地修改参数的.grad** |
| **AdamW.step** | `self` (包含param_groups)<br>`closure: Optional[Callable]` | optimizer状态<br>可选的loss计算函数 | `Optional[float]` | 标量或None | AdamW优化步骤:<br>1. m_t = β1*m + (1-β1)*g<br>2. v_t = β2*v + (1-β2)*g²<br>3. w = w*(1-lr*wd) - lr*m̂/√v̂<br>**原地修改参数** |
| **run_get_lr_cosine_schedule** | `it: int`<br>`max_learning_rate: float`<br>`min_learning_rate: float`<br>`warmup_iters: int`<br>`cosine_cycle_iters: int` | 标量<br>标量<br>标量<br>标量<br>标量 | `float` | 标量 | 余弦学习率调度:<br>- [0, warmup): 线性增长<br>- [warmup, cycle): 余弦衰减<br>- [cycle, ∞): 保持min_lr |

---

## 6. 数据处理

| 函数名 | 输入参数 | 输入Shape | 输出 | 输出Shape | 功能说明 |
|--------|----------|-----------|------|-----------|----------|
| **run_get_batch** | `dataset: ndarray`<br>`batch_size: int`<br>`context_length: int`<br>`device: str` | `(total_tokens,)` 1D数组<br>标量<br>标量<br>字符串 | `(Tensor, Tensor)` | `(batch_size, context_length)`<br>`(batch_size, context_length)` | 随机采样批次:<br>- 输入: dataset[i:i+context_length]<br>- 标签: dataset[i+1:i+context_length+1]<br>返回(inputs, labels) |

---

## 7. 检查点管理

| 函数名 | 输入参数 | 输入Shape | 输出 | 输出Shape | 功能说明 |
|--------|----------|-----------|------|-----------|----------|
| **run_save_checkpoint** | `model: nn.Module`<br>`optimizer: Optimizer`<br>`iteration: int`<br>`out: str/PathLike/BinaryIO` | 模型对象<br>优化器对象<br>标量<br>文件路径 | `None` | - | 保存训练检查点:<br>torch.save({<br>&nbsp;&nbsp;'model': model.state_dict(),<br>&nbsp;&nbsp;'optimizer': optimizer.state_dict(),<br>&nbsp;&nbsp;'iteration': iteration<br>}) |
| **run_load_checkpoint** | `src: str/PathLike/BinaryIO`<br>`model: nn.Module`<br>`optimizer: Optimizer` | 文件路径<br>模型对象<br>优化器对象 | `int` | 标量 | 加载训练检查点:<br>恢复model和optimizer状态<br>返回保存的iteration数 |

---

## 8. BPE Tokenizer

### 8.1 BPETokenizer类方法

| 方法名 | 输入参数 | 输入Shape/Type | 输出 | 输出Shape/Type | 功能说明 |
|--------|----------|----------------|------|----------------|----------|
| **BPETokenizer.__init__** | `vocab: dict[int, bytes]`<br>`merge: list[tuple[bytes, bytes]]`<br>`special_token: list[str]` | 词表字典<br>合并规则列表<br>特殊token列表 | `BPETokenizer` | 实例对象 | 初始化分词器<br>创建vocab_reversed反向字典 |
| **BPETokenizer.from_files** (classmethod) | `vocab_filepath: str`<br>`merges_filepath: str`<br>`special_tokens: Optional[list[str]]` | 文件路径<br>文件路径<br>特殊token列表 | `BPETokenizer` | 实例对象 | 从文件加载:<br>- vocab.txt: id\tvocab_bytes<br>- merges.txt: token1 token2 |
| **BPETokenizer.encode** | `text: str` | 字符串 | `list[int]` | `(num_tokens,)` | 文本编码为token IDs:<br>1. 预分词(regex)<br>2. 应用BPE合并规则<br>3. 转换为IDs |
| **BPETokenizer.encode_iterable** | `iterable: list[str]` | 字符串列表 | `iterator[int]` | 生成器 | 批量编码并yield token IDs |
| **BPETokenizer.decode** | `ids: list[int]` | `(num_tokens,)` | `str` | 字符串 | token IDs解码为文本:<br>查表vocab[id]并拼接bytes<br>用UTF-8解码 |
| **BPETokenizer.process_chunk** (static) | `args: tuple[str, list[str], bool]`<br>(chunk, special_tokens, keep_special) | 字符串元组 | `list[list[bytes]]` | 嵌套列表 | 预分词处理:<br>1. 按special_tokens分割<br>2. 应用GPT-2正则模式<br>3. 转换为字节列表 |

### 8.2 BPE训练函数

| 函数名 | 输入参数 | 输入Shape/Type | 输出 | 输出Shape/Type | 功能说明 |
|--------|----------|----------------|------|----------------|----------|
| **run_train_bpe** | `input_path: str`<br>`vocab_size: int`<br>`special_tokens: list[str]`<br>`num_processes: int` | 文件路径<br>标量<br>字符串列表<br>标量(默认12) | `(dict[int, bytes],`<br>`list[tuple[bytes, bytes]])` | (词表字典,<br>合并规则列表) | BPE训练:<br>1. 初始化256字节词表<br>2. 并行预分词<br>3. 迭代合并最频繁pair<br>直到达到vocab_size |
| **find_chunk_boundaries** | `file: BinaryIO`<br>`desired_num_chunks: int`<br>`split_special_token: bytes` | 文件对象<br>标量<br>字节串 | `list[int]` | `(num_chunks+1,)` | 找文件分块边界:<br>在special_token处分割<br>返回字节偏移量列表 |
| **process_chunk** | `args: tuple[str, int, int, list[str]]`<br>(path, start, end, special_tokens) | 元组 | `list[list[bytes]]` | 嵌套列表 | 处理文件块:<br>1. 读取[start:end]<br>2. 按special_tokens分割<br>3. 应用GPT-2正则预分词 |
| **get_tokenizer** | `vocab: dict[int, bytes]`<br>`merges: list[tuple[bytes, bytes]]`<br>`special_tokens: Optional[list[str]]` | 词表字典<br>合并规则列表<br>特殊token列表 | `BPETokenizer` | 实例对象 | 工厂函数创建BPETokenizer |

---

## 9. AdamW优化器类

| 属性/方法 | 类型/参数 | Shape/默认值 | 说明 |
|-----------|-----------|--------------|------|
| **__init__** | `params: Iterable`<br>`lr: float`<br>`betas: tuple[float, float]`<br>`eps: float`<br>`weight_decay: float` | -<br>1e-3<br>(0.9, 0.999)<br>1e-8<br>0.01 | 初始化优化器<br>设置param_groups和defaults |
| **state** | `dict[Parameter, dict]` | `{param: {'step': int,`<br>`'exp_avg': Tensor,`<br>`'exp_avg_sq': Tensor}}` | 每个参数的优化状态:<br>- step: 迭代次数<br>- exp_avg: 一阶矩估计 m_t<br>- exp_avg_sq: 二阶矩估计 v_t |
| **param_groups** | `list[dict]` | `[{'params': [...],`<br>`'lr': float,`<br>`'betas': tuple,`<br>`'eps': float,`<br>`'weight_decay': float}]` | 参数组列表<br>每组可有不同超参数 |
| **step** | `closure: Optional[Callable]` | 可选 | 执行一步优化<br>**原地更新所有参数** |
| **get_adamw_cls** | - | - | 返回AdamW类对象 |

---

## 关键Shape说明

| 符号 | 含义 | 典型值 |
|------|------|--------|
| `batch` / `batch_size` | 批次大小 | 32, 64, 128 |
| `seq_len` / `sequence_length` | 序列长度 | 128, 512, 1024 |
| `d_model` | 模型维度 | 512, 768, 1024 |
| `d_ff` | FFN内层维度 | 通常是 4*d_model |
| `d_key` / `d_value` | 每个头的维度 | 通常是 d_model / num_heads |
| `num_heads` | 注意力头数 | 8, 12, 16 |
| `vocab_size` | 词表大小 | 50257(GPT-2), 32000, 100000 |
| `context_length` | 最大上下文长度 | 512, 1024, 2048 |
| `num_layers` | Transformer层数 | 6, 12, 24 |
| `num_classes` | 分类类别数 | 等于vocab_size(语言模型) |
| `(*)` | 任意维度 | 可以是任何shape |
| `...` | 可选的额外批次维度 | 例如num_heads维度 |

---

## 重要注意事项

### 原地修改(In-place)的函数
这些函数会**直接修改**输入参数,不创建新对象:
- `run_gradient_clipping`: 修改 `parameters[i].grad`
- `AdamW.step`: 修改 `parameters[i].data`
- `run_load_checkpoint`: 修改 `model` 和 `optimizer` 的state_dict

### 带Dropout的函数
这些函数在训练和推理时行为不同:
- `run_scaled_dot_product_attention`: `pdrop` 参数
- `run_multihead_self_attention`: `attn_pdrop` 参数
- `run_transformer_block`: `attn_pdrop` 和 `residual_pdrop` 参数
- `run_transformer_lm`: `attn_pdrop` 和 `residual_pdrop` 参数

### 批量操作
支持动态batch和序列长度的函数:
- 所有attention函数
- 所有Transformer函数
- `run_get_batch`: 随机采样不同起始位置

### 特殊Token处理
- BPE相关函数都支持`special_tokens`参数
- 这些token不会被分割,始终保持为单个token
- 在训练时不参与merge决策
