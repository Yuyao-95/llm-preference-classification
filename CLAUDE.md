# LLM Classification Fine-tuning

Kaggle competition: [llm-classification-finetuning](https://www.kaggle.com/competitions/llm-classification-finetuning/)

> **⚠️ 本文档是项目的核心参考文件。每次改动代码关键逻辑后，必须同步更新本文档。**

---

## 环境 & 硬件

| 项 | 值 |
|----|----|
| Conda 环境 | `llm`（所有 Python 命令需用 `/c/Users/25231/anaconda3/envs/llm/python.exe`） |
| GPU | NVIDIA GeForce RTX 4070 Ti SUPER (16 GB VRAM) |
| CUDA | 12.6 |
| PyTorch | 2.12.1+cu126 |
| 模型下载方式 | **ModelScope**（非 HuggingFace Hub，HF 不可用） |
| 模型本地路径 | `models/Qwen/Qwen3-4B/` |
| pip 镜像 | `https://pypi.tuna.tsinghua.edu.cn/simple` |

---

## 任务

给定多轮 **prompt** 和两个 LLM 生成的 **response（A & B）**，判断哪个更好。这是一个 **3 分类**问题：

| Label | 含义 |
|-------|------|
| 0 | Response A 胜 |
| 1 | Response B 胜 |
| 2 | 平局（Tie） |

输出 3 个概率，和为 1，格式对齐 `sample_submission.csv`。

---

## 数据

### train.csv — 57,477 行, 9 列

| 列 | 类型 | 说明 |
|----|------|------|
| `id` | int | 样本 ID |
| `model_a` | str | 生成 Response A 的模型名（64 种） |
| `model_b` | str | 生成 Response B 的模型名（64 种） |
| `prompt` | JSON 数组 | 多轮用户消息，每轮一个 string |
| `response_a` | JSON 数组 | 模型 A 的回复，数组长度 = prompt 轮数 |
| `response_b` | JSON 数组 | 模型 B 的回复，数组长度 = prompt 轮数 |
| `winner_model_a` | 0/1 | A 胜 = 1 |
| `winner_model_b` | 0/1 | B 胜 = 1 |
| `winner_tie` | 0/1 | 平局 = 1 |

**关键统计**：
- 标签分布：A 胜 ≈ 20k，B 胜 ≈ 19.7k，Tie ≈ 17.8k（大致均衡）
- 多轮对话：13.1%（最多 36 轮），单轮：86.9%
- 64 种不同的 model_a 和 model_b
- response 每轮回复可能包含 1–15 个片段（JSON 数组）

### test.csv — 推理用

| 列 | 说明 |
|----|------|
| `id` | 样本 ID |
| `prompt` | JSON 数组 |
| `response_a` | JSON 数组 |
| `response_b` | JSON 数组 |

**注意**：test.csv 没有 `model_a`/`model_b` 列。

### sample_submission.csv — 提交格式

3 列概率（`winner_model_a`, `winner_model_b`, `winner_tie`），行和 = 1。

---

## 模型架构

```
输入文本 (末尾: <|im_start|>assistant\n)
    │
    ▼
Qwen3-4B (decoder-only, 4B params)
    │
    ▼
取最后一个 token 位置的 hidden state
（模型"即将生成第一个词"的位置）
    │
    ▼
Linear(hidden_dim, 3)   ← 分类头，替代 token 生成
    │
    ▼
softmax → [P(A), P(B), P(Tie)]
```

- **QLoRA**：4-bit 量化 + LoRA 低秩适配
- **实现**：`AutoModelForSequenceClassification.from_pretrained(..., num_labels=3)`

### 设计决策

| 决策 | 理由 |
|------|------|
| `add_generation_prompt=True` | 分类头接在模型"即将生成答案"的 hidden state，与"引导模型预测 1 个 token"逻辑一致 |
| 单条 user 消息包含全部对比内容 | Qwen3 chat template 连续 user role 会产生畸形结构；一条完整消息更自然 |
| 两段对话分别重构（User+A / User+B） | 保留每轮 prompt↔response 的对应关系，模型能逐轮对比 |
| `_flatten_turn()` 处理多片段回复 | response 每轮可能是单 string 或多片段 list[str]，统一拼成文本 |
| 本地加载模型 | HuggingFace Hub 不可用，从 ModelScope 下载到 `models/Qwen/Qwen3-4B/` |
| `trust_remote_code=True` | Qwen3 的 tokenizer/model 需要自定义代码 |
| `pad_token = eos_token` | Qwen3 没有独立的 pad token |
| `padding_side = "left"` | `AutoModelForSequenceClassification` 取 `hidden_state[:, -1, :]`；右填充会导致分类头看到 PAD token |
| `truncation_side = "left"` | 右截断会切掉末尾 `<\|im_start\|>assistant\n`，分类头位置丢失 |

---

## 文本格式

将两段完整的多轮对话（User + Assistant A / User + Assistant B）并排重构，放入**单条 user 消息**中供裁判模型对比。

```
<|im_start|>user
You are an expert judge. Below are two parallel conversations
between a User and two different AI assistants (Assistant A and
Assistant B).

=== CONVERSATION A ===
User: {prompt[0]}

Assistant A: {response_a[0]}

User: {prompt[1]}

Assistant A: {response_a[1]}

=== CONVERSATION B ===
User: {prompt[0]}

Assistant B: {response_b[0]}

User: {prompt[1]}

Assistant B: {response_b[1]}

Based on the helpfulness, accuracy, and coherence of the
assistants' responses across the entire conversation, which
assistant performed better?
A. Assistant A is better
B. Assistant B is better
C. Tie (both are equally good / both have issues)<|im_end|>
<|im_start|>assistant
                     ↑ 分类头在这里取 hidden state
```

**设计要点**：
- 单条 user 消息（非连续 user role），避免 chat template 异常
- 对话按轮次正确交织：User→Assistant A 和 User→Assistant B 分别重构
- 单轮对话不显示 Turn 编号，多轮对话自然展示轮次结构
- `_flatten_turn()` 处理每轮回复可能是 string 或 list[str]（多片段）的情况

---

## 关键文件

| 文件 | 用途 | 注意事项 |
|------|------|---------|
| [dataset.py](dataset.py) | PyTorch Dataset：读 CSV → 格式化 → tokenize | 每次改文本格式或 label 映射必须同步本文档 |
| [data/train.csv](data/train.csv) | 训练集（57k） | |
| [data/test.csv](data/test.csv) | 测试集 | |
| [data/sample_submission.csv](data/sample_submission.csv) | 提交模板 | |
| [requirements.txt](requirements.txt) | 依赖清单 | 部分依赖可能未安装，按需补充 |
| [models/Qwen/Qwen3-4B/](models/Qwen/Qwen3-4B/) | 本地模型文件 | 从 ModelScope 下载，不走 HF |

---

## 使用方式

```python
from dataset import PreferenceDataset, make_collate_fn
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.utils.data import DataLoader

MODEL_PATH = "models/Qwen/Qwen3-4B"

# Tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"      # 必须！分类头取序列末尾 hidden state
tokenizer.truncation_side = "left"   # 必须！防止截断掉 <|im_start|>assistant

# Dataset
ds = PreferenceDataset("data/train.csv", tokenizer, max_length=2048, split="train")
loader = DataLoader(ds, batch_size=8, collate_fn=make_collate_fn(tokenizer))

# Model
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH, num_labels=3, trust_remote_code=True
)
```

### Smoke-test

```bash
/c/Users/25231/anaconda3/envs/llm/python.exe dataset.py
```
