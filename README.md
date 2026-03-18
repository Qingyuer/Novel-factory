# 炼丹炉 (Novel Trainer)

基于 Unsloth + QLoRA 的小说风格微调训练工具。

## 功能

- 📚 **小说爬取** — 支持从番茄小说等平台爬取小说
- 🔪 **数据切片** — 自动将小说文本切分为训练样本（chat/completion 格式）
- 🏋️ **LoRA 训练** — 使用 Unsloth 加速的 4-bit QLoRA 微调
- 📦 **模型导出** — 支持导出为 GGUF 格式，方便部署推理
- 🖥️ **Web UI** — 一体化的 Web 管理界面

## 支持的基础模型

- Qwen2.5-7B-Instruct
- Qwen2.5-14B-Instruct
- 其他 Unsloth 支持的模型

## 快速部署

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 启动服务

```bash
python main.py
```

服务默认运行在 `http://localhost:8000`

### 3. 数据目录说明

首次运行会自动创建以下目录：

```
data/
├── novels/        # 爬取的小说原文
├── datasets/      # 切片后的训练数据集
├── models/        # 训练好的模型
│   ├── adapter/   # LoRA adapter
│   ├── merged/    # 合并后的完整模型
│   └── gguf/      # GGUF 格式模型
└── runs/          # 训练运行记录
```

## 训练参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| base_model | Qwen2.5-7B-Instruct | 基础模型 |
| lora_r | 16 | LoRA 秩 |
| token_budget | 30,000,000 | Token 预算 |
| max_seq_length | 4096 | 最大序列长度 |
| batch_size | 2 | 批次大小 |
| learning_rate | 2e-4 | 学习率 |
| load_in_4bit | true | 4-bit 量化 |

## 云端训练（推荐）

本地训练耗时较长，建议使用 AutoDL 等平台租用 A800/4090 加速训练：

```bash
# 1. 克隆仓库
git clone https://github.com/你的用户名/novel-trainer.git

# 2. 安装依赖
pip install -r requirements.txt

# 3. 上传数据到 data/ 目录，然后启动
python main.py
```

## License

MIT
