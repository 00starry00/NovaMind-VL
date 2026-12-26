# NovaMind-VL（星眸 XingMou）

从零训练到本地部署的 **0.3B 多模态语言模型** 与本地网页智能体。

<div align="center">
  <img src="assets/demo.gif" alt="星眸 XingMou 演示" width="860">
  <p><sub>演示：文本问答 · 图像理解 · 图文自动路由</sub></p>
</div>

## 项目简介

NovaMind-VL 是一个完全从零实现的多模态小模型项目：使用 PyTorch 原生搭建类 LLaMA Decoder-only 语言模型，完成 **BPE 分词器 → 预训练 → SFT → LoRA → DPO 偏好对齐 → 视觉多模态 → 本地部署** 的全链路，并将模型封装成一个可本地运行的网页智能体。

项目目标是完整理解并实现大模型训练与部署的每个环节：模型结构、训练数据流、偏好优化、视觉特征对齐、流式推理和本地产品化。模型规模控制在 0.3B，单卡即可训练，本地 8GB 显存即可运行。

## 核心能力

- **中文对话**：问答、常识、闲聊
- **图像理解**：主体、场景、颜色、大字招牌识别
- **图文自动路由**：文本与视觉问题自动分流到对应模型
- **多会话管理**：自动标题、历史列表、重启后恢复
- **流式输出**：SSE 逐字推送，支持温度、top-k、top-p 等采样参数
- **OpenAI 兼容接口**：可作为本地 OpenAI-compatible 服务接入其他客户端

## 模型规格

| 项目 | 配置 |
|---|---|
| 参数量 | 约 303M（权重绑定 `lm_head`） |
| 词表 | 32000（ByteLevel BPE） |
| 隐藏维度 / 层数 | 1024 / 24 |
| 注意力 | 16 个 Query 头 + 4 个 KV 头（GQA） |
| 前馈网络 | SwiGLU，中间维度 2816 |
| 归一化 / 位置编码 | RMSNorm / RoPE（θ = 1e6） |
| 上下文长度 | 2048 |
| 视觉编码器 | SigLIP2-256（冻结） |
| 视觉投影 | 两层 MLP Projector（768 → 1024 → 1024） |

## 架构概览

```text
文本语料 ──► BPE 分词器（32K）──► 预训练 ──► SFT ──► LoRA ──► DPO
                                                              │
图文数据 ──► SigLIP2（冻结）──► 两层 MLP Projector ──► 视觉指令微调
                                                              │
                                                              ▼
                  本地网页智能体（FastAPI + SSE + 多会话 + 自动路由）
```

模型代码全部使用 PyTorch 原生实现，不依赖 `transformers` 的模型抽象；核心模块包括 RoPE、RMSNorm、SwiGLU、Causal Self-Attention、GQA、KV Cache 与可选 MoE。

## 训练流程

| 阶段 | 脚本 | 数据 / 说明 |
|---|---|---|
| 分词器 | `train/train_tokenizer.py` | 32K ByteLevel BPE |
| 预训练 | `train/train_pretrain.py` | 约 16 亿 token 纯文本，全参数 fp16 + 梯度累积 + 断点续训 |
| SFT | `train/train_sft.py` | 约 90 万条中文对话，assistant loss mask + packing |
| LoRA | `train/train_lora.py` | 小规模领域数据，低秩适配器 |
| DPO | `train/train_dpo.py` | 约 1.8 万对偏好数据，β=0.05 + SFT 锚定损失 |
| VLM 阶段 1 | `train/train_vlm_pretrain.py` | 冻结 LLM 与视觉编码器，只训练投影层 |
| VLM 阶段 2 | `train/train_vlm_sft.py` | 投影层 + LLM LoRA，混合图文指令数据 |

所有训练脚本支持 fp16 混合精度与 SDPA 注意力；数据路径、输出目录和训练参数均可通过命令行参数覆盖。更换数据后可以直接复用同一套训练入口。

## 本地智能体

`serve/` 将训练好的模型封装为一个本地网页智能体：

- 文本模型与视觉模型常驻内存，按输入自动选择
- 上传新图片时走视觉模型；有图会话的后续问题根据关键词、代词和追问长度自动判断是否继续看图
- 多会话持久化到磁盘，刷新或重启后保留历史
- FastAPI 提供网页、SSE 流式接口和 OpenAI 兼容的 `/v1/chat/completions`
- 双模型 + 视觉塔 + 投影层在 8GB 显存 GPU 上运行时，显存占用约 1.5GB

更详细的接口与配置说明见 [`serve/README.md`](serve/README.md)。

## 快速开始

### 1. 安装依赖

推荐 Python 3.12 + CUDA 版 PyTorch：

```bash
git clone https://github.com/00starry00/NovaMind-VL.git
cd NovaMind-VL
pip install -r requirements.txt
```

### 2. 准备模型文件

模型权重体积较大，不随仓库分发。默认从 `model_store/` 加载：

```text
model_store/
├── out/                    # 文本模型、视觉模型与投影层权重
├── tokenizer/              # 文本分词器（仓库已包含）
├── vlm_tokenizer/          # 视觉分词器（仓库已包含）
├── siglip2-256/            # SigLIP2-256 完整模型目录
└── sessions/               # 会话持久化目录（运行时自动创建）
```

可以通过环境变量调整路径或切换权重：

| 环境变量 | 说明 |
|---|---|
| `NOVAMIND_MODEL_STORE` | 模型目录，默认 `./model_store` |
| `NOVAMIND_TEXT_WEIGHT` | 文本模型权重名 |
| `NOVAMIND_VLM_WEIGHT` | 视觉模型权重名 |
| `NOVAMIND_VLM_PROJECTOR` | 视觉投影层权重名 |
| `NOVAMIND_VISION` | SigLIP2 目录名 |
| `NOVAMIND_SESSIONS_DIR` | 会话持久化目录 |
| `NOVAMIND_PERSONA` | 纯文本会话的回复风格指令 |

### 3. 启动服务

```bash
python -m uvicorn serve.server:app --host 127.0.0.1 --port 8787
```

浏览器打开 <http://127.0.0.1:8787>。Windows 也可以直接双击 `serve/start_agent.bat`。

## 项目结构

```text
NovaMind-VL/
├── novamind/              # 模型核心：模型结构、数据集、分词器、LoRA、视觉模块
├── train/                 # 分词器、预训练、SFT、LoRA、DPO、VLM 训练脚本
├── serve/                 # 本地智能体：FastAPI 服务、路由、会话与网页前端
├── scripts/               # 演示录制等辅助脚本
├── assets/                # 演示 GIF
├── model_store/           # 分词器与模型权重占位目录
├── requirements.txt
└── LICENSE
```

## 设计说明

- **小型多模态模型的确定性路由**：0.3B 模型难以稳定判断图文相关性，因此使用关键词、代词和追问长度等显式规则做文本/视觉路由，延迟低且可预期。
- **小数据适配使用 LoRA**：冻结语言主干，仅训练低秩适配器，在注入领域能力的同时保留通用对话能力。
- **视觉特征注入**：将 `<|image|>` 占位 Token 的词向量替换为投影后的图像 Patch 特征，使语言模型可以用标准自回归方式处理图像输入。
- **本地推理**：使用 KV Cache、增量解码与 SSE 流式输出，兼顾生成速度与交互体验。

## 能力范围

0.3B 的参数量决定了模型能力边界：

- 中文对话：常识、算术和日常闲聊可用，复杂推理能力有限
- 图像理解：主体、场景、颜色和大字招牌可识别，小字密集 OCR 受限

## Roadmap

- [ ] 语音输入编码与流式语音输出
- [ ] SigLIP2 NaFlex 512px 推理
- [ ] 模型权重托管与一键下载

## License

[MIT](./LICENSE)

## 致谢

- [SigLIP2](https://huggingface.co/google/siglip2-base-patch16-256)：视觉编码器
- [PyTorch](https://pytorch.org/)、[Transformers](https://github.com/huggingface/transformers)、[FastAPI](https://fastapi.tiangolo.com/)
- 模型结构参考 LLaMA / MiniMind 等开源实现
