# 星眸 XingMou · 本地智能体

NovaMind-VL 的本地网页智能体：文本对话、图像理解、自动路由、多会话与流式输出。项目整体介绍见 [根目录 README](../README.md)。

## 功能

- 流式对话：SSE 逐字输出，支持温度、top-p、top-k、最大长度调节
- 图像理解：上传、拖拽或粘贴图片，多轮追问
- 自动路由：纯文本走文本模型；带新图走视觉模型；有图会话的后续问题自动判断是否继续看图
- 会话管理：自动标题、历史列表、切换、删除与磁盘持久化
- 状态栏：模型设备、显存占用与当前会话状态
- OpenAI 兼容接口：`/v1/chat/completions`

## 快速开始

在仓库根目录安装依赖并启动：

```bash
pip install -r requirements.txt
python -m uvicorn serve.server:app --host 127.0.0.1 --port 8787
```

浏览器打开 <http://127.0.0.1:8787>。Windows 也可以直接运行 `serve/start_agent.bat`。

模型文件默认位于 `model_store/`，权重不随仓库分发；可通过环境变量修改路径或权重名称：

- `NOVAMIND_MODEL_STORE`：模型根目录
- `NOVAMIND_TEXT_WEIGHT` / `NOVAMIND_VLM_WEIGHT` / `NOVAMIND_VLM_PROJECTOR`：模型权重名称
- `NOVAMIND_VISION`：SigLIP2 模型目录
- `NOVAMIND_SESSIONS_DIR`：会话持久化目录
- `NOVAMIND_PERSONA`：纯文本会话的回复风格指令

## 路由规则

| 输入 | 路由 |
|---|---|
| 纯文本会话 | 文本模型 |
| 带新图片的消息 | 视觉模型 + SigLIP2 |
| 有图会话的后续问题 | 根据图相关词、代词和追问长度自动判断：看图或回到文本模型 |
| 强制视觉开关 | 有图会话的所有问题都带图回答 |

上传新图片不会清空会话文本历史；旧图片的问答不会混入新图片的视觉上下文。

## API

| 接口 | 说明 |
|---|---|
| `GET /health` | 服务状态（设备、显存、会话数） |
| `GET /api/sessions` | 会话列表 |
| `GET /api/sessions/{id}/messages` | 会话历史 |
| `DELETE /api/sessions/{id}` | 删除会话 |
| `POST /api/chat/stream` | 统一对话入口（文本 / 可选图片 / 强制视觉） |
| `POST /api/vision/stream` | 强制视觉对话 |
| `POST /v1/chat/completions` | OpenAI 兼容接口，支持流式输出 |

SSE 事件：`delta`（增量文本）→ `done`（完整回复、会话 ID、速度与路由模式）→ `error`。

## 目录结构

```text
serve/
├── agent.py          # 双模型加载、路由、多会话与流式生成
├── server.py         # FastAPI 服务、SSE 与 OpenAI 兼容接口
├── start_agent.bat   # Windows 启动脚本
└── web/              # 原生 HTML / CSS / JS 前端（零依赖）
```

## 能力范围

- 0.3B 参数模型：常见问答、算术和闲聊可用，复杂推理有限
- 图像理解：主体、场景、颜色和大字可识别，小字密集 OCR 受限
- 生成结果偶尔可能出现幻觉或不稳定，这属于小模型能力边界
