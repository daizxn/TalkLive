# TalkLive · 基于 RAG 的网页端数字人文档咨询系统

TalkLive 面向**文档咨询**场景：上传私有文档后，用户用自然语言提问，系统先做向量检索、再把召回片段与问题一起交给大模型生成**有据可依**的回答；回答经 TTS 合成语音后驱动数字人实时唇形播报，通过 WebRTC 低延迟推流到网页，同时支持**字幕同步、待机动作、播报打断**，并配套**知识库管理**与**问答日志**。

> 这是一个可直接运行的工程骨架：默认配置下**不依赖任何外部 API Key** 即可跑通「导入 → 检索 → 问答 → 合成 → 唇形播报 → 字幕 → 打断 → 日志」全链路；接入真实大模型 / 真实 TTS / 真实唇形模型只需修改配置或实现对应适配器。

---

## 核心流程

```mermaid
flowchart LR
    subgraph KB[知识库构建]
        A[上传文档<br/>TXT/MD/PDF/DOCX] --> B[文本抽取]
        B --> C[递归切分<br/>chunk + overlap]
        C --> D[向量化<br/>Embedding]
        D --> E[(向量存储<br/>Chroma 持久化)]
    end
    subgraph QA[RAG 问答]
        Q[用户问题] --> QE[问题向量化] --> S["Dense + BM25 混合召回"]
        E --> S
        S --> RRF[RRF 倒数排名融合]
        RRF --> RR[Reranker 精排<br/>BGE-Reranker-v2-m3]
        RR --> P[提示词构造<br/>系统约束 + 参考资料 + 问题]
        P --> L[大模型生成回答 + 引用编号]
        L --> G[保存问答日志]
    end
    subgraph RT[数字人播报]
        G --> T[TTS 合成<br/>音频 + 字幕时间轴]
        T --> AV[数字人渲染<br/>口型由音频 RMS 驱动 / 待机动作]
        T --> AU[音频轨道 48kHz]
        AV --> W[WebRTC 音视频推流]
        AU --> W
        W --> WEB[浏览器 video 播放]
        T -. 字幕/状态事件 .-> WS[WebSocket 控制通道]
        WS --> SUB[字幕同步 / 状态 / 打断]
    end
```

## 功能清单

| 需求 | 实现 | 位置 |
| --- | --- | --- |
| 私有文档导入 | TXT / Markdown / PDF / DOCX 解析，内容去重 | `backend/app/rag/loaders.py`、`backend/app/api/kb.py` |
| 文本切分 | 按段落/句子/标点递归切分，支持重叠窗口 | `backend/app/rag/splitter.py` |
| 向量化 | 本地 BGE-M3（默认）/ 离线哈希向量 / OpenAI 兼容 Embedding | `backend/app/rag/embeddings.py` |
| 向量存储与检索 | Chroma 持久化集合（默认余弦距离），支持 upsert、metadata 过滤查询与按 ID/条件删除 | `backend/app/rag/vector_store.py` |
| 混合检索 | Dense（Chroma）+ BM25（jieba/型号编号分词）召回 → RRF 倒数排名融合，Top-K 与余弦阈值配置化 | `backend/app/rag/retriever.py` |
| 重排序精排 | 本地 BGE-Reranker-v2-m3 交叉编码器精排，失败自动降级为 RRF 顺序 | `backend/app/rag/reranker.py` |
| 检索数据结构 | 不可变 `RetrievedDocument`（dense/bm25/rrf/rerank 分值与召回来源） | `backend/app/rag/schemas.py` |
| 提示词构造 | 系统约束 + `<doc>` 编号资料 + 问题，强制引用与拒答 | `backend/app/rag/prompt.py` |
| 大模型生成 | OpenAI 兼容 Chat Completions / 离线抽取式兜底 | `backend/app/rag/llm.py`、`backend/app/services/qa.py` |
| TTS 合成 | placeholder 占位音 / edge-tts / OpenAI 兼容语音接口 | `backend/app/speech/tts.py` |
| 数字人唇形播报 | Pillow 实时渲染占位数字人，口型由音频 RMS 驱动 | `backend/app/avatar/renderer.py`、`backend/app/speech/session.py` |
| WebRTC 低延迟推流 | aiortc 推音频/视频轨道，WebSocket 做信令 | `backend/app/rtc/tracks.py`、`backend/app/api/rtc.py` |
| 字幕同步 | 按音频播放进度逐句推送字幕事件 | `backend/app/speech/session.py` |
| 待机动作 | 待机呼吸/头部微动/眨眼动画 | `backend/app/avatar/renderer.py` |
| 播报打断 | `interrupt` 指令取消任务、立即静音、回到待机 | `backend/app/speech/session.py`、`frontend/src/pages/ChatPage.tsx` |
| 知识库管理 | 上传、列表、分段查看、重建索引、删除、检索测试 | `frontend/src/pages/KnowledgeBasePage.tsx` |
| 问答日志 | 问题/回答/召回来源/耗时/模型记录与检索 | `backend/app/api/logs.py`、`frontend/src/pages/LogsPage.tsx` |

## 技术栈

- **后端**：Python 3.12 · FastAPI · SQLAlchemy(SQLite) · NumPy · Pillow · aiortc + PyAV · httpx
- **前端**：React 18 · TypeScript · Vite · 原生 WebRTC / WebSocket / Fetch
- **模型接入**：任何 OpenAI 兼容协议的 LLM / Embedding / TTS（DeepSeek、通义千问、Ollama 等）；edge-tts 在线语音

## 目录结构

```text
TalkLive/
├── backend/
│   ├── app/
│   │   ├── main.py                # FastAPI 入口、CORS、生命周期
│   │   ├── config.py              # 环境变量配置
│   │   ├── db.py / models.py      # SQLite + ORM（文档/分段/日志）
│   │   ├── schemas.py             # Pydantic 请求响应模型
│   │   ├── api/                   # REST + WebSocket 路由
│   │   │   ├── kb.py              # 知识库：上传/列表/详情/删除/重建/检索
│   │   │   ├── chat.py            # RAG 问答
│   │   │   ├── logs.py            # 问答日志
│   │   │   └── rtc.py             # WebRTC 信令 + 播报控制
│   │   ├── rag/                   # 加载、切分、向量化、向量库、提示词、LLM
│   │   ├── services/              # 索引构建与问答编排
│   │   ├── speech/                # TTS、字幕时间轴、播报状态机
│   │   ├── avatar/                # 数字人渲染器（可替换）
│   │   └── rtc/                   # aiortc 音视频轨道
│   ├── tests/                     # pytest 单元 + API 端到端测试
│   ├── scripts/rtc_smoke.py       # WebRTC 端到端冒烟脚本（信令/收帧/字幕/打断）
│   └── pyproject.toml
├── frontend/
│   └── src/
│       ├── App.tsx                # 顶栏、导航、全局状态
│       ├── pages/                 # 数字人问答 / 知识库管理 / 问答日志
│       ├── hooks/useDigitalHuman.ts  # WebRTC 连接与播报状态
│       ├── lib/                   # API 封装、WebRTC 客户端
│       └── styles.css
├── samples/                       # 示例文档（可直接上传体验）
├── docs/architecture.md           # 架构与设计说明
├── .env.example
└── Makefile
```

## 快速开始

环境要求：Python ≥ 3.10（推荐 3.12）、Node.js ≥ 18、npm。

### 1. 启动后端

```bash
cd backend
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev,bge]"
uvicorn app.main:app --reload --port 8000
```

> 也可以使用 `pip install -e ".[dev,bge]"`。首次启动会在 `backend/data/` 创建 SQLite 数据库。
> 默认向量化后端为本地 **BGE-M3**（`EMBEDDING_PROVIDER=bge`），首次向量化时会从 HuggingFace 下载约 2.2GB 权重；无法访问时可用 `EMBEDDING_PROVIDER=hashing` 切回零依赖离线哈希，或参考下方「BGE-M3 模型下载」。
> 接口文档：<http://localhost:8000/docs>

### 2. 启动前端

```bash
cd frontend
npm install
npm run dev
```

打开 <http://localhost:5173>（Vite 已把 `/api` 与 `/ws` 代理到 `http://localhost:8000`）。

### 3. 体验完整流程

1. 进入 **知识库管理**，上传 `samples/星云智能客服产品手册.md`（可拖拽），等待状态变为「已入库」；可在「检索测试」中验证召回效果。
2. 进入 **数字人问答**，点击舞台上的「连接数字人」，等待状态变为「待机中」。
3. 输入问题（或点击推荐问题），例如「标准版退款需要多久到账？」。
4. 观察回答逐字来源引用、数字人口型播报、底部字幕同步；播报过程中点击「打断播报」立即停止，或直接发送新问题触发打断。
5. 进入 **问答日志** 查看每次问答的召回来源、耗时与模型。

### 4. 接入真实大模型与语音（可选）

```bash
cp .env.example backend/.env
```

编辑 `backend/.env`，例如接入 DeepSeek + edge-tts：

```dotenv
LLM_PROVIDER=openai
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_API_KEY=sk-xxx
LLM_MODEL=deepseek-chat

# 向量化默认使用本地 BGE-M3，无需额外配置；如需 OpenAI 兼容接口可改为：
# EMBEDDING_PROVIDER=openai
# EMBEDDING_BASE_URL=https://api.openai.com/v1
# EMBEDDING_API_KEY=sk-xxx
# EMBEDDING_MODEL=text-embedding-3-small

TTS_PROVIDER=edge
TTS_VOICE=zh-CN-XiaoxiaoNeural
```

重启后端即可。**注意**：切换 Embedding 模型后向量维度可能变化，需要到「知识库管理」对已有文档点击「重建索引」。

### 5. 生产构建（单端口部署）

```bash
cd frontend && npm run build        # 产物在 frontend/dist
cd ../backend && uvicorn app.main:app --host 0.0.0.0 --port 8000
```

后端检测到 `frontend/dist` 后会自动托管前端静态资源，直接访问 `http://localhost:8000`。

也可以使用 `Makefile`：`make backend-install`、`make backend-dev`、`make frontend-install`、`make frontend-dev`、`make test`、`make build`。

## 三档运行模式

| 模式 | Embedding | LLM | TTS | 数字人 | 说明 |
| --- | --- | --- | --- | --- | --- |
| 本地语义检索（默认） | `bge`（BGE-M3） | `extractive` | `placeholder` | 占位渲染器 | 真实语义向量化；首次使用自动下载约 2.2GB BGE-M3 权重，LLM/TTS 仍可离线兜底 |
| 纯离线演示 | `hashing` | `extractive` | `placeholder` | 占位渲染器 | 设置 `EMBEDDING_PROVIDER=hashing`：无需下载模型，零 API Key 跑通全链路；抽取式回答质量有限，占位音为提示音 |
| 联网增强 | `bge` / `openai` | `openai` | `edge` / `openai` | 占位渲染器 | 真实语义检索 + 大模型生成 + 自然人声唇形 |
| 生产扩展 | 自研/商用 Embedding | 自研/商用 LLM | 商用 TTS | 接入 MuseTalk / Wav2Lip 等 | 实现对应适配器接口即可替换 |

### BGE-M3 / Reranker 模型下载与资源

- 默认 Embedding 模型 `BAAI/bge-m3`（约 2.2GB），首次向量化（上传文档/检索）时自动从 HuggingFace 下载并缓存到 `~/.cache/huggingface`，可用 `EMBEDDING_CACHE_DIR` 指定目录。
- 默认 Reranker 模型 `BAAI/bge-reranker-v2-m3`（约 2.2GB），首次精排时懒加载下载并缓存，可用 `RERANKER_CACHE_DIR` 指定目录；可设置 `RERANKER_ENABLED=false` 跳过精排直接使用 RRF 结果。
- 网络受限时可先 `source` 代理或设置镜像：`export HF_ENDPOINT=https://hf-mirror.com`，再触发首次下载；模型已缓存后离线运行可设置 `HF_HUB_OFFLINE=1`。
- 资源占用：BGE-M3 在 CUDA + fp16 下约 2.3GB 显存（纯 CPU 约 4~5GB 内存）；BGE-Reranker-v2-m3 在 CUDA + fp16 下约 1.2GB 显存（CPU 自动关闭 fp16）。显存不足时设置 `EMBEDDING_DEVICE=cpu` / `RERANKER_DEVICE=cpu`。
- 两个模型均为懒加载进程级单例，首次调用有加载延迟，后续请求复用；可通过 `scripts/verify_bge.py`、`scripts/verify_retrieval.py` 预下载并验证。

## 主要配置项

完整列表见 [.env.example](.env.example)。

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `500` / `80` | 切分长度与重叠字符数 |
| `RETRIEVAL_TOP_K` / `RETRIEVAL_MIN_SCORE` | `5` / `0.0` | 最终返回条数兼容项；Dense 余弦相似度阈值（`cosine: score = 1 - distance`，仅作用于 Dense 召回阶段，RRF 之前） |
| `DENSE_TOP_K` / `BM25_TOP_K` / `FUSION_TOP_K` | `20` / `20` / `20` | Dense 召回数、BM25 召回数、RRF 融合候选数 |
| `RERANK_TOP_K` / `RRF_K` | `5` / `60` | 精排后最终返回条数（默认 5）；RRF 公式 `Σ 1/(k + rank)` 中的 `k` |
| `RERANKER_ENABLED` / `RERANKER_MODEL` | `true` / `BAAI/bge-reranker-v2-m3` | Reranker 开关与模型 |
| `RERANKER_DEVICE` / `RERANKER_USE_FP16` | `auto` / `true` | Reranker 设备与半精度（仅 CUDA 生效） |
| `RERANKER_BATCH_SIZE` / `RERANKER_MAX_LENGTH` | `16` / `512` | Reranker 批量大小与最大 token 长度 |
| `RERANKER_CACHE_DIR` | 空（HF 默认缓存） | Reranker 模型缓存目录 |
| `EMBEDDING_PROVIDER` | `bge` | `bge`（本地 BGE-M3）、`hashing`（离线哈希）或 `openai`（兼容接口） |
| `EMBEDDING_MODEL` | `BAAI/bge-m3`（bge）/ `text-embedding-3-small`（openai） | 模型名称 |
| `EMBEDDING_DEVICE` / `EMBEDDING_USE_FP16` | `auto` / `true` | BGE 推理设备（`auto`/`cpu`/`cuda:0`）与半精度（仅 CUDA 生效） |
| `EMBEDDING_BATCH_SIZE` / `EMBEDDING_MAX_LENGTH` | `16` / `512` | BGE 批量大小与单条 token 上限 |
| `EMBEDDING_MAX_CHARS` / `EMBEDDING_NORMALIZE` | `4096` / `true` | 单条字符截断上限与 L2 归一化（向量检索依赖归一化） |
| `EMBEDDING_CACHE_DIR` | 空（HF 默认缓存） | 模型缓存目录 |
| `EMBEDDING_BASE_URL` / `EMBEDDING_API_KEY` / `EMBEDDING_TIMEOUT_S` | — | 仅 `openai` 兼容接口使用 |
| `EMBEDDING_DIM` | `1024` | `hashing` 向量维度 / `openai` 初始维度（BGE-M3 固定 1024） |
| `CHROMA_PERSIST_DIR` | 空（`TALKLIVE_DATA_DIR/chroma`） | Chroma 持久化目录（在 `backend/data/` 下，已 gitignore） |
| `CHROMA_COLLECTION_NAME` | `talklive_chunks` | Chroma 集合名称 |
| `CHROMA_DISTANCE` | `cosine` | 距离度量：`cosine` / `l2` / `ip`；`cosine` 下 `score = 1 - distance` |
| `LLM_PROVIDER` | `extractive` | `extractive` 或 `openai` |
| `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL` | — | OpenAI 兼容接口配置 |
| `TTS_PROVIDER` | `placeholder` | `placeholder`、`edge` 或 `openai` |
| `TTS_VOICE` / `TTS_RATE` | `zh-CN-XiaoxiaoNeural` / `+0%` | 音色与语速 |
| `AVATAR_WIDTH` / `AVATAR_HEIGHT` / `AVATAR_FPS` | `640` / `480` / `25` | 数字人视频参数 |
| `TALKLIVE_DATA_DIR` | `backend/data` | 数据目录（数据库） |

## 主要 API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/api/health` | 服务状态与当前模型/TTS 配置 |
| `POST` | `/api/kb/documents` | 上传文档（multipart `file`），同步完成切分、向量化、入库 |
| `GET` | `/api/kb/documents` | 文档列表 |
| `GET` | `/api/kb/documents/{id}` | 文档详情（含分段内容） |
| `DELETE` | `/api/kb/documents/{id}` | 删除文档及其向量 |
| `POST` | `/api/kb/documents/{id}/reindex` | 按当前配置重建索引 |
| `POST` | `/api/kb/search` | 检索测试 `{query, top_k?}` |
| `POST` | `/api/chat/ask` | RAG 问答 `{question, session_id?, top_k?}` → `{log_id, answer, sources, latency_ms, model}` |
| `GET` | `/api/logs` | 问答日志分页/关键词搜索 `?page&page_size&q` |
| `GET` / `DELETE` | `/api/logs/{id}` | 日志详情 / 删除日志 |
| `WS` | `/ws/rtc/{session_id}` | WebRTC 信令 + 播报控制 + 字幕/状态推送 |

### WebRTC 信令与控制协议（JSON）

客户端 → 服务端：

| 消息 | 说明 |
| --- | --- |
| `{"type":"offer","sdp":"..."}` | SDP Offer（客户端创建 video/audio recvonly 收发器） |
| `{"type":"ice","candidate":{...}}` | 客户端 ICE 候选 |
| `{"type":"speak","turn_id":"t1","text":"...","log_id":1}` | 请求数字人播报回答文本 |
| `{"type":"interrupt","reason":"user"}` | 打断当前播报（合成中或播报中均可） |
| `{"type":"ping"}` | 心跳 |

服务端 → 客户端：

| 消息 | 说明 |
| --- | --- |
| `{"type":"answer","sdp":"..."}` / `{"type":"ice","candidate":{...}}` | 信令应答 |
| `{"type":"connection","state":"connected"}` | WebRTC 连接状态 |
| `{"type":"state","state":"preparing\|speaking\|idle","turn_id":...,"duration_ms":...,"segments":[...]}` | 播报状态变化；`speaking` 事件附带完整字幕时间轴 |
| `{"type":"subtitle","turn_id":...,"index":0,"text":"...","start_ms":0,"end_ms":1200}` | 与音频播放进度同步的字幕片段 |
| `{"type":"speaking_end","turn_id":...,"reason":"completed"}` | 正常播报结束 |
| `{"type":"interrupted","turn_id":...,"reason":"user"}` | 播报被打断 |
| `{"type":"error","message":"..."}` | 错误信息 |

## 扩展指南

| 扩展点 | 接口 | 位置 | 替换方式 |
| --- | --- | --- | --- |
| 向量化 | `Embedder.embed_documents / embed_query` | `app/rag/embeddings.py` | 新增类并在 `create_embedder` 注册 |
| 向量库 | `VectorStore.add / remove_document / search / load` | `app/rag/vector_store.py` | 替换为 Chroma / FAISS / Milvus 实现 |
| 大模型 | `LLM.generate(messages)` | `app/rag/llm.py` | 新增类并在 `create_llm` 注册 |
| 语音合成 | `TTSProvider.synthesize(text) -> AudioClip` | `app/speech/tts.py` | 新增类并在 `create_tts` 注册，返回 48kHz PCM 与字幕时间轴 |
| 数字人 | `AvatarRenderer.render(state) -> ndarray` | `app/avatar/renderer.py` | 接入 MuseTalk / Wav2Lip / Live2D，输入口型强度输出 RGB 帧 |

## 测试

```bash
cd backend
.venv/bin/python -m pytest -q
```

覆盖：切分器、哈希向量、BGE 封装层（假模型：分批/空文本/截断/异常/单例缓存）、Chroma 向量存储（空库/upsert 去重/过滤查询/持久化重连/按 ID 与 metadata 删除/异常兜底）、BM25 分词与增量索引、RRF 融合、Reranker（假模型：降级/空输入/不修改入参/单例缓存）、混合检索与降级、提示词构造、字幕时间轴、占位 TTS、播报/打断状态机、占位渲染器、REST API 全流程。

第三阶段混合检索验证（真实 BGE-M3 + Chroma + BM25 + BGE-Reranker-v2-m3，打印各阶段 Top-K 与耗时）：

```bash
cd backend
.venv/bin/python scripts/verify_retrieval.py
# 期望输出：PASS: Dense + BM25 + RRF + BGE-Reranker-v2-m3 混合检索验证通过
```

Chroma 持久化闭环验证（写入 → 新进程重连 → BGE 语义查询 → 删除后查询，首次运行会复用/下载 BGE 模型）：

```bash
cd backend
.venv/bin/python scripts/verify_chroma.py
# 期望输出：PASS: Chroma 持久化写入 → 重连 → BGE 语义查询 → 删除清理 闭环验证通过
```

BGE-M3 真实模型语义相似度验证（首次运行会下载模型；验证相近句余弦相似度显著高于无关句，并对比 hashing 基线）：

```bash
cd backend
.venv/bin/python scripts/verify_bge.py
# 期望输出：PASS: BGE-M3 语义相近句子相似度显著高于无关句子
```

WebRTC 端到端冒烟测试（先启动后端，验证 ICE 建连、音视频收帧、字幕、完整播报与打断）：

```bash
cd backend
.venv/bin/python scripts/rtc_smoke.py
# 期望输出：RTC smoke OK | frames={'audio': ..., 'video': ...} | subtitles=... | turns=2 (completed + interrupted)
```

## 已知限制与后续路线

- 默认的占位 TTS 与占位数字人仅用于离线跑通链路，接入真实模型后可获得自然语音与真实唇形。
- 文档索引在请求内同步完成；大文件可改为后台任务队列（如 Celery / ARQ）并轮询状态。
- 向量存储已切换为 Chroma 持久化（默认单机目录 `backend/data/chroma`），并实现 Dense + BM25 混合召回（RRF 融合）与 BGE-Reranker-v2-m3 精排；SQLite 的 `chunks.embedding` 仍保留用于启动同步与重建索引。
- 目前为单机原型，未包含用户鉴权与多租户隔离。
- 可进一步实现流式 LLM 输出 + 分句 TTS 合成，降低首包播报延迟。

更详细的设计说明见 [docs/architecture.md](docs/architecture.md)。
