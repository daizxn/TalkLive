# TalkLive 架构设计说明

## 1. 设计目标

- **降低幻觉**：回答必须基于召回的文档片段，提示词强制模型引用编号并在资料不足时拒答；响应中返回来源片段，前端可展开核对。
- **提升私有知识复用**：文档一次导入、自动切分与向量化，支持重建索引；检索与问答解耦，可独立调优与测试。
- **低成本数字人闭环**：默认内置本地 BGE-M3 向量化，以及离线兜底组件（哈希向量、抽取式回答、占位音、占位数字人渲染），无 API Key 也能演示完整链路；所有外部能力以适配器形式可插拔。
- **低延迟网页播报**：WebRTC 推送音视频，WebSocket 承载信令与控制事件；字幕与口型由服务端音频播放进度驱动。
- **可运维**：知识库管理与问答日志便于排查与评估。

## 2. 系统分层

```text
┌──────────────────────────── 浏览器前端（React + Vite）────────────────────────────┐
│  ChatPage（舞台 video + 字幕 + 打断 / 对话 + 来源）  KBPage（上传/分段/检索测试） │
│  LogsPage（日志）        useDigitalHuman（状态）       DigitalHumanClient（RTC/WS）│
└───────────────┬───────────────────────────────┬─────────────────────────────────┘
                │ REST (/api/*)                 │ WebSocket (/ws/rtc/{sid}) + WebRTC
┌───────────────▼───────────────────────────────▼─────────────────────────────────┐
│                                FastAPI 接入层                                     │
│  api/kb.py        api/chat.py        api/logs.py        api/rtc.py               │
└───────┬───────────────┬───────────────────────┬────────────────┬─────────────────┘
        │               │                       │                │
┌───────▼───────────────▼───────┐   ┌───────────▼────────────┐   │
│ services/ingest.py（索引构建）│   │ services/qa.py（RAG编排）│   │
│ services/qa.py   （向量检索） │   │  rag/prompt.py + llm.py │   │
│ rag/loaders · splitter ·      │   └────────────────────────┘   │
│ embeddings · vector_store ·   │                                │
│ retriever · reranker · schemas│                                │
└───────┬───────────────────────┘                                │
        │ SQLAlchemy + SQLite（documents / chunks / qa_logs）     │
        │                                                        │
┌───────▼────────────────────────────────────────────────────────▼─────────────────┐
│ speech/session.py  DigitalHumanSession（播报状态机 · 音频游标 · 字幕调度 · 打断） │
│   ├─ speech/tts.py       TTS 适配器 → AudioClip(pcm + 字幕时间轴)                 │
│   ├─ avatar/renderer.py  AvatarRenderer（占位渲染 / 可接 MuseTalk、Wav2Lip）       │
│   └─ rtc/tracks.py       aiortc 音视频轨道（20ms 音频帧 / 25fps 视频帧）           │
└──────────────────────────────────────────────────────────────────────────────────┘
```

## 3. 数据模型

| 表 | 字段（关键） | 说明 |
| --- | --- | --- |
| `documents` | `id, filename, title, sha256, status, error, chunk_count, embedder_name, raw_text, created_at` | 原始文本保留用于重建索引；`sha256` 用于去重；`status ∈ processing/ready/failed` |
| `chunks` | `id, document_id, chunk_index, content, char_count, embedding(BLOB), meta` | `embedding` 为 float32 归一化向量字节；文档删除时级联删除 |
| `qa_logs` | `id, session_id, question, answer, model, sources(JSON), retrieved_count, latency_ms, error, created_at` | `sources` 保存召回片段与相似度，支持日志回看与评估 |

**向量存储**：`VectorStore` 基于 Chroma `PersistentClient` 持久化集合（默认目录 `TALKLIVE_DATA_DIR/chroma`，集合 `talklive_chunks`，距离度量 `cosine`）。Chroma 文档 ID 为 `str(chunk.id)`，`document` 保存分块原文，`metadata` 保存 `chunk_id / document_id / chunk_index / source / document_title / content_type / embedder`；`chunks.embedding` 仍保留用于启动同步与重建索引。启动时 `load_index_from_db` 仅补齐 Chroma 缺失的 ID 并清理陈旧 ID；切换 Embedding 模型或维度后会跳过不匹配的向量并给出告警，需对文档执行「重建索引」。`VectorStore.version` 在每次写入/删除/清空/同步后递增。

**混合检索与精排**：`HybridRetriever` 分别执行 Dense（Chroma，BGE-M3 查询向量，默认 Top 20，可配置余弦相似度阈值 `RETRIEVAL_MIN_SCORE`）与 BM25（jieba + 型号编号正则分词，默认 Top 20）召回，使用 RRF（`rrf_k=60`）按排名融合去重（默认取 Top 20），再交给 `Reranker`（BGE-Reranker-v2-m3，默认精排输出 3~5 条）。`RetrievedDocument` 为不可变统一结果对象，携带 `dense_score / bm25_score / rrf_score / rerank_score` 与 `sources`。`rerank_score` 是原始相关性分，不是概率。BM25 索引在进程内按 `VectorStore.version` 惰性构建/自动重建；Reranker 模型懒加载单例，加载或推理失败时自动降级返回 RRF 顺序并告警。

## 4. RAG 流程

```mermaid
sequenceDiagram
    participant U as 浏览器
    participant API as FastAPI
    participant E as Embedder
    participant V as VectorStore
    participant R as HybridRetriever+BM25
    participant RR as Reranker
    participant L as LLM
    participant DB as SQLite
    U->>API: POST /api/chat/ask {question, session_id}
    API->>R: retrieve(question, top_k)
    R->>E: embed_query(question)
    E-->>R: 查询向量
    R->>V: query(top_k=dense_top_k, min_score)
    V-->>R: Dense RetrievedDocument 列表
    R->>R: BM25 召回 top_k + RRF 融合
    R->>RR: rerank(query, fused, top_k)
    RR-->>R: rerank_score 降序 Top-K
    R-->>API: list[RetrievedDocument]
    API->>DB: 读取分段与文档标题
    API->>L: chat(messages = system + 参考资料 + 问题)
    L-->>API: 回答文本（带 [1][2] 引用）
    API->>DB: 写入 qa_logs（含 sources、latency）
    API-->>U: {log_id, answer, sources, latency_ms, model}
```

- **切分**：`split_text` 使用递归分隔符优先级（段落 → 换行 → 句末标点 → 逗号/空格 → 硬切），原子片段按 `chunk_size` 贪心合并，并在相邻块之间回退约 `chunk_overlap` 个字符作为重叠上下文。
- **提示词**：系统提示严格约束「只依据参考资料」「不足则拒答」「句末标注 [n]」「口语化短句（便于 TTS 朗读）」；参考资料以 `<doc id="n" title="...">` 形式编号注入，便于模型引用和兜底解析。
- **拒答策略**：无召回时直接返回固定话术，不调用大模型；模型异常时仍写入失败日志（含 `error`）后返回 502。
- **离线兜底 LLM**：`ExtractiveLLM` 解析提示词中的 `<doc>` 块并拼接前两条片段作为回答，仅用于无 Key 演示。

## 5. 数字人播报与状态机

```mermaid
stateDiagram-v2
    [*] --> idle
    idle --> preparing: speak(turn_id, text)
    preparing --> speaking: TTS 完成，设置音频起点(提前 150ms)
    preparing --> idle: interrupt / 合成失败
    speaking --> idle: 音频播放到末尾（speaking_end）
    speaking --> idle: interrupt（interrupted 事件）
    speaking --> preparing: 新的 speak（取消旧任务）
```

### 5.1 时间轴与同步机制

- 每条 `AudioClip` 包含：48kHz 单声道 int16 PCM、`duration_ms`、以及按标点切分的字幕片段与 `start_ms/end_ms`。
- **音频播放进度以样本游标为准**：`AvatarAudioTrack.recv()` 每 20ms（960 样本）调用 `session.read_audio()`，把当前游标处的 PCM 帧交给 WebRTC；待机时输出静音保持连接。
- **口型**：视频轨道以 25fps 调用 `session.avatar_state(now)`，取音频游标前后约 25ms 窗口的 RMS，映射到 `mouth_open ∈ [0,1]` 并做指数平滑；待机时口型归零，渲染器播放眨眼与呼吸动作。
- **字幕**：播报任务循环等待 `_audio_cursor` 到达每句起始样本位置后推送 `subtitle` 事件，因此字幕与声音使用同一播放游标，不依赖客户端计时。
- **结束判定**：游标到达音频末尾后进入 `idle`，推送 `speaking_end` 与 `state: idle`。

### 5.2 打断控制

`interrupt` 的处理顺序：标记 `state=idle` → 清空当前 `AudioClip` 与游标 → 取消播报 task 并等待退出 → 推送 `interrupted` 与 `state: idle`。由于音频轨道读取的是 session 当前状态，下一帧（≤20ms）即输出静音，视频帧同步回到待机口型；前端收到事件后清空字幕与高亮。

### 5.3 WebRTC 与信令

- 浏览器创建 `video`/`audio` 两个 `recvonly` 收发器并发送 Offer；服务端 `create_peer` 添加 `AvatarAudioTrack` 与 `AvatarVideoTrack`，返回 Answer；双方通过 WebSocket 交换 ICE 候选（Trickle ICE）。
- 服务端不配置 STUN/TURN，适用于本机/局域网演示；跨公网部署时需在 `RTCPeerConnection` 配置 ICE 服务器。
- 控制事件（`state / subtitle / speaking_end / interrupted / error`）与信令共用同一条 WebSocket，避免额外通道。

## 6. 前端结构

- `App.tsx`：顶栏导航（hash 路由）、健康状态轮询；`useDigitalHuman` 提升到应用层，页面切换时保持 WebRTC 会话与播报不中断。
- `ChatPage`：舞台区（`<video>` 播放 WebRTC 媒体流、状态徽标、字幕条、打断/静音/重连按钮）+ 对话区（消息列表、引用来源折叠、自动播报开关、输入框）。发送新问题时若正在播报会先调用 `interrupt`。
- `KnowledgeBasePage`：拖拽/点击上传（批量顺序处理并展示进度）、文档表格（状态/分段/重建/删除）、分段查看弹窗、检索测试。
- `LogsPage`：问答日志表格、关键词搜索、分页、详情弹窗与删除。

## 7. 关键取舍

| 决策 | 选择 | 理由 |
| --- | --- | --- |
| 向量存储 | Chroma PersistentClient（本地持久化）+ SQLite 元数据 | 无需独立服务，支持持久化、metadata 过滤与批量删除 |
| 默认 Embedding | 本地 BGE-M3（可回退 hashing 离线哈希） | 真实语义检索；hashing 仅作离线兜底 |
| 混合召回 | Dense + BM25（jieba/编号正则），RRF 融合 | 语义改写与专有名词/编号互补；RRF 只比较排名避免跨算法分值不可比 |
| 精排 | 本地 BGE-Reranker-v2-m3（异常降级 RRF） | 交叉编码器提升 Top-K 精度；降级保证模型不可用时检索仍可用 |
| 默认 LLM | 抽取式拼接 | 无 Key 时仍可验证检索、引用与播报链路 |
| 默认 TTS | 占位提示音 | 离线可验证字幕/口型/打断时序；`edge` 一行配置即可换真人声 |
| 数字人 | Pillow 实时绘制占位形象 | 无 GPU/大模型依赖；`AvatarRenderer` 接口可平滑替换为 MuseTalk/Wav2Lip |
| 字幕时间轴 | 按字符权重估算（或 TTS 边界） | 通用、无厂商依赖；接入真实 TTS 后可改用词级时间戳提升精度 |
| 文档索引方式 | 请求内同步 | 实现简单、状态清晰；大文件可演进为后台任务 |

## 8. 演进方向

1. **真实唇形模型**：在 `avatar/` 下新增 `MuseTalkRenderer`（或远程调用推理服务），输入口型驱动帧/音频特征并输出 RGB 帧。
2. **流式生成与分句播报**：LLM 流式输出后按句切分，逐句 TTS 并追加到播报队列，缩短首句等待时间。
3. **检索优化演进**：已实现 Dense + BM25 + RRF + BGE-Reranker-v2-m3；后续可补充阈值调优、多路召回权重与评估集回归。
4. **后台索引任务与进度**：引入任务队列，前端轮询文档状态。
5. **多租户与鉴权**：用户体系、知识库隔离、接口鉴权与审计。
6. **质量评估**：基于 `qa_logs` 统计召回命中率、拒答率、引用覆盖率与平均响应耗时。
