# RAG 检索与精排评测

独立于业务 `/api/chat/ask` 与业务 Chroma 数据的评测框架：对同一语料与同一批查询，依次运行
`Dense`、`BM25`、`Hybrid + RRF`、`Hybrid + RRF + Reranker` 四组消融，输出质量指标、
索引/分阶段延迟、RSS/显存与分数分布，并导出 `metrics_summary.json` 与 `eval_report.md`。

## 文件清单

| 文件 | 作用 |
|---|---|
| `run_eval.py` / `runner.py` | CLI 入口、临时 Chroma 建库、四组消融、分阶段计时、内存/显存采集 |
| `data_loader.py` | DuRetrieval 公开基准抽样加载 + 本地中文业务模板加载 |
| `metrics.py` | Recall@k / Hit Rate@k / MRR@10 / NDCG@10、分位数、阈值观察 |
| `reporting.py` | 生成 `metrics_summary.json`、`eval_report.md`、`per_query_results.jsonl` 与 Bad Case 选择 |
| `visualize.py` + `dashboard_template.html` | 由结果 JSON 生成深浅色自适应图表页 `results/dashboard.html`（悬停提示 + 数据表） |
| `export_charts.py` | 由结果 JSON 导出 6 张高清 PNG 图表到 `results/charts/`（Pillow，无浏览器依赖） |
| `data/business_corpus.jsonl` | 本地中文业务语料（38 段，含干扰片段） |
| `data/business_queries.jsonl` | 18 条中文查询：专有名词/编号、口语化改写、跨段落定位、无答案/干扰题 |
| `tests/test_rag_eval.py` | 指标、抽样、Bad Case 与报告生成单元测试（不加载真实模型） |
| `results/` | 运行输出报告 |

## 运行命令

```bash
cd backend

# 公开主基准：DuRetrieval 抽样（默认 1000 文档 / 150 查询 / Top 20）
HF_HUB_OFFLINE=1 .venv/bin/python -m eval.run_eval \
  --dataset duretrieval --max-docs 1000 --max-queries 150 --top-k 20 \
  --output-dir eval/results/duretrieval-1000d-150q

# 本地中文业务模板回归集（含 5 条无答案/干扰题）
HF_HUB_OFFLINE=1 .venv/bin/python -m eval.run_eval \
  --dataset business --max-docs 1000 --max-queries 150 --top-k 20 \
  --output-dir eval/results/business

# 跳过 Reranker（只跑前 3 组）
HF_HUB_OFFLINE=1 .venv/bin/python -m eval.run_eval \
  --dataset business --skip-rerank --output-dir eval/results/business-norerank

# 生成图表页（读取两次评测结果，输出 results/dashboard.html）
.venv/bin/python -m eval.visualize

# 导出静态高清 PNG 图表（输出 results/charts/*.png）
.venv/bin/python -m eval.export_charts

# 单元测试
.venv/bin/python -m pytest eval/tests -q
```

首次使用 DuRetrieval 时需要联网下载 `mteb/DuRetrieval` 的 3 个 parquet（corpus 约 64MB，
queries/qrels 很小）；本机缓存后可用 `HF_HUB_OFFLINE=1`。直连超时时先执行 `proxy` 设置代理。

## 口径与隔离

- **数据隔离**：每次运行创建独立临时目录与随机 collection 名（`rag_eval_<hex>`），结束后删除；
  不读写业务 `TALKLIVE_DATA_DIR/chroma`，也不修改 `/api/chat/ask`。
- **抽样**：随机打乱的 query 依次选取（seed 固定可复现），其正样本文档全部入样，剩余容量用随机干扰文档补齐。
  无答案查询（`relevant` 为空）不参与 Recall/NDCG 平均，单独用于 Query Top1 分值与阈值观察。
- **指标**：`Recall@k` = Top-k 命中相关文档数 / 该 query 全部相关文档数；`Hit Rate@k` = Top-k 是否命中至少 1 篇相关文档；
  `MRR@10` / `NDCG@10` 按 Top-10 计算（NDCG 使用 qrels 分级/二值分数）。
- **延迟**：逐阶段在 GPU 同步边界内计时；Embedding 查询向量在各消融组间复用；模型加载、Embedding 预热、
  jieba 初始化与首轮推理计入预热，不计入查询延迟或建库吞吐。
- **分数**：`rerank_score` 是 BGE-Reranker-v2-m3 的原始相关性分值（logit），**仅用于排序，不是概率或可信度百分比**。
  阈值分析仅供后续 `RETRIEVAL_MIN_SCORE`/拒答阈值研究参考。
- **DuRetrieval 抽样注意**：DuRetrieval 每个 query 平均有约 5 篇相关段落，1000 文档/150 查询时唯一相关文档占比约 77%，
  Recall 容易偏饱和；报告会显示该占比，可增大 `--max-docs` 增加干扰文档后复核。
