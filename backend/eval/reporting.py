"""评测结果导出：metrics_summary.json、eval_report.md 与逐查询明细。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

METHOD_ORDER = ("dense", "bm25", "hybrid_rrf", "hybrid_rrf_rerank")


def _json_default(value: Any) -> Any:
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:  # noqa: BLE001
            pass
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (set, tuple)):
        return list(value)
    return str(value)


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _first_relevant_rank(record: dict[str, Any], method: str) -> int | None:
    relevant = set(record.get("relevant_doc_ids") or [])
    if not relevant:
        return None
    ranking = ((record.get("methods") or {}).get(method) or {}).get("ranked_ids") or []
    for rank, doc_id in enumerate(ranking, start=1):
        if str(doc_id) in relevant:
            return rank
    return None


def _top1_score(record: dict[str, Any], method: str, field: str) -> float | None:
    results = ((record.get("methods") or {}).get(method) or {}).get("top_results") or []
    if not results:
        return None
    value = results[0].get(field)
    return float(value) if value is not None else None


def _select_bad_cases(
    per_query_records: list[dict[str, Any]],
    *,
    limit: int = 5,
) -> list[dict[str, Any]]:
    answerable = [r for r in per_query_records if not r.get("no_answer") and r.get("relevant_doc_ids")]
    no_answer = [r for r in per_query_records if r.get("no_answer")]
    selected: list[dict[str, Any]] = []
    used_queries: set[str] = set()

    def add_case(case_type: str, title: str, record: dict[str, Any], diagnosis: str) -> None:
        if len(selected) >= limit or record["query_id"] in used_queries:
            return
        used_queries.add(record["query_id"])
        comparison = {
            method: _first_relevant_rank(record, method)
            for method in METHOD_ORDER
            if method in (record.get("methods") or {})
        }
        selected.append(
            {
                "type": case_type,
                "title": title,
                "query_id": record["query_id"],
                "query": record["query"],
                "category": record.get("category", ""),
                "relevant_doc_ids": record.get("relevant_doc_ids") or [],
                "relevant_docs": record.get("relevant_docs") or [],
                "diagnosis": diagnosis,
                "first_relevant_rank": comparison,
                "top_results": {
                    method: ((record.get("methods") or {}).get(method) or {}).get("top_results", [])[:3]
                    for method in ("hybrid_rrf", "hybrid_rrf_rerank", "dense", "bm25")
                    if method in (record.get("methods") or {})
                },
            }
        )

    # 1. 无答案查询仍返回高分段：拒答阈值风险
    if no_answer:
        def no_answer_key(record: dict[str, Any]) -> tuple[int, float]:
            rerank_score = _top1_score(record, "hybrid_rrf_rerank", "rerank_score")
            if rerank_score is not None:
                return (1, rerank_score)
            dense_score = _top1_score(record, "dense", "dense_score")
            if dense_score is not None:
                return (0, dense_score)
            return (-1, float("-inf"))

        worst_no_answer = max(no_answer, key=no_answer_key)
        add_case(
            "no_answer_high_score",
            "无答案查询仍召回较高分片段（拒答阈值风险）",
            worst_no_answer,
            "知识库无答案查询不应被回答。当前链路仍返回候选片段，"
            "其 top1 分值为原始相关性分值（非概率），需结合无答案/有答案 top1 分布校准拒答阈值。",
        )

    # 2. Reranker 相比 RRF 名次下降
    degraded: list[tuple[int, dict[str, Any]]] = []
    for record in answerable:
        if "hybrid_rrf_rerank" not in (record.get("methods") or {}):
            continue
        rrf_rank = _first_relevant_rank(record, "hybrid_rrf")
        rerank_rank = _first_relevant_rank(record, "hybrid_rrf_rerank")
        if rrf_rank is not None and (rerank_rank is None or rerank_rank > rrf_rank):
            degraded.append(((rerank_rank or 99) - rrf_rank, record))
    if degraded:
        degraded.sort(key=lambda item: (-item[0], item[1]["query_id"]))
        gap, record = degraded[0]
        add_case(
            "rerank_degraded",
            "Reranker 精排后相关文档名次下降",
            record,
            f"相关文档在 RRF 中排名第 {_first_relevant_rank(record, 'hybrid_rrf')}，"
            f"经 Reranker 后变为第 {_first_relevant_rank(record, 'hybrid_rrf_rerank') or '未命中'}（名次差 {gap}）。"
            "常见原因是查询与片段的词面/语义匹配偏差，可检查 max_length 截断或候选质量。",
        )

    # 3. Reranker 将相关文档挤出 Top10（RRF 原本命中）
    rerank_missed: list[dict[str, Any]] = []
    for record in answerable:
        if "hybrid_rrf_rerank" not in (record.get("methods") or {}):
            continue
        rrf_rank = _first_relevant_rank(record, "hybrid_rrf")
        rerank_rank = _first_relevant_rank(record, "hybrid_rrf_rerank")
        if rrf_rank is not None and rrf_rank <= 10 and (rerank_rank is None or rerank_rank > 10):
            rerank_missed.append(record)
    if rerank_missed:
        record = rerank_missed[0]
        add_case(
            "rerank_missed_top10",
            "Reranker 将原本命中的相关文档挤出 Top10",
            record,
            "RRF 融合结果前 10 已包含相关文档，但精排后掉出 Top10，说明交叉编码器对当前片段打分偏低。",
        )

    # 4. Reranker Top1 错误
    top1_wrong = [
        record
        for record in answerable
        if "hybrid_rrf_rerank" in (record.get("methods") or {})
        and _first_relevant_rank(record, "hybrid_rrf_rerank") not in (None, 1)
        and record["query_id"] not in used_queries
    ]
    if top1_wrong:
        record = min(
            top1_wrong,
            key=lambda r: (_first_relevant_rank(r, "hybrid_rrf_rerank") or 99, r["query_id"]),
        )
        add_case(
            "rerank_top1_wrong",
            "Reranker Top1 未命中相关文档",
            record,
            f"相关文档最佳排名为第 {_first_relevant_rank(record, 'hybrid_rrf_rerank')}，"
            "Top1 被其他高 lexical/语义相似但实际不相关的片段占据。",
        )

    # 5. Dense 与 BM25 互补失败样例
    dense_only = [
        record
        for record in answerable
        if record["query_id"] not in used_queries
        and (dense_rank := _first_relevant_rank(record, "dense")) is not None
        and dense_rank <= 3
        and ((_first_relevant_rank(record, "bm25") or 99) > 3)
    ]
    if dense_only:
        record = dense_only[0]
        add_case(
            "dense_hit_bm25_miss",
            "语义召回命中而 BM25 未命中 Top3",
            record,
            "该查询措辞与原文词面重合度低，Dense 语义召回更有效，验证混合检索的必要性。",
        )

    bm25_only = [
        record
        for record in answerable
        if record["query_id"] not in used_queries
        and (bm25_rank := _first_relevant_rank(record, "bm25")) is not None
        and bm25_rank <= 3
        and ((_first_relevant_rank(record, "dense") or 99) > 3)
    ]
    if bm25_only:
        record = bm25_only[0]
        add_case(
            "bm25_hit_dense_miss",
            "BM25 精确词面命中而 Dense 未命中 Top3",
            record,
            "该查询包含型号/编号等精确词面，BM25 关键词召回优势明显，是混合检索的互补来源。",
        )

    # 6. 候选池未召回（召回上限问题）
    candidate_miss = [
        record
        for record in answerable
        if record["query_id"] not in used_queries
        and _first_relevant_rank(record, "dense") is None
        and _first_relevant_rank(record, "bm25") is None
    ]
    if candidate_miss:
        record = candidate_miss[0]
        add_case(
            "candidate_pool_miss",
            "候选池未召回任何相关文档（召回上限失败）",
            record,
            "Dense 与 BM25 的 Top-K 均未包含相关文档，属于召回上限问题，Reranker 无法补救；"
            "可考虑增大 dense_top_k/bm25_top_k 或改进切分与查询改写。",
        )

    # 7. 兜底：用难例将 Bad Case 补足到 5 例
    if len(selected) < min(limit, len(answerable)):
        ranked = sorted(
            [r for r in answerable if r["query_id"] not in used_queries],
            key=lambda r: (
                _first_relevant_rank(r, "hybrid_rrf_rerank") or 99
                if "hybrid_rrf_rerank" in (r.get("methods") or {})
                else _first_relevant_rank(r, "hybrid_rrf") or 99
            ),
            reverse=True,
        )
        for record in ranked:
            if len(selected) >= limit:
                break
            add_case(
                "hard_query",
                "难例：相关文档排名靠后",
                record,
                "按首个相关文档排名挑选的难例，用于检查检索链路短板。",
            )
    return selected


def _metrics_table(summary: dict[str, Any]) -> str:
    methods = summary["retrieval_metrics"]["methods"]
    cutoffs = summary["retrieval_metrics"].get("metric_cutoffs") or list(
        summary["config"].get("metric_cutoffs") or [])
    header_cells = [f"Recall@{k}" for k in cutoffs]
    header = "| 方法 | " + " | ".join(header_cells) + " | MRR@10 | NDCG@10 | Hit Rate@3 | Hit Rate@5 | 评估 query 数 |"
    separator = "|---|" + "---|" * (len(header_cells) + 5)
    lines = [header, separator]
    for method in METHOD_ORDER:
        payload = methods.get(method)
        if payload is None:
            continue
        m = payload["metrics"]
        cells = [payload["description"]]
        cells.extend(_fmt(m.get(f"recall@{k}")) for k in cutoffs)
        cells.extend(
            [
                _fmt(m.get("mrr@10")),
                _fmt(m.get("ndcg@10")),
                _fmt(m.get("hit_rate@3")),
                _fmt(m.get("hit_rate@5")),
                str(m.get("evaluated_queries", 0)),
            ]
        )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _latency_table(summary: dict[str, Any]) -> str:
    lines = [
        "| 阶段 / 链路 | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | 样本数 |",
        "|---|---|---|---|---|---|",
    ]
    labels = {
        "query_embedding": "Query Embedding（BGE-M3）",
        "dense_query": "Dense（Chroma）查询",
        "bm25_query": "BM25 查询",
        "rrf_fusion": "RRF 融合",
        "reranker": "Reranker 推理",
    }
    for stage, stats in summary["latency"]["per_query_ms"].items():
        lines.append(
            f"| {labels.get(stage, stage)} | {_fmt(stats.get('mean'), 2)} | "
            f"{_fmt(stats.get('p50'), 2)} | {_fmt(stats.get('p95'), 2)} | "
            f"{_fmt(stats.get('p99'), 2)} | {stats.get('count', 0)} |"
        )
    e2e_labels = {
        "dense_e2e": "端到端：Dense-only",
        "bm25_e2e": "端到端：BM25-only",
        "hybrid_rrf_e2e": "端到端：Hybrid + RRF",
        "hybrid_rrf_rerank_e2e": "端到端：Hybrid + RRF + Reranker",
    }
    for pipeline, stats in summary["latency"]["end_to_end_ms"].items():
        lines.append(
            f"| {e2e_labels.get(pipeline, pipeline)} | {_fmt(stats.get('mean'), 2)} | "
            f"{_fmt(stats.get('p50'), 2)} | {_fmt(stats.get('p95'), 2)} | "
            f"{_fmt(stats.get('p99'), 2)} | {stats.get('count', 0)} |"
        )
    return "\n".join(lines)


def _score_table(label: str, dist: dict[str, Any]) -> str:
    lines = [
        f"**{label}**",
        "",
        "| 类别 | 样本数 | Mean | Median | P10 | P25 | P75 | P90 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for group, title in (("positive", "相关文档"), ("negative", "非相关文档")):
        stats = dist.get(group) or {}
        lines.append(
            f"| {title} | {stats.get('count', 0)} | {_fmt(stats.get('mean'))} | "
            f"{_fmt(stats.get('median'))} | {_fmt(stats.get('p10'))} | {_fmt(stats.get('p25'))} | "
            f"{_fmt(stats.get('p75'))} | {_fmt(stats.get('p90'))} |"
        )
    return "\n".join(lines)


def _threshold_line(name: str, analysis: dict[str, Any]) -> str:
    if not analysis or analysis.get("best_threshold") is None:
        return f"- {name}：{analysis.get('note', '无法计算（缺少正/负样本）')}"
    return (
        f"- {name}：最佳阈值 `>= {_fmt(analysis.get('best_threshold'), 4)}`，"
        f"Precision={_fmt(analysis.get('precision'))}，Recall={_fmt(analysis.get('recall'))}，"
        f"F1={_fmt(analysis.get('f1'))}，正样本通过率={_fmt(analysis.get('positive_pass_rate'))}，"
        f"负样本通过率={_fmt(analysis.get('negative_pass_rate'))}"
    )


def _bad_case_section(bad_cases: list[dict[str, Any]]) -> str:
    if not bad_cases:
        return "未发现明显 Bad Case。"
    lines: list[str] = []
    for idx, case in enumerate(bad_cases, start=1):
        lines.append(f"### 案例 {idx}：{case['title']}")
        lines.append("")
        lines.append(f"- 查询（{case['query_id']}｜{case.get('category') or '未分类'}）：{case['query']}")
        relevant_parts = []
        for doc in case.get("relevant_docs") or []:
            relevant_parts.append(f"`{doc['id']}`：{doc.get('snippet', '')}")
        lines.append(f"- 相关文档：{'；'.join(relevant_parts) if relevant_parts else '无（无答案查询）'}")
        rank_parts = []
        for method, rank in case.get("first_relevant_rank", {}).items():
            rank_parts.append(f"{method}={'第 ' + str(rank) + ' 位' if rank else 'Top-K 未命中'}")
        lines.append(f"- 首个相关文档排名：{'；'.join(rank_parts) if rank_parts else 'N/A'}")
        lines.append(f"- 诊断：{case['diagnosis']}")
        lines.append("")
        for method_name, label in (
            ("hybrid_rrf_rerank", "Reranker 精排 Top3"),
            ("hybrid_rrf", "RRF 融合 Top3"),
        ):
            results = (case.get("top_results") or {}).get(method_name) or []
            if not results:
                continue
            lines.append(f"**{label}**")
            lines.append("")
            lines.append("| 名次 | 文档 ID | 相关 | 来源 | dense_score | bm25_score | rrf_score | rerank_score | 片段 |")
            lines.append("|---|---|---|---|---|---|---|---|---|")
            for item in results:
                snippet = str(item.get("snippet", "")).replace("|", "\\|")
                lines.append(
                    f"| {item.get('rank')} | `{item.get('id')}` | "
                    f"{'是' if item.get('is_relevant') else '否'} | "
                    f"{','.join(item.get('sources') or [])} | "
                    f"{_fmt(item.get('dense_score'))} | {_fmt(item.get('bm25_score'))} | "
                    f"{_fmt(item.get('rrf_score'))} | {_fmt(item.get('rerank_score'))} | {snippet} |"
                )
            lines.append("")
    return "\n".join(lines).rstrip()


def build_markdown_report(summary: dict[str, Any], bad_cases: list[dict[str, Any]]) -> str:
    env = summary["environment"]
    cfg = summary["config"]
    dataset = summary["dataset"]
    indexing = summary["indexing"]
    memory = summary["memory"]
    gpu_env = env.get("gpu") or {}
    gpu_mem = memory.get("gpu") or {}
    lines: list[str] = []
    lines.append("# TalkLive RAG 检索与精排评测报告")
    lines.append("")
    lines.append(f"- 生成时间（UTC）：{summary['generated_at']}")
    lines.append(
        f"- 数据集：{dataset['name']}（{dataset['meta'].get('source', '')}）；"
        f"文档数 {dataset['documents']}，查询数 {dataset['queries']}"
        f"（可作答 {dataset['answerable_queries']}，无答案 {dataset['no_answer_queries']}）"
    )
    meta = dataset.get("meta") or {}
    if meta.get("unique_positive_docs"):
        ratio = meta["unique_positive_docs"] / max(1, dataset["documents"])
        lines.append(
            f"- 语料构成：唯一相关文档 {meta['unique_positive_docs']} 篇"
            f"（占比 {ratio:.1%}，相关标注 {meta.get('positive_doc_assignments')} 条），"
            f"干扰文档 {meta.get('selected_distractor_docs')} 篇"
            + ("；相关文档占比偏高，Recall 可能偏饱和，可增大 `--max-docs` 复核。" if ratio > 0.5 else "。")
        )
    lines.append(
        f"- 抽样参数：`--max-docs {cfg['max_docs']}`、`--max-queries {cfg['max_queries']}`、"
        f"`--top-k {cfg['top_k']}`、`--seed {cfg['seed']}`、"
        f"`--skip-rerank={cfg['skip_rerank']}`"
    )
    lines.append(
        f"- 运行环境：{env.get('platform')}；CPU {env.get('cpu_model')}（{env.get('cpu_count')} 核）；"
        f"内存 {env.get('total_ram_gb')} GB；Python {env.get('python')}"
    )
    if gpu_env.get("available"):
        lines.append(
            f"- GPU：{gpu_env.get('device')}（显存 {gpu_env.get('total_vram_mb')} MB，"
            f"torch {env.get('packages', {}).get('torch')} / CUDA {gpu_env.get('torch_cuda_version')}）"
        )
    else:
        lines.append("- GPU：不可用（CPU 推理）")
    settings = cfg["retrieval_settings"]
    lines.append(
        f"- 模型与关键参数：Embedding `{settings.get('embedding_model')}`"
        f"（device={settings.get('embedding_device')}, batch_size={settings.get('embedding_batch_size')}）；"
        f"Reranker `{settings.get('reranker_model') or '未启用'}`"
        f"（device={settings.get('reranker_device')}, batch_size={settings.get('reranker_batch_size')}, "
        f"max_length={settings.get('reranker_max_length')}）；"
        f"dense_top_k={settings.get('dense_top_k')}, bm25_top_k={settings.get('bm25_top_k')}, "
        f"fusion_top_k={settings.get('fusion_top_k')}, rrf_k={settings.get('rrf_k')}, "
        f"min_score={settings.get('min_score')}"
    )
    lines.append("")
    lines.append("## 1. 消融对比：检索质量")
    lines.append("")
    lines.append(_metrics_table(summary))
    lines.append("")
    lines.append(
        "- 口径：Recall@k = Top-k 命中的相关文档数 / 该 query 全部相关文档数；"
        "Hit Rate@k = Top-k 是否命中至少 1 篇相关文档；MRR@10 / NDCG@10 按 Top-10 计算（NDCG 使用 qrels 分级分数）。"
    )
    lines.append("- 无答案查询（related 为空）不参与检索指标平均，仅在分数分布与拒答阈值观察中使用。")
    if dataset["no_answer_queries"]:
        lines.append(f"- 本次跳过 {dataset['no_answer_queries']} 条无答案查询。")
    lines.append("")
    lines.append("## 2. 索引构建性能")
    lines.append("")
    embed = indexing["embedding"]
    chroma = indexing["chroma_write"]
    bm25 = indexing["bm25"]
    lines.append("| 指标 | 数值 |")
    lines.append("|---|---|")
    lines.append(f"| 文档/片段数 | {indexing['documents']} |")
    lines.append(
        f"| Embedding 总耗时 | {_fmt(embed['total_s'], 2)} s（{embed['backend']}，"
        f"device={embed['device']}，batch_size={embed['batch_size']}） |"
    )
    lines.append(f"| Embedding 批量吞吐 | {_fmt(embed['chunks_per_s'], 2)} chunks/s |")
    lines.append(
        f"| Chroma 写入耗时 | {_fmt(chroma['total_s'], 2)} s（{chroma['batches']} 批，"
        f"batch={chroma['write_batch_size']}，{_fmt(chroma['chunks_per_s'], 2)} chunks/s，"
        f"distance={chroma['distance']}） |"
    )
    lines.append(
        f"| BM25 建索引耗时 | {_fmt(bm25['total_s'], 3)} s"
        f"（list_documents {_fmt(bm25['list_documents_s'], 3)} s + build {_fmt(bm25['build_s'], 3)} s） |"
    )
    lines.append(f"| 索引总耗时 | {_fmt(indexing['total_index_s'], 2)} s |")
    lines.append(
        f"| 模型/分词库预热 | Embedding {_fmt(summary['runtime'].get('embedding_warmup_s'), 2)} s，"
        f"jieba {_fmt(summary['runtime'].get('jieba_warmup_s'), 2)} s，"
        f"查询/Reranker 预热 {_fmt(summary['runtime'].get('warmup_s'), 2)} s（不计入建库吞吐与查询延迟） |"
    )
    lines.append("")
    lines.append("## 3. 查询延迟分布（毫秒）")
    lines.append("")
    lines.append(_latency_table(summary))
    lines.append("")
    lines.append("## 4. 内存与显存")
    lines.append("")
    lines.append("| 指标 | 数值 |")
    lines.append("|---|---|")
    lines.append(f"| 阶段基线 RSS | {_fmt(memory.get('baseline_rss_mb'), 2)} MB |")
    lines.append(f"| 索引+查询阶段峰值 RSS | {_fmt(memory.get('peak_rss_mb'), 2)} MB |")
    lines.append(f"| 进程峰值 RSS（ru_maxrss，含数据加载） | {_fmt(memory.get('process_peak_rss_mb'), 2)} MB |")
    if gpu_mem.get("available"):
        lines.append(
            f"| GPU 峰值显存（allocated / reserved） | "
            f"{_fmt(gpu_mem.get('peak_allocated_mb'), 1)} / {_fmt(gpu_mem.get('peak_reserved_mb'), 1)} MB"
            f"（{gpu_mem.get('device')}，总计 {gpu_mem.get('total_vram_mb')} MB） |"
        )
    else:
        lines.append("| GPU 峰值显存 | 未使用 GPU |")
    lines.append("")
    lines.append("## 5. 分数分布观察")
    lines.append("")
    lines.append("> 注意：`rerank_score` 为 BGE-Reranker-v2-m3 输出的原始相关性分值（logit），**不是概率**，"
                 "下文仅以分值/阈值形式展示，不换算为可信度百分比。")
    lines.append("")
    dist = summary["score_distributions"]
    lines.append(_score_table("Dense 分值（dense_score，cosine 相似度）", dist.get("dense") or {}))
    lines.append("")
    if dist.get("rerank"):
        lines.append(_score_table("Rerank 分值（rerank_score，原始相关性分值）", dist["rerank"]))
        lines.append("")
    else:
        lines.append("Rerank 分值：未启用或未产生有效分值。")
        lines.append("")
    lines.append("**文档级阈值分析（score >= threshold 判为相关）**")
    lines.append("")
    lines.append(_threshold_line("dense_score", (dist.get("dense") or {}).get("threshold_analysis") or {}))
    if dist.get("rerank"):
        lines.append(_threshold_line("rerank_score", dist["rerank"].get("threshold_analysis") or {}))
    lines.append("")
    top1 = dist.get("query_top1") or {}
    if top1:
        lines.append("**Query 级 Top1 分值（有答案 vs 无答案）**")
        lines.append("")
        lines.append("| 分组 | Query 数 | 分值类型 | Mean | Median | Min | Max |")
        lines.append("|---|---|---|---|---|---|---|")
        for group_key, group_label in (("answerable", "有答案"), ("no_answer", "无答案")):
            group = top1.get(group_key) or {}
            for field, field_label in (("dense_score", "dense_score"), ("rerank_score", "rerank_score")):
                stats = (group.get(field) or {})
                lines.append(
                    f"| {group_label} | {group.get('n_queries', 0)} | {field_label} | "
                    f"{_fmt(stats.get('mean'))} | {_fmt(stats.get('median'))} | "
                    f"{_fmt(stats.get('min'))} | {_fmt(stats.get('max'))} |"
                )
        lines.append("")
        top1_thresholds = top1.get("threshold_analysis") or {}
        if top1.get("no_answer", {}).get("n_queries", 0):
            lines.append("Query Top1 有答案 vs 无答案阈值观察：")
            lines.append("")
            lines.append(_threshold_line("dense top1", top1_thresholds.get("dense") or {}))
            lines.append(_threshold_line("rerank top1", top1_thresholds.get("rerank") or {}))
            lines.append("")
            lines.append(
                f"> 无答案样本数仅 {top1.get('no_answer', {}).get('n_queries', 0)} 条，阈值仅作方向性参考，"
                "上线前应扩充无答案负样本再校准。"
            )
            lines.append("")
    lines.append("## 6. Bad Case 分析")
    lines.append("")
    lines.append(_bad_case_section(bad_cases))
    lines.append("")
    lines.append("## 7. 结论与调优提示")
    lines.append("")
    for note in summary.get("notes") or []:
        lines.append(f"- 说明：{note}")
    lines.extend(_conclusion_bullets(summary))
    lines.append("")
    return "\n".join(lines)


def _conclusion_bullets(summary: dict[str, Any]) -> list[str]:
    bullets: list[str] = []
    methods = summary["retrieval_metrics"]["methods"]
    scored = []
    for method, payload in methods.items():
        ndcg = payload["metrics"].get("ndcg@10")
        if ndcg is not None:
            scored.append((ndcg, method))
    if scored:
        scored.sort(reverse=True)
        best_score, best_method = scored[0]
        bullets.append(
            f"- 质量最佳方法（按 NDCG@10）：`{best_method}`（NDCG@10={_fmt(best_score)}）。"
        )
        rrf = methods.get("hybrid_rrf", {}).get("metrics", {})
        rerank = methods.get("hybrid_rrf_rerank", {}).get("metrics", {})
        dense = methods.get("dense", {}).get("metrics", {})
        bm25 = methods.get("bm25", {}).get("metrics", {})
        if rerank and rrf and rerank.get("ndcg@10") is not None and rrf.get("ndcg@10") is not None:
            delta = rerank["ndcg@10"] - rrf["ndcg@10"]
            bullets.append(
                f"- Reranker 相对 RRF 的 NDCG@10 变化：{delta:+.4f} "
                f"（Recall@3：{_fmt(rerank.get('recall@3'))} vs {_fmt(rrf.get('recall@3'))}）。"
            )
        if rrf and dense and bm25:
            bullets.append(
                f"- RRF 融合 Recall@10={_fmt(rrf.get('recall@10'))}，Dense={_fmt(dense.get('recall@10'))}，"
                f"BM25={_fmt(bm25.get('recall@10'))}，用于判断混合召回增益。"
            )

    per_query = summary["latency"]["per_query_ms"]
    stage_labels = {
        "query_embedding": "Query Embedding",
        "dense_query": "Dense（Chroma）查询",
        "bm25_query": "BM25 查询",
        "rrf_fusion": "RRF 融合",
        "reranker": "Reranker 推理",
    }
    valid_stages = [(stats["mean"], stage) for stage, stats in per_query.items() if stats.get("mean") is not None]
    if valid_stages:
        valid_stages.sort(reverse=True)
        top_mean, top_stage = valid_stages[0]
        bullets.append(f"- 分阶段平均延迟最高：{stage_labels.get(top_stage, top_stage)}（{_fmt(top_mean, 2)} ms）。")
    e2e = summary["latency"]["end_to_end_ms"]
    if e2e.get("hybrid_rrf_rerank_e2e", {}).get("mean") is not None:
        rerank_mean = per_query.get("reranker", {}).get("mean") or 0.0
        total = e2e["hybrid_rrf_rerank_e2e"]["mean"]
        share = (rerank_mean / total * 100.0) if total else 0.0
        bullets.append(
            f"- 完整链路（Hybrid+RRF+Reranker）端到端均值 {_fmt(total, 2)} ms，"
            f"其中 Reranker 平均占比约 {share:.1f}%。"
        )
    embed_info = summary["indexing"]["embedding"]
    bullets.append(
        f"- 建库阶段 Embedding 吞吐 {_fmt(embed_info.get('chunks_per_s'), 2)} chunks/s，"
        f"Chroma 写入 {_fmt(summary['indexing']['chroma_write'].get('total_s'), 2)} s，"
        f"BM25 建索引 {_fmt(summary['indexing']['bm25'].get('total_s'), 3)} s。"
    )
    dist = summary["score_distributions"]
    dense_ta = (dist.get("dense") or {}).get("threshold_analysis") or {}
    if dense_ta.get("best_threshold") is not None:
        bullets.append(
            f"- 阈值参考：仅作用于 Dense 召回阶段的 `RETRIEVAL_MIN_SCORE` 可参考文档级最优 F1 阈值 "
            f"`{_fmt(dense_ta.get('best_threshold'))}`（F1={_fmt(dense_ta.get('f1'))}），但会同时影响召回量，需结合 Recall 权衡。"
        )
    if dist.get("rerank") and (dist["rerank"].get("threshold_analysis") or {}).get("best_threshold") is not None:
        rr_ta = dist["rerank"]["threshold_analysis"]
        bullets.append(
            f"- Rerank 原始分值阈值仅作后续拒答/过滤研究参考：文档级最佳 F1 阈值 "
            f"`{_fmt(rr_ta.get('best_threshold'))}`（F1={_fmt(rr_ta.get('f1'))}）；"
            "它不是概率，应基于业务无答案样本单独校准并保留余量。"
        )
    bullets.append(
        "- 参数调优方向：若 Reranker 是主要延迟瓶颈，可先评估降低 `fusion_top_k`/`dense_top_k`、"
        "增大 `RERANKER_BATCH_SIZE`、保持模型常驻（避免请求期加载）；若建库慢，可调大 `EMBEDDING_BATCH_SIZE` "
        "并增大 Chroma 写入批次；若精确型号/编号查询多，可适当提高 `BM25_TOP_K`；融合稳定性可对比 `RRF_K`。"
    )
    return bullets


def write_evaluation_outputs(
    *,
    output_dir: Path,
    summary: dict[str, Any],
    per_query_records: list[dict[str, Any]],
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    bad_cases = _select_bad_cases(per_query_records)
    summary["bad_cases"] = bad_cases

    summary_path = output_dir / "metrics_summary.json"
    report_path = output_dir / "eval_report.md"
    per_query_path = output_dir / "per_query_results.jsonl"

    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )
    with per_query_path.open("w", encoding="utf-8") as handle:
        for record in per_query_records:
            handle.write(json.dumps(record, ensure_ascii=False, default=_json_default) + "\n")
    report_path.write_text(
        build_markdown_report(summary, bad_cases),
        encoding="utf-8",
    )
