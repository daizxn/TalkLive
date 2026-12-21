"""第三阶段混合检索最小验证脚本（真实 BGE-M3 + Chroma + BM25 + BGE-Reranker-v2-m3）。

覆盖两类问题并打印各阶段对比与耗时：
1. 专有名词/型号编号问题（BM25 优势）：如 X100-Pro、RMA-2024-001
2. 语义改写问题（Dense 优势）：措辞与原文几乎无重合

用法：
    cd backend && .venv/bin/python scripts/verify_retrieval.py
    # 模型已缓存时可离线运行：
    HF_HUB_OFFLINE=1 .venv/bin/python scripts/verify_retrieval.py
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.rag.embeddings import BGEEmbedder  # noqa: E402
from app.rag.reranker import Reranker  # noqa: E402
from app.rag.retriever import HybridRetriever, rrf_fuse  # noqa: E402
from app.rag.schemas import RetrievedDocument  # noqa: E402
from app.rag.vector_store import VectorRecord, VectorStore  # noqa: E402

CORPUS = [
    {
        "text": "标准版购买后 7 天内可以无理由申请退款，退款将在 3 个工作日内原路退回。",
        "document_id": 1,
        "chunk_index": 0,
        "source": "handbook.md",
        "title": "产品手册",
    },
    {
        "text": "企业版退款需要联系客户经理提交书面申请，审核通过后 10 个工作日内到账。",
        "document_id": 1,
        "chunk_index": 1,
        "source": "handbook.md",
        "title": "产品手册",
    },
    {
        "text": "专业版购买后 7 天内可申请退款，若已产生通话用量则按实际用量扣除后退还差额。",
        "document_id": 1,
        "chunk_index": 2,
        "source": "handbook.md",
        "title": "产品手册",
    },
    {
        "text": "私有化部署仅面向企业版开放，部署型号要求 X100-Pro，最低需要 8 核 16G 内存与 200GB 磁盘空间。",
        "document_id": 2,
        "chunk_index": 0,
        "source": "deploy.md",
        "title": "部署指南",
    },
    {
        "text": "标准版与专业版支持公有云 SaaS 部署，开通账号后即可使用，无需自行准备服务器；X200-Lite 型号仅支持公有云。",
        "document_id": 2,
        "chunk_index": 1,
        "source": "deploy.md",
        "title": "部署指南",
    },
    {
        "text": "紧急故障工单支持 7×24 小时受理，专业版与企业版客户享受 2 小时内响应；工单编号格式为 RMA-2024-001。",
        "document_id": 3,
        "chunk_index": 0,
        "source": "support.md",
        "title": "服务支持",
    },
    {
        "text": "人工客服工作时间为每天 9:00 到 21:00，节假日照常服务。",
        "document_id": 3,
        "chunk_index": 1,
        "source": "support.md",
        "title": "服务支持",
    },
    {
        "text": "在线数字人客服 7×24 小时在线，可以随时咨询产品问题。",
        "document_id": 3,
        "chunk_index": 2,
        "source": "support.md",
        "title": "服务支持",
    },
]


def _build_embedder() -> BGEEmbedder:
    cfg = get_settings()
    return BGEEmbedder(
        model_name=cfg.embedding_model or "BAAI/bge-m3",
        device=cfg.embedding_device,
        batch_size=cfg.embedding_batch_size,
        max_length=cfg.embedding_max_length,
        max_chars=cfg.embedding_max_chars,
        normalize=cfg.embedding_normalize,
        use_fp16=cfg.embedding_use_fp16,
        cache_dir=cfg.embedding_cache_dir or None,
    )


def _fmt(doc: RetrievedDocument, score_name: str) -> str:
    score = getattr(doc, score_name)
    score_text = "None" if score is None else f"{float(score):.4f}"
    snippet = doc.content.replace("\n", " ")[:26]
    return f"    id={doc.id} {score_name}={score_text} sources={doc.sources} | {snippet}..."


def _run_query(
    retriever: HybridRetriever,
    query: str,
    *,
    label: str,
    where: dict | None = None,
) -> dict:
    cfg = retriever.settings

    t0 = time.perf_counter()
    dense = retriever.retrieve_dense(
        query,
        top_k=cfg.dense_top_k,
        where=where,
        min_score=cfg.min_score,
    )
    dense_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    bm25 = retriever.retrieve_bm25(query, top_k=cfg.bm25_top_k, where=where)
    bm25_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    fused = rrf_fuse(dense, bm25, k=cfg.rrf_k, top_k=cfg.fusion_top_k)
    fusion_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    reranked = retriever.reranker.rerank(query, fused, top_k=cfg.rerank_top_k)
    rerank_ms = (time.perf_counter() - t0) * 1000

    print(f"\n=== {label} ===")
    print(f"Query: {query}")
    print(
        f"Timing: dense={dense_ms:.1f}ms bm25={bm25_ms:.1f}ms "
        f"rrf={fusion_ms:.1f}ms rerank={rerank_ms:.1f}ms"
    )
    print(f"[Dense Top-{min(5, len(dense))}] ({len(dense)} 条召回)")
    for doc in dense[:5]:
        print(_fmt(doc, "dense_score"))
    print(f"[BM25 Top-{min(5, len(bm25))}] ({len(bm25)} 条召回)")
    for doc in bm25[:5]:
        print(_fmt(doc, "bm25_score"))
    print(f"[RRF Top-{min(5, len(fused))}] ({len(fused)} 条融合候选)")
    for doc in fused[:5]:
        print(_fmt(doc, "rrf_score"))
    print(f"[Rerank Top-{len(reranked)}]")
    for doc in reranked:
        print(_fmt(doc, "rerank_score"))
    return {
        "dense": dense,
        "bm25": bm25,
        "fused": fused,
        "reranked": reranked,
        "ms": {"dense": dense_ms, "bm25": bm25_ms, "rrf": fusion_ms, "rerank": rerank_ms},
    }


def main() -> int:
    cfg = get_settings()
    embedder = _build_embedder()
    persist_dir = Path(tempfile.mkdtemp(prefix="talklive-retrieval-verify-"))
    store = VectorStore(
        persist_dir=persist_dir / "chroma",
        collection_name="talklive_retrieval_verify",
    )

    vectors = embedder.embed_documents([item["text"] for item in CORPUS])
    records = [
        VectorRecord(
            id=idx + 1,
            document_id=item["document_id"],
            vector=vectors[idx],
            content=item["text"],
            metadata={
                "chunk_id": idx + 1,
                "document_id": item["document_id"],
                "chunk_index": item["chunk_index"],
                "source": item["source"],
                "document_title": item["title"],
                "content_type": "text/markdown",
                "embedder": embedder.name,
            },
        )
        for idx, item in enumerate(CORPUS)
    ]
    store.load(records)

    reranker = Reranker(
        model_name=cfg.reranker_model,
        device=cfg.reranker_device,
        batch_size=cfg.reranker_batch_size,
        max_length=cfg.reranker_max_length,
        use_fp16=cfg.reranker_use_fp16,
        cache_dir=cfg.reranker_cache_dir or None,
    )
    retriever = HybridRetriever(
        embedder=embedder,
        store=store,
        reranker=reranker,
        settings=cfg,
    )
    print(
        f"Embedder: {embedder.name} | Reranker: {reranker.name} | "
        f"dense_top_k={cfg.dense_top_k} bm25_top_k={cfg.bm25_top_k} "
        f"fusion_top_k={cfg.fusion_top_k} rerank_top_k={cfg.rerank_top_k} rrf_k={cfg.rrf_k}"
    )
    # 预热 Reranker（首次加载/下载单独计时），避免混入单次查询推理耗时
    t0 = time.perf_counter()
    reranker.rerank("预热", [RetrievedDocument(id="0", content="预热文本", metadata={})], top_k=1)
    load_ms = (time.perf_counter() - t0) * 1000
    print(f"Reranker 首次加载耗时：{load_ms:.1f}ms（已加载={reranker._model is not None}）")

    # 1) 专有名词/型号编号：BM25 应精准命中目标分块（id=4，X100-Pro）
    code_result = _run_query(
        retriever,
        "X100-Pro 私有化部署需要什么配置？",
        label="专有名词/型号编号（BM25 优势）",
    )
    code_top_bm25 = code_result["bm25"][0].id if code_result["bm25"] else None
    code_top_dense = code_result["dense"][0].id if code_result["dense"] else None
    code_top_final = code_result["reranked"][0].id if code_result["reranked"] else None
    assert code_top_bm25 == "4", f"BM25 未命中 X100-Pro 目标分块：{code_top_bm25}"
    assert code_top_final == "4", f"精排未命中 X100-Pro 目标分块：{code_top_final}"

    # 2) 工单编号类专有名词（RMA-2024-001，id=6）
    ticket_result = _run_query(
        retriever,
        "工单编号 RMA-2024-001 的响应时效是多久？",
        label="编号/专有名词（BM25 优势）",
    )
    assert ticket_result["bm25"] and ticket_result["bm25"][0].id == "6"
    assert ticket_result["reranked"] and ticket_result["reranked"][0].id == "6"

    # 3) 语义改写：与原文几乎没有相同关键词（目标 id=1 标准版退款政策）
    semantic_result = _run_query(
        retriever,
        "刚买的产品如果不满意，能把钱拿回来吗，大概要等几天？",
        label="语义改写（Dense 优势）",
    )
    semantic_top_dense = semantic_result["dense"][0].id if semantic_result["dense"] else None
    semantic_top_final = (
        semantic_result["reranked"][0].id if semantic_result["reranked"] else None
    )
    assert semantic_top_dense == "1", f"Dense 未命中语义改写目标分块：{semantic_top_dense}"
    assert semantic_top_final == "1", f"精排未命中语义改写目标分块：{semantic_top_final}"
    semantic_bm25_top = semantic_result["bm25"][0].id if semantic_result["bm25"] else None

    # 4) metadata 过滤（只检索部署指南）
    filtered_result = _run_query(
        retriever,
        "X100-Pro 配置要求",
        label="metadata 过滤（source=deploy.md）",
        where={"source": "deploy.md"},
    )
    assert all(doc.metadata.get("source") == "deploy.md" for doc in filtered_result["fused"])
    assert filtered_result["reranked"] and filtered_result["reranked"][0].id == "4"

    print("\nSummary:")
    print(f"  X100-Pro  query: dense_top={code_top_dense} bm25_top={code_top_bm25} final_top={code_top_final}")
    print(
        f"  Semantic  query: dense_top={semantic_top_dense} "
        f"bm25_top={semantic_bm25_top} final_top={semantic_top_final}"
    )
    print(
        "PASS: Dense + BM25 + RRF + BGE-Reranker-v2-m3 混合检索验证通过"
        f"（reranker_loaded={reranker._model is not None}）"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
