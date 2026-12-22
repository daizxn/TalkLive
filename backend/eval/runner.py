"""RAG 检索与精排评测执行器：消融对比、分阶段延迟、内存与分数分布采集。"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import logging
import os
import platform
import resource
import shutil
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil

os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

from app.config import Settings, get_settings  # noqa: E402
from app.rag.embeddings import Embedder, create_embedder  # noqa: E402
from app.rag.reranker import Reranker  # noqa: E402
from app.rag.retriever import BM25Index, HybridRetriever, rrf_fuse, tokenize  # noqa: E402
from app.rag.schemas import RetrievedDocument  # noqa: E402
from app.rag.vector_store import VectorRecord, VectorStore, reset_chroma_clients  # noqa: E402
from eval.data_loader import EVAL_DIR, EvalDataset, EvalQuery, load_dataset  # noqa: E402
from eval.metrics import (  # noqa: E402
    evaluate_rankings,
    latency_stats,
    metric_cutoffs,
    summarize_values,
    threshold_analysis,
)

logger = logging.getLogger(__name__)

CHROMA_UPSERT_BATCH_SIZE = 256
SNIPPET_LENGTH = 90
TOP_RESULTS_IN_DETAIL = 5


# ---------------------------------------------------------------------------
# 运行时辅助
# ---------------------------------------------------------------------------
_TORCH: Any | None = None
_TORCH_CHECKED = False


def _get_torch() -> Any | None:
    global _TORCH, _TORCH_CHECKED
    if not _TORCH_CHECKED:
        try:
            import torch

            _TORCH = torch
        except Exception:  # noqa: BLE001
            _TORCH = None
        _TORCH_CHECKED = True
    return _TORCH


def _cuda_available() -> bool:
    torch = _get_torch()
    try:
        return bool(torch is not None and torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


def _cuda_sync() -> None:
    if _cuda_available():
        _get_torch().cuda.synchronize()


def _timed_call(func: Any) -> tuple[Any, float]:
    """在 GPU 同步边界内计时，返回 (结果, 毫秒)。"""
    _cuda_sync()
    started = time.perf_counter()
    result = func()
    _cuda_sync()
    return result, (time.perf_counter() - started) * 1000.0


class _MemoryMonitor:
    """后台采样进程 RSS，记录阶段内峰值。"""

    def __init__(self, interval_s: float = 0.02) -> None:
        self.interval_s = interval_s
        self._process = psutil.Process(os.getpid())
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_bytes = 0
        self.baseline_bytes = 0

    def _sample(self) -> int:
        try:
            return int(self._process.memory_info().rss)
        except Exception:  # noqa: BLE001
            return 0

    def start(self) -> None:
        self.baseline_bytes = self._sample()
        self.peak_bytes = self.baseline_bytes
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="eval-memory-monitor", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            rss = self._sample()
            if rss > self.peak_bytes:
                self.peak_bytes = rss

    def stop(self) -> dict[str, float]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.peak_bytes = max(self.peak_bytes, self._sample())
        return {
            "baseline_rss_mb": round(self.baseline_bytes / (1024 * 1024), 2),
            "peak_rss_mb": round(self.peak_bytes / (1024 * 1024), 2),
        }


class _NullReranker:
    """--skip-rerank 时的占位对象，避免实例化真实 Reranker 配置。"""

    name = "disabled"

    def rerank(
        self,
        query: str,
        documents: list[RetrievedDocument],
        top_k: int | None = None,
    ) -> list[RetrievedDocument]:
        return list(documents)[: top_k if top_k is not None else len(documents)]


def _snippet(text: str, limit: int = SNIPPET_LENGTH) -> str:
    clean = " ".join((text or "").split())
    return clean if len(clean) <= limit else clean[: limit - 1] + "…"


def _safe_version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except Exception:  # noqa: BLE001
        return None


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def collect_environment() -> dict[str, Any]:
    torch = _get_torch()
    gpu: dict[str, Any] = {"available": False}
    if torch is not None:
        try:
            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                gpu = {
                    "available": True,
                    "device": torch.cuda.get_device_name(0),
                    "total_vram_mb": round(props.total_memory / (1024 * 1024), 1),
                    "torch_cuda_version": torch.version.cuda,
                }
        except Exception:  # noqa: BLE001
            gpu = {"available": False}
    memory = psutil.virtual_memory()
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_model": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "total_ram_gb": round(memory.total / (1024**3), 2),
        "gpu": gpu,
        "packages": {
            "torch": getattr(torch, "__version__", None) if torch is not None else None,
            "chromadb": _safe_version("chromadb"),
            "FlagEmbedding": _safe_version("FlagEmbedding"),
            "transformers": _safe_version("transformers"),
            "jieba": _safe_version("jieba"),
            "numpy": _safe_version("numpy"),
            "datasets": _safe_version("datasets"),
            "pyarrow": _safe_version("pyarrow"),
        },
    }


def _build_reranker(cfg: Settings) -> Reranker:
    return Reranker(
        model_name=cfg.reranker_model,
        device=cfg.reranker_device,
        batch_size=cfg.reranker_batch_size,
        max_length=cfg.reranker_max_length,
        use_fp16=cfg.reranker_use_fp16,
        cache_dir=cfg.reranker_cache_dir or None,
    )


def _serialize_results(
    documents: list[RetrievedDocument],
    relevant: dict[str, int],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for rank, doc in enumerate(documents[:TOP_RESULTS_IN_DETAIL], start=1):
        rows.append(
            {
                "rank": rank,
                "id": str(doc.id),
                "snippet": _snippet(doc.content),
                "is_relevant": str(doc.id) in relevant,
                "dense_score": doc.dense_score,
                "bm25_score": doc.bm25_score,
                "rrf_score": doc.rrf_score,
                "rerank_score": (
                    round(float(doc.rerank_score), 4) if doc.rerank_score is not None else None
                ),
                "sources": list(doc.sources),
            }
        )
    return rows


def _score_pair_distribution(
    observations: list[tuple[bool, float]],
) -> dict[str, Any]:
    positives = [score for is_relevant, score in observations if is_relevant]
    negatives = [score for is_relevant, score in observations if not is_relevant]
    return {
        "positive": summarize_values(positives),
        "negative": summarize_values(negatives),
        "threshold_analysis": threshold_analysis(positives, negatives),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="TalkLive RAG 检索与精排消融评测（独立临时 Chroma，不触碰业务数据）"
    )
    parser.add_argument(
        "--dataset",
        default="duretrieval",
        choices=["duretrieval", "business"],
        help="评测数据集：duretrieval（公开基准抽样）或 business（本地中文业务模板）",
    )
    parser.add_argument("--max-docs", type=int, default=1000, help="抽样文档数上限（默认 1000）")
    parser.add_argument("--max-queries", type=int, default=150, help="抽样查询数上限（默认 150）")
    parser.add_argument(
        "--top-k",
        type=int,
        default=20,
        help="Dense/BM25/RRF 候选数及 Reranker 返回上限（默认 20）",
    )
    parser.add_argument("--skip-rerank", action="store_true", help="跳过 Reranker 加载与第 4 组消融")
    parser.add_argument("--seed", type=int, default=42, help="数据集抽样随机种子（默认 42）")
    parser.add_argument(
        "--business-data-dir",
        default="",
        help="本地业务模板 JSONL 所在目录（默认 backend/eval/data）",
    )
    parser.add_argument(
        "--output-dir",
        default="",
        help="输出目录（默认 backend/eval/results/<dataset>-<max-docs>d-<max-queries>q）",
    )
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.max_docs < 1 or args.max_queries < 1:
        parser.error("--max-docs 与 --max-queries 必须 >= 1")
    if args.top_k < 1:
        parser.error("--top-k 必须 >= 1")
    return args


def resolve_output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir:
        return Path(args.output_dir).expanduser().resolve()
    return (EVAL_DIR / "results" / f"{args.dataset}-{args.max_docs}d-{args.max_queries}q").resolve()


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def run_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    from eval import reporting  # 延迟导入，避免指标单测加载重依赖

    run_started = time.perf_counter()
    output_dir = resolve_output_dir(args)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("加载数据集 dataset=%s max_docs=%d max_queries=%d seed=%d", args.dataset, args.max_docs, args.max_queries, args.seed)
    load_started = time.perf_counter()
    dataset: EvalDataset = load_dataset(
        args.dataset,
        max_docs=args.max_docs,
        max_queries=args.max_queries,
        seed=args.seed,
        data_dir=Path(args.business_data_dir).expanduser() if args.business_data_dir else None,
    )
    dataset_load_s = time.perf_counter() - load_started
    logger.info(
        "数据集就绪：documents=%d queries=%d (answerable=%d, no_answer=%d)，加载 %.2fs",
        len(dataset.documents),
        len(dataset.queries),
        len(dataset.answerable_queries),
        len(dataset.queries) - len(dataset.answerable_queries),
        dataset_load_s,
    )

    cfg = replace(
        get_settings(),
        dense_top_k=args.top_k,
        bm25_top_k=args.top_k,
        fusion_top_k=args.top_k,
        rerank_top_k=args.top_k,
        reranker_enabled=not args.skip_rerank,
    )
    embedder: Embedder = create_embedder(cfg)
    reranker: Reranker | None = None if args.skip_rerank else _build_reranker(cfg)
    logger.info(
        "Embedding 后端：%s（dim=%d, device=%s, batch_size=%s）",
        embedder.name,
        embedder.dim,
        getattr(embedder, "device", "n/a"),
        getattr(embedder, "batch_size", "n/a"),
    )
    if reranker is not None:
        logger.info(
            "Reranker：%s（device=%s, batch_size=%d, max_length=%d, fp16=%s）",
            reranker.model_name,
            reranker.device,
            reranker.batch_size,
            reranker.max_length,
            reranker.use_fp16,
        )

    temp_dir = tempfile.mkdtemp(prefix="talklive-rag-eval-")
    collection_name = f"rag_eval_{uuid.uuid4().hex[:12]}"
    store = VectorStore(
        persist_dir=temp_dir,
        collection_name=collection_name,
        distance=cfg.chroma_distance,
    )
    monitor = _MemoryMonitor()
    torch = _get_torch()
    cuda_used = _cuda_available()
    if cuda_used:
        torch.cuda.reset_peak_memory_stats()

    try:
        monitor.start()

        # ---- 0. 模型/分词库预热（不计入建库吞吐与查询延迟） ----
        embed_warmup_started = time.perf_counter()
        embedder.embed_documents(["预热文本"])
        embedder.embed_query("预热查询")
        _cuda_sync()
        embedding_warmup_s = time.perf_counter() - embed_warmup_started
        jieba_warmup_started = time.perf_counter()
        tokenize("预热分词")
        jieba_warmup_s = time.perf_counter() - jieba_warmup_started
        logger.info(
            "Embedding 预热 %.2fs，jieba 预热 %.2fs",
            embedding_warmup_s,
            jieba_warmup_s,
        )

        # ---- 1. 索引构建 ----
        texts = [doc.text for doc in dataset.documents]
        _cuda_sync()
        embed_started = time.perf_counter()
        vectors = embedder.embed_documents(texts)
        _cuda_sync()
        embedding_s = time.perf_counter() - embed_started
        embedding_chunks_per_s = len(texts) / embedding_s if embedding_s > 0 else None

        records: list[VectorRecord] = []
        for idx, (doc, vector) in enumerate(zip(dataset.documents, vectors)):
            metadata: dict[str, Any] = {
                "document_id": idx,
                "source": dataset.name,
            }
            title = str(doc.metadata.get("title", "")).strip()
            if title:
                metadata["title"] = title
            records.append(
                VectorRecord(
                    id=doc.id,
                    document_id=idx,
                    vector=vector,
                    content=doc.text,
                    metadata=metadata,
                )
            )

        chroma_started = time.perf_counter()
        write_batches = 0
        for start in range(0, len(records), CHROMA_UPSERT_BATCH_SIZE):
            store.upsert(records[start : start + CHROMA_UPSERT_BATCH_SIZE])
            write_batches += 1
        chroma_write_s = time.perf_counter() - chroma_started
        chroma_chunks_per_s = len(records) / chroma_write_s if chroma_write_s > 0 else None
        logger.info(
            "索引写入完成：embedding %.2fs（%.1f chunks/s），Chroma %.2fs（%d 批）",
            embedding_s,
            embedding_chunks_per_s or 0.0,
            chroma_write_s,
            write_batches,
        )

        bm25_list_started = time.perf_counter()
        store_documents = store.list_documents()
        bm25_list_s = time.perf_counter() - bm25_list_started
        bm25 = BM25Index()
        bm25_build_started = time.perf_counter()
        bm25.build(store_documents)
        bm25_build_s = time.perf_counter() - bm25_build_started
        bm25_total_s = bm25_list_s + bm25_build_s
        logger.info(
            "BM25 索引构建：list_documents %.2fs + build %.2fs（%d docs）",
            bm25_list_s,
            bm25_build_s,
            len(bm25),
        )

        retriever = HybridRetriever(
            embedder=embedder,
            store=store,
            bm25=bm25,
            reranker=reranker if reranker is not None else _NullReranker(),
            settings=cfg,
        )
        # 已显式构建并计时 BM25，标记版本避免首次查询重复构建
        retriever._bm25_version = store.version  # noqa: SLF001

        # ---- 2. 预热（不计入查询延迟） ----
        warmup_started = time.perf_counter()
        warm_query = "服务时间、退款政策与部署要求"
        warm_vec = embedder.embed_query(warm_query)
        warm_dense = store.query(warm_vec, top_k=min(5, args.top_k), min_score=cfg.min_score)
        _ = bm25.search(warm_query, top_k=min(5, args.top_k))
        warm_fused = rrf_fuse(warm_dense, [], k=cfg.rrf_k, top_k=min(5, args.top_k))
        if reranker is not None:
            warm_docs = warm_fused or [
                RetrievedDocument(id="__warmup__", content="预热文档：加载重排模型。", metadata={})
            ]
            reranker.rerank(warm_query, warm_docs, top_k=1)
        _cuda_sync()
        warmup_s = time.perf_counter() - warmup_started
        logger.info("预热完成（模型加载与首轮推理计入 warmup）：%.2fs", warmup_s)

        # ---- 3. 逐查询消融与分阶段计时 ----
        cutoffs = metric_cutoffs(args.top_k)
        rankings: dict[str, dict[str, list[str]]] = {
            "dense": {},
            "bm25": {},
            "hybrid_rrf": {},
        }
        if reranker is not None:
            rankings["hybrid_rrf_rerank"] = {}

        stage_samples: dict[str, list[float]] = {
            "query_embedding": [],
            "dense_query": [],
            "bm25_query": [],
            "rrf_fusion": [],
        }
        if reranker is not None:
            stage_samples["reranker"] = []
        e2e_samples: dict[str, list[float]] = {
            "dense_e2e": [],
            "bm25_e2e": [],
            "hybrid_rrf_e2e": [],
        }
        if reranker is not None:
            e2e_samples["hybrid_rrf_rerank_e2e"] = []

        dense_observations: list[tuple[bool, float]] = []
        rerank_observations: list[tuple[bool, float]] = []
        top1_records: dict[str, dict[str, Any]] = {}
        per_query_records: list[dict[str, Any]] = []
        total_queries = len(dataset.queries)

        for index, query in enumerate(dataset.queries, start=1):
            query_vec, embed_ms = _timed_call(lambda: embedder.embed_query(query.text))
            dense_docs, dense_ms = _timed_call(
                lambda: store.query(
                    query_vec,
                    top_k=args.top_k,
                    min_score=cfg.min_score,
                )
            )
            bm25_docs, bm25_ms = _timed_call(
                lambda: bm25.search(query.text, top_k=args.top_k)
            )
            fused, rrf_ms = _timed_call(
                lambda: rrf_fuse(dense_docs, bm25_docs, k=cfg.rrf_k, top_k=args.top_k)
            )
            rerank_ms: float | None = None
            reranked_docs: list[RetrievedDocument] = []
            if reranker is not None:
                reranked_docs, rerank_ms = _timed_call(
                    lambda: reranker.rerank(query.text, fused, top_k=args.top_k)
                )

            dense_e2e = embed_ms + dense_ms
            bm25_e2e = bm25_ms
            hybrid_rrf_e2e = embed_ms + dense_ms + bm25_ms + rrf_ms
            hybrid_rerank_e2e = hybrid_rrf_e2e + (rerank_ms or 0.0)

            stage_samples["query_embedding"].append(embed_ms)
            stage_samples["dense_query"].append(dense_ms)
            stage_samples["bm25_query"].append(bm25_ms)
            stage_samples["rrf_fusion"].append(rrf_ms)
            e2e_samples["dense_e2e"].append(dense_e2e)
            e2e_samples["bm25_e2e"].append(bm25_e2e)
            e2e_samples["hybrid_rrf_e2e"].append(hybrid_rrf_e2e)
            if rerank_ms is not None:
                stage_samples["reranker"].append(rerank_ms)
                e2e_samples["hybrid_rrf_rerank_e2e"].append(hybrid_rerank_e2e)

            rankings["dense"][query.id] = [str(doc.id) for doc in dense_docs[: args.top_k]]
            rankings["bm25"][query.id] = [str(doc.id) for doc in bm25_docs[: args.top_k]]
            rankings["hybrid_rrf"][query.id] = [str(doc.id) for doc in fused[: args.top_k]]
            if reranker is not None:
                rankings["hybrid_rrf_rerank"][query.id] = [
                    str(doc.id) for doc in reranked_docs[: args.top_k]
                ]

            for doc in dense_docs:
                if doc.dense_score is not None:
                    dense_observations.append(
                        (str(doc.id) in query.relevant, float(doc.dense_score))
                    )
            if reranker is not None:
                for doc in reranked_docs:
                    if doc.rerank_score is not None:
                        rerank_observations.append(
                            (str(doc.id) in query.relevant, float(doc.rerank_score))
                        )

            top1_records[query.id] = {
                "answerable": bool(query.relevant),
                "dense_score": (
                    float(dense_docs[0].dense_score)
                    if dense_docs and dense_docs[0].dense_score is not None
                    else None
                ),
                "rerank_score": (
                    float(reranked_docs[0].rerank_score)
                    if reranked_docs and reranked_docs[0].rerank_score is not None
                    else None
                ),
                "dense_true_rank1": bool(
                    dense_docs and str(dense_docs[0].id) in query.relevant
                ),
                "rerank_true_rank1": bool(
                    reranked_docs and str(reranked_docs[0].id) in query.relevant
                )
                if reranker is not None
                else None,
            }

            latency_record: dict[str, Any] = {
                "query_embedding_ms": round(embed_ms, 3),
                "dense_query_ms": round(dense_ms, 3),
                "bm25_query_ms": round(bm25_ms, 3),
                "rrf_fusion_ms": round(rrf_ms, 3),
                "dense_e2e_ms": round(dense_e2e, 3),
                "bm25_e2e_ms": round(bm25_e2e, 3),
                "hybrid_rrf_e2e_ms": round(hybrid_rrf_e2e, 3),
            }
            if rerank_ms is not None:
                latency_record["reranker_ms"] = round(rerank_ms, 3)
                latency_record["hybrid_rrf_rerank_e2e_ms"] = round(hybrid_rerank_e2e, 3)

            methods_detail: dict[str, Any] = {
                "dense": {
                    "ranked_ids": rankings["dense"][query.id],
                    "top_results": _serialize_results(dense_docs, query.relevant),
                },
                "bm25": {
                    "ranked_ids": rankings["bm25"][query.id],
                    "top_results": _serialize_results(bm25_docs, query.relevant),
                },
                "hybrid_rrf": {
                    "ranked_ids": rankings["hybrid_rrf"][query.id],
                    "top_results": _serialize_results(fused, query.relevant),
                },
            }
            if reranker is not None:
                methods_detail["hybrid_rrf_rerank"] = {
                    "ranked_ids": rankings["hybrid_rrf_rerank"][query.id],
                    "top_results": _serialize_results(reranked_docs, query.relevant),
                }

            per_query_records.append(
                {
                    "query_id": query.id,
                    "query": query.text,
                    "category": query.category,
                    "no_answer": not bool(query.relevant),
                    "relevant_doc_ids": sorted(query.relevant),
                    "relevant_docs": [
                        {
                            "id": doc_id,
                            "snippet": _snippet(
                                next(
                                    (
                                        document.text
                                        for document in dataset.documents
                                        if document.id == doc_id
                                    ),
                                    "",
                                ),
                                120,
                            ),
                        }
                        for doc_id in sorted(query.relevant)
                    ],
                    "latency_ms": latency_record,
                    "methods": methods_detail,
                }
            )

            if index % 25 == 0 or index == total_queries:
                logger.info("评测进度：%d/%d queries", index, total_queries)

        # ---- 4. 汇总 ----
        memory = monitor.stop()
        memory["process_peak_rss_mb"] = round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2
        )
        memory["current_rss_mb"] = round(
            psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2
        )
        gpu_memory: dict[str, Any] = {"available": False}
        if cuda_used:
            torch.cuda.synchronize()
            props = torch.cuda.get_device_properties(0)
            gpu_memory = {
                "available": True,
                "device": torch.cuda.get_device_name(0),
                "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2),
                "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / (1024 * 1024), 2),
                "total_vram_mb": round(props.total_memory / (1024 * 1024), 1),
            }
        memory["gpu"] = gpu_memory

        embedder_model = getattr(embedder, "model_name", embedder.name)
        method_descriptions = {
            "dense": f"Dense（{embedder.name} + Chroma，Top {args.top_k}）",
            "bm25": f"BM25（jieba 中文分词，Top {args.top_k}）",
            "hybrid_rrf": f"Hybrid Dense+BM25 → RRF（k={cfg.rrf_k}，Top {args.top_k}）",
        }
        if reranker is not None:
            method_descriptions["hybrid_rrf_rerank"] = (
                f"Hybrid + RRF + Reranker（{reranker.model_name}，Top {args.top_k}）"
            )

        metric_results = {
            method: {
                "description": method_descriptions[method],
                "metrics": evaluate_rankings(rankings[method], dataset.queries, cutoffs),
            }
            for method in rankings
        }

        latency_summary = {
            "per_query_ms": {
                stage: latency_stats(samples) for stage, samples in stage_samples.items()
            },
            "end_to_end_ms": {
                pipeline: latency_stats(samples) for pipeline, samples in e2e_samples.items()
            },
        }

        score_distributions: dict[str, Any] = {
            "dense": _score_pair_distribution(dense_observations),
            "rerank": (
                _score_pair_distribution(rerank_observations)
                if reranker is not None and rerank_observations
                else None
            ),
        }

        top1_groups: dict[str, dict[str, list[float]]] = {
            "answerable": {"dense_score": [], "rerank_score": []},
            "no_answer": {"dense_score": [], "rerank_score": []},
        }
        for record in top1_records.values():
            group = "answerable" if record["answerable"] else "no_answer"
            for field in ("dense_score", "rerank_score"):
                value = record.get(field)
                if value is not None:
                    top1_groups[group][field].append(float(value))
        query_top1: dict[str, Any] = {}
        for group, fields in top1_groups.items():
            query_top1[group] = {
                "n_queries": len(
                    [r for r in top1_records.values() if r["answerable"] == (group == "answerable")]
                ),
                "dense_score": summarize_values(fields["dense_score"]),
                "rerank_score": summarize_values(fields["rerank_score"]),
            }
        query_top1["threshold_analysis"] = {
            "dense": threshold_analysis(
                top1_groups["answerable"]["dense_score"],
                top1_groups["no_answer"]["dense_score"],
            ),
            "rerank": threshold_analysis(
                top1_groups["answerable"]["rerank_score"],
                top1_groups["no_answer"]["rerank_score"],
            ),
        }

        score_distributions["query_top1"] = query_top1

        indexing = {
            "documents": len(dataset.documents),
            "chunks": len(dataset.documents),
            "embedding": {
                "model": embedder_model,
                "backend": embedder.name,
                "device": getattr(embedder, "device", "n/a"),
                "batch_size": getattr(embedder, "batch_size", None),
                "total_s": round(embedding_s, 4),
                "chunks_per_s": round(embedding_chunks_per_s, 2) if embedding_chunks_per_s else None,
                "vector_dim": int(vectors.shape[1]) if len(vectors) else 0,
            },
            "chroma_write": {
                "total_s": round(chroma_write_s, 4),
                "write_batch_size": CHROMA_UPSERT_BATCH_SIZE,
                "batches": write_batches,
                "chunks_per_s": round(chroma_chunks_per_s, 2) if chroma_chunks_per_s else None,
                "collection": collection_name,
                "distance": cfg.chroma_distance,
            },
            "bm25": {
                "list_documents_s": round(bm25_list_s, 4),
                "build_s": round(bm25_build_s, 4),
                "total_s": round(bm25_total_s, 4),
                "documents": len(bm25),
            },
            "total_index_s": round(embedding_s + chroma_write_s + bm25_total_s, 4),
        }

        notes = [
            "rerank_score 为 BGE-Reranker-v2-m3 原始相关性分值（logit），仅用于排序，不是概率或可信度百分比。",
            "Dense/RRF/端到端延迟为逐阶段同步计时；查询向量在各消融组间复用。",
            "无答案查询不计入 Recall/NDCG 等检索指标平均值，单独用于分数分布与阈值观察。",
            "Chroma 使用独立临时持久化目录，评测结束后自动删除，不接触业务向量库。",
            "负样本包含所有未被 qrels 标注为相关的候选（含无答案查询的召回结果）。",
        ]
        if args.skip_rerank:
            notes.append("已指定 --skip-rerank，未运行 Reranker 第 4 组消融。")
        elif reranker is not None and not rerank_observations:
            notes.append("警告：Reranker 未返回有效分值，可能发生模型降级，请查看日志。")
        meta_unique_positive = dataset.meta.get("unique_positive_docs")
        if meta_unique_positive and len(dataset.documents):
            positive_ratio = float(meta_unique_positive) / len(dataset.documents)
            if positive_ratio > 0.5:
                notes.append(
                    f"抽样语料中唯一相关文档占比 {positive_ratio:.1%}（{meta_unique_positive}/{len(dataset.documents)}），"
                    "正样本比例偏高可能使 Recall 偏饱和；建议增大 --max-docs 增加干扰文档后复核。"
                )

        summary: dict[str, Any] = {
            "schema_version": 1,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "environment": collect_environment(),
            "config": {
                "dataset": dataset.name,
                "max_docs": args.max_docs,
                "max_queries": args.max_queries,
                "top_k": args.top_k,
                "metric_cutoffs": list(cutoffs),
                "skip_rerank": bool(args.skip_rerank),
                "seed": args.seed,
                "output_dir": str(output_dir),
                "retrieval_settings": {
                    "dense_top_k": cfg.dense_top_k,
                    "bm25_top_k": cfg.bm25_top_k,
                    "fusion_top_k": cfg.fusion_top_k,
                    "rerank_top_k": cfg.rerank_top_k,
                    "rrf_k": cfg.rrf_k,
                    "min_score": cfg.min_score,
                    "reranker_enabled": cfg.reranker_enabled,
                    "embedding_provider": cfg.embedding_provider,
                    "embedding_model": embedder_model,
                    "embedding_device": getattr(embedder, "device", "n/a"),
                    "embedding_batch_size": getattr(embedder, "batch_size", None),
                    "reranker_model": cfg.reranker_model if reranker is not None else None,
                    "reranker_device": reranker.device if reranker is not None else None,
                    "reranker_batch_size": reranker.batch_size if reranker is not None else None,
                    "reranker_max_length": reranker.max_length if reranker is not None else None,
                    "chroma_distance": cfg.chroma_distance,
                },
            },
            "dataset": {
                "name": dataset.name,
                "documents": len(dataset.documents),
                "queries": len(dataset.queries),
                "answerable_queries": len(dataset.answerable_queries),
                "no_answer_queries": len(dataset.queries) - len(dataset.answerable_queries),
                "meta": dataset.meta,
            },
            "indexing": indexing,
            "runtime": {
                "dataset_load_s": round(dataset_load_s, 3),
                "embedding_warmup_s": round(embedding_warmup_s, 3),
                "jieba_warmup_s": round(jieba_warmup_s, 3),
                "warmup_s": round(warmup_s, 3),
                "eval_wall_s": round(time.perf_counter() - run_started, 3),
            },
            "retrieval_metrics": {
                "metric_cutoffs": list(cutoffs),
                "methods": metric_results,
            },
            "latency": latency_summary,
            "memory": memory,
            "score_distributions": score_distributions,
            "notes": notes,
        }

        reporting.write_evaluation_outputs(
            output_dir=output_dir,
            summary=summary,
            per_query_records=per_query_records,
        )
        logger.info("评测结果已写入：%s", output_dir)
        return summary
    finally:
        try:
            reset_chroma_clients()
        except Exception:  # noqa: BLE001
            pass
        shutil.rmtree(temp_dir, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    for noisy in (
        "chromadb",
        "chromadb.telemetry",
        "httpx",
        "httpcore",
        "urllib3",
        "huggingface_hub",
        "sentence_transformers",
    ):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    args = parse_args(argv)
    summary = run_evaluation(args)
    metrics = summary["retrieval_metrics"]["methods"]
    print("\n=== RAG 检索消融评测结果 ===")
    for method, payload in metrics.items():
        m = payload["metrics"]
        print(
            f"{method:18s} R@3={m.get('recall@3')} R@5={m.get('recall@5')} "
            f"R@10={m.get('recall@10')} R@20={m.get('recall@20')} "
            f"MRR@10={m.get('mrr@10')} NDCG@10={m.get('ndcg@10')}"
        )
    print(f"输出目录：{summary['config']['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
