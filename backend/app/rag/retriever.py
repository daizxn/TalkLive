"""混合检索：Dense（Chroma + BGE-M3）+ BM25 + RRF 融合 + Reranker 精排。

两阶段检索链路：
    query
      ├── Dense Retrieval (Chroma, dense_top_k)  -- 可选余弦相似度阈值过滤
      └── BM25 Retrieval (jieba/正则分词, bm25_top_k)
                     │
                     ▼
             RRF 倒数排名融合：score = Σ 1 / (rrf_k + rank)，截断 fusion_top_k
                     │
                     ▼
             Reranker 精排（BGE-Reranker-v2-m3），输出 rerank_top_k 条

口径说明：
- Chroma 距离度量默认 ``cosine``，``distance = 1 - cosine_similarity``，因此
  ``dense_score = 1 - distance``；可选阈值 ``RETRIEVAL_MIN_SCORE`` 在 **Dense 召回排序之后、
  RRF 融合之前** 生效，仅过滤 ``dense_score < threshold`` 的 Dense 候选。
- BM25 分值与 Reranker 分值为不同尺度的原始相关分，不参与上述余弦阈值过滤；
  RRF 只使用排名，避免跨算法直接比较原始分数。
- BM25 索引进程内缓存：首次检索时从 Chroma 懒构建；VectorStore 的 ``version`` 在
  写入/删除/清空/同步后递增，Retriever 发现版本变化会自动从 Chroma 重建 BM25 索引。
"""

from __future__ import annotations

import logging
import math
import re
import threading
import time
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import replace
from functools import lru_cache
from typing import Any

from ..config import Settings, get_settings
from .embeddings import Embedder, get_embedder
from .reranker import Reranker, get_reranker
from .schemas import RetrievedDocument
from .vector_store import VectorStore, normalize_where, vector_store

logger = logging.getLogger(__name__)

# 英文 / 数字 / 型号编号：保留整体（如 X100-Pro、RMA-2024-001、16G）
_LATIN_CODE_RE = re.compile(r"[a-z0-9]+(?:[-_./][a-z0-9]+)*")
_CJK_RUN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")
_TOKEN_CHAR_RE = re.compile(r"[\w\u3400-\u4dbf\u4e00-\u9fff]")
_CODE_SEP_RE = re.compile(r"[-_./]+")

_JIEBA_LOCK = threading.Lock()
_JIEBA: Any | None = None
_JIEBA_TRIED = False


def _get_jieba() -> Any | None:
    """延迟加载 jieba；未安装时返回 None，回退正则 + 中日韩字/二元切分。"""
    global _JIEBA, _JIEBA_TRIED
    if _JIEBA_TRIED:
        return _JIEBA
    with _JIEBA_LOCK:
        if not _JIEBA_TRIED:
            try:
                import jieba

                jieba.setLogLevel(logging.WARNING)
                _JIEBA = jieba
            except Exception as exc:  # noqa: BLE001
                logger.warning("jieba 不可用（%s），BM25 使用正则 + 字/二元回退分词", exc)
                _JIEBA = None
            _JIEBA_TRIED = True
    return _JIEBA


def _latin_tokens(chunk: str) -> list[str]:
    tokens: list[str] = []
    for match in _LATIN_CODE_RE.finditer(chunk):
        token = match.group(0).strip("._/")
        if not token:
            continue
        tokens.append(token)
        # 型号编号同时保留分段，便于部分匹配（如 X100-Pro -> x100-pro / x100 / pro）
        if _CODE_SEP_RE.search(token):
            tokens.extend(part for part in _CODE_SEP_RE.split(token) if part)
    return tokens


def _cjk_tokens(run: str) -> list[str]:
    jieba = _get_jieba()
    if jieba is not None:
        tokens: list[str] = []
        for raw in jieba.cut(run):
            token = raw.strip()
            if token and _TOKEN_CHAR_RE.search(token):
                tokens.append(token)
        return tokens
    # 回退：单字 + 二元组
    tokens = list(run)
    tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
    return tokens


def tokenize(text: str) -> list[str]:
    """中英文混合分词：jieba 处理中文词，正则保留英文/数字/型号编号。"""
    if not text:
        return []
    normalized = unicodedata.normalize("NFKC", str(text)).lower()
    tokens: list[str] = []
    pos = 0
    for match in _CJK_RUN_RE.finditer(normalized):
        tokens.extend(_latin_tokens(normalized[pos : match.start()]))
        tokens.extend(_cjk_tokens(match.group(0)))
        pos = match.end()
    tokens.extend(_latin_tokens(normalized[pos:]))
    return [token for token in tokens if token and _TOKEN_CHAR_RE.search(token)]


# ---------------------------------------------------------------------------
# metadata 过滤：与 Chroma where 语法兼容的本地匹配（供 BM25 使用）
# ---------------------------------------------------------------------------
def _match_operator(value: Any, operator: str, target: Any) -> bool:
    try:
        if operator == "$eq":
            return value == target
        if operator == "$ne":
            return value != target
        if operator == "$in":
            return isinstance(target, (list, tuple, set)) and value in target
        if operator == "$nin":
            return isinstance(target, (list, tuple, set)) and value not in target
        if operator == "$gt":
            return value is not None and value > target
        if operator == "$gte":
            return value is not None and value >= target
        if operator == "$lt":
            return value is not None and value < target
        if operator == "$lte":
            return value is not None and value <= target
    except TypeError:
        return False
    logger.debug("BM25 metadata 过滤不支持操作符 %s，按不匹配处理", operator)
    return False


def match_where(metadata: dict[str, Any], where: dict[str, Any] | None) -> bool:
    """判断 metadata 是否满足 Chroma 风格的 where 条件（等值、$in/$and/$or 等）。"""
    if not where:
        return True
    if not isinstance(where, dict):
        return False
    for key, condition in where.items():
        if key == "$and":
            if not isinstance(condition, list) or not all(
                match_where(metadata, item) for item in condition
            ):
                return False
        elif key == "$or":
            if not isinstance(condition, list) or not any(
                match_where(metadata, item) for item in condition
            ):
                return False
        else:
            value = metadata.get(key)
            if isinstance(condition, dict):
                if not all(
                    _match_operator(value, op, target) for op, target in condition.items()
                ):
                    return False
            elif value != condition:
                return False
    return True


# ---------------------------------------------------------------------------
# BM25 关键词索引（增量支持 build / upsert / delete / clear / search）
# ---------------------------------------------------------------------------
class BM25Index:
    """Okapi BM25 倒排索引，支持增量更新与 metadata 过滤。"""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self._lock = threading.RLock()
        self._docs: dict[str, RetrievedDocument] = {}
        self._term_freqs: dict[str, Counter[str]] = {}
        self._doc_lens: dict[str, int] = {}
        self._df: Counter[str] = Counter()
        self._total_len = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._docs)

    def clear(self) -> None:
        with self._lock:
            self._docs.clear()
            self._term_freqs.clear()
            self._doc_lens.clear()
            self._df.clear()
            self._total_len = 0

    def _remove_stats(self, doc_id: str) -> None:
        tf = self._term_freqs.pop(doc_id, None)
        if tf is None:
            self._doc_lens.pop(doc_id, None)
            return
        self._total_len -= self._doc_lens.pop(doc_id, 0)
        for term in tf:
            self._df[term] -= 1
            if self._df[term] <= 0:
                del self._df[term]

    def _upsert_locked(self, documents: Iterable[RetrievedDocument]) -> int:
        count = 0
        for doc in documents:
            if not isinstance(doc, RetrievedDocument):
                logger.warning("BM25 忽略非 RetrievedDocument 记录：%r", type(doc).__name__)
                continue
            doc_id = str(doc.id).strip()
            if not doc_id:
                logger.warning("BM25 忽略无效/空 ID 的文档")
                continue
            if doc_id in self._docs:
                self._remove_stats(doc_id)
            clean = replace(
                doc,
                id=doc_id,
                dense_score=None,
                bm25_score=None,
                rrf_score=None,
                rerank_score=None,
                sources=(),
                distance=None,
            )
            tokens = tokenize(clean.content)
            tf = Counter(tokens)
            self._docs[doc_id] = clean
            self._term_freqs[doc_id] = tf
            self._doc_lens[doc_id] = len(tokens)
            self._total_len += len(tokens)
            for term in tf:
                self._df[term] += 1
            count += 1
        return count

    def build(self, documents: Iterable[RetrievedDocument]) -> None:
        items = list(documents)
        with self._lock:
            self.clear()
            self._upsert_locked(items)

    def upsert(self, documents: Iterable[RetrievedDocument]) -> int:
        with self._lock:
            return self._upsert_locked(documents)

    def delete(self, ids: int | str | Iterable[int | str] | None) -> int:
        if ids is None:
            return 0
        if isinstance(ids, (str, int)):
            raw_ids: list[Any] = [ids]
        else:
            try:
                raw_ids = list(ids)
            except TypeError:
                return 0
        normalized = [str(raw).strip() for raw in raw_ids if raw is not None]
        removed = 0
        with self._lock:
            for doc_id in dict.fromkeys(normalized):
                if not doc_id or doc_id not in self._docs:
                    continue
                self._remove_stats(doc_id)
                self._docs.pop(doc_id, None)
                removed += 1
        return removed

    def delete_where(self, where: dict[str, Any] | None) -> int:
        if not where or not isinstance(where, dict):
            return 0
        try:
            normalized = normalize_where(where)
        except Exception:  # noqa: BLE001
            return 0
        removed = 0
        with self._lock:
            ids = [
                doc_id
                for doc_id, doc in self._docs.items()
                if match_where(doc.metadata, normalized)
            ]
            for doc_id in ids:
                self._remove_stats(doc_id)
                self._docs.pop(doc_id, None)
                removed += 1
        return removed

    def search(
        self,
        query: str,
        top_k: int = 20,
        where: dict[str, Any] | None = None,
    ) -> list[RetrievedDocument]:
        query_text = (query or "").strip() if isinstance(query, str) else ""
        if not query_text:
            return []
        try:
            k = max(1, int(top_k))
        except (TypeError, ValueError):
            k = 20
        tokens = tokenize(query_text)
        if not tokens:
            return []
        normalized_where = normalize_where(where)

        with self._lock:
            n = len(self._docs)
            if n == 0 or self._total_len == 0:
                return []
            avgdl = self._total_len / n
            scores: dict[str, float] = {}
            for doc_id, tf in self._term_freqs.items():
                doc = self._docs[doc_id]
                if normalized_where is not None and not match_where(doc.metadata, normalized_where):
                    continue
                dl = self._doc_lens.get(doc_id, 0)
                if dl == 0:
                    continue
                score = 0.0
                for term in tokens:
                    freq = tf.get(term, 0)
                    if freq == 0:
                        continue
                    df = self._df.get(term, 0)
                    if df <= 0:
                        continue
                    idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
                    denom = freq + self.k1 * (1.0 - self.b + self.b * dl / avgdl)
                    score += idf * (freq * (self.k1 + 1.0)) / denom
                if score > 0:
                    scores[doc_id] = score

            ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]
            return [
                replace(
                    self._docs[doc_id],
                    bm25_score=round(float(score), 6),
                    sources=("bm25",),
                )
                for doc_id, score in ordered
            ]


# ---------------------------------------------------------------------------
# RRF 倒数排名融合
# ---------------------------------------------------------------------------
def rrf_fuse(
    dense_results: list[RetrievedDocument],
    bm25_results: list[RetrievedDocument],
    k: int = 60,
    top_k: int = 20,
) -> list[RetrievedDocument]:
    """Reciprocal Rank Fusion：score = Σ 1 / (k + rank)，按 id 去重合并来源。"""
    try:
        rrf_k = max(0, int(k))
    except (TypeError, ValueError):
        rrf_k = 60
    try:
        limit = max(0, int(top_k))
    except (TypeError, ValueError):
        limit = 20
    if limit == 0:
        return []

    merged: dict[str, dict[str, Any]] = {}
    for channel, results in (("dense", dense_results), ("bm25", bm25_results)):
        seen_in_channel: set[str] = set()
        rank = 0
        for doc in results:
            doc_id = str(doc.id)
            if doc_id in seen_in_channel:
                continue
            seen_in_channel.add(doc_id)
            rank += 1
            entry = merged.get(doc_id)
            if entry is None:
                entry = {
                    "doc": doc,
                    "rrf": 0.0,
                    "best_rank": rank,
                    "sources": [],
                    "dense_score": doc.dense_score if channel == "dense" else None,
                    "bm25_score": doc.bm25_score if channel == "bm25" else None,
                }
                merged[doc_id] = entry
            else:
                entry["best_rank"] = min(entry["best_rank"], rank)
                if channel == "dense":
                    entry["doc"] = doc
                    entry["dense_score"] = doc.dense_score
                elif not entry["doc"].content and doc.content:
                    entry["doc"] = doc
            if channel not in entry["sources"]:
                entry["sources"].append(channel)
            if channel == "bm25":
                entry["bm25_score"] = doc.bm25_score
            elif channel == "dense":
                entry["dense_score"] = doc.dense_score
            entry["rrf"] += 1.0 / (rrf_k + rank)

    ordered = sorted(
        merged.values(),
        key=lambda entry: (-entry["rrf"], entry["best_rank"], str(entry["doc"].id)),
    )[:limit]
    return [
        replace(
            entry["doc"],
            dense_score=entry["dense_score"],
            bm25_score=entry["bm25_score"],
            rrf_score=round(float(entry["rrf"]), 6),
            rerank_score=None,
            sources=tuple(entry["sources"]),
        )
        for entry in ordered
    ]


# ---------------------------------------------------------------------------
# 混合检索器
# ---------------------------------------------------------------------------
class HybridRetriever:
    def __init__(
        self,
        embedder: Embedder | None = None,
        store: VectorStore | None = None,
        bm25: BM25Index | None = None,
        reranker: Reranker | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedder = embedder or get_embedder()
        self.store = store or vector_store
        self.reranker = reranker if reranker is not None else get_reranker()
        self._bm25 = bm25
        self._bm25_version: Any = None
        self._bm25_lock = threading.Lock()

    def _ensure_bm25(self) -> BM25Index:
        """BM25 懒构建；Chroma 版本变化时自动重建保持同步。"""
        with self._bm25_lock:
            version = getattr(self.store, "version", None)
            needs_rebuild = self._bm25 is None or (
                version is not None and version != self._bm25_version
            )
            if needs_rebuild:
                documents = self.store.list_documents()
                index = BM25Index()
                index.build(documents)
                self._bm25 = index
                self._bm25_version = version
                logger.info(
                    "BM25 索引已构建/同步：%d 篇文档（store_version=%s）",
                    len(index),
                    version,
                )
            assert self._bm25 is not None
            return self._bm25

    def retrieve_dense(
        self,
        query: str,
        top_k: int | None = None,
        where: dict[str, Any] | None = None,
        min_score: float | None = None,
    ) -> list[RetrievedDocument]:
        query_text = (query or "").strip() if isinstance(query, str) else ""
        if not query_text:
            return []
        cfg = self.settings
        k = top_k if top_k is not None else cfg.dense_top_k
        threshold = cfg.min_score if min_score is None else min_score
        try:
            query_vector = self.embedder.embed_query(query_text)
            hits = self.store.query(
                query_vector,
                top_k=k,
                where=where,
                min_score=threshold,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Dense 召回失败，降级为空结果：%s", exc)
            return []
        return [
            replace(
                hit,
                sources=tuple(dict.fromkeys((*hit.sources, "dense"))),
            )
            for hit in hits
        ]

    def retrieve_bm25(
        self,
        query: str,
        top_k: int | None = None,
        where: dict[str, Any] | None = None,
    ) -> list[RetrievedDocument]:
        query_text = (query or "").strip() if isinstance(query, str) else ""
        if not query_text:
            return []
        cfg = self.settings
        k = top_k if top_k is not None else cfg.bm25_top_k
        try:
            index = self._ensure_bm25()
            return index.search(query_text, top_k=k, where=where)
        except Exception as exc:  # noqa: BLE001
            logger.warning("BM25 召回失败，降级为空结果：%s", exc)
            return []

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        where: dict[str, Any] | None = None,
        min_score: float | None = None,
        use_rerank: bool | None = None,
    ) -> list[RetrievedDocument]:
        """两阶段混合检索：Dense + BM25 → RRF → Reranker 精排。"""
        query_text = (query or "").strip() if isinstance(query, str) else ""
        if not query_text:
            logger.debug("混合检索跳过：空查询")
            return []

        cfg = self.settings
        try:
            final_k = max(1, int(top_k)) if top_k is not None else cfg.rerank_top_k
        except (TypeError, ValueError):
            final_k = cfg.rerank_top_k

        try:
            normalized_where = normalize_where(where)
        except Exception as exc:  # noqa: BLE001
            logger.warning("检索过滤条件无效，返回空结果：%s", exc)
            return []

        started = time.perf_counter()
        t0 = time.perf_counter()
        dense_results = self.retrieve_dense(
            query_text,
            top_k=cfg.dense_top_k,
            where=normalized_where,
            min_score=min_score,
        )
        dense_ms = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        bm25_results = self.retrieve_bm25(
            query_text,
            top_k=cfg.bm25_top_k,
            where=normalized_where,
        )
        bm25_ms = (time.perf_counter() - t1) * 1000

        t2 = time.perf_counter()
        fused = rrf_fuse(
            dense_results,
            bm25_results,
            k=cfg.rrf_k,
            top_k=cfg.fusion_top_k,
        )
        fusion_ms = (time.perf_counter() - t2) * 1000
        threshold = cfg.min_score if min_score is None else min_score
        logger.info(
            "混合检索 | query=%r dense=%d(%.1fms) bm25=%d(%.1fms) rrf=%d(%.1fms) min_score=%.2f",
            query_text[:80],
            len(dense_results),
            dense_ms,
            len(bm25_results),
            bm25_ms,
            len(fused),
            fusion_ms,
            threshold,
        )
        if not fused:
            logger.info("混合检索无候选结果（query=%r）", query_text[:80])
            return []

        rerank_enabled = cfg.reranker_enabled if use_rerank is None else bool(use_rerank)
        if not rerank_enabled or self.reranker is None:
            results = fused[:final_k]
            total_ms = (time.perf_counter() - started) * 1000
            logger.info(
                "混合检索完成（未启用 Reranker）| query=%r final=%d total=%.1fms",
                query_text[:80],
                len(results),
                total_ms,
            )
            return results

        t3 = time.perf_counter()
        try:
            results = self.reranker.rerank(query_text, fused, top_k=final_k)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Reranker 调用异常，降级返回 RRF 排序：%s", exc)
            results = fused[:final_k]
        rerank_ms = (time.perf_counter() - t3) * 1000
        total_ms = (time.perf_counter() - started) * 1000
        logger.info(
            "混合检索完成 | query=%r rerank=%d(%.1fms) final=%d total=%.1fms",
            query_text[:80],
            len(fused),
            rerank_ms,
            len(results),
            total_ms,
        )
        return results


# 兼容别名
Retriever = HybridRetriever


@lru_cache(maxsize=1)
def get_retriever() -> HybridRetriever:
    retriever = HybridRetriever()
    logger.info(
        "混合检索器已初始化：dense_top_k=%d bm25_top_k=%d fusion_top_k=%d rerank_top_k=%d rrf_k=%d reranker=%s",
        retriever.settings.dense_top_k,
        retriever.settings.bm25_top_k,
        retriever.settings.fusion_top_k,
        retriever.settings.rerank_top_k,
        retriever.settings.rrf_k,
        retriever.reranker.name,
    )
    return retriever
