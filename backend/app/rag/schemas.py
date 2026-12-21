"""RAG 检索统一数据结构：向量检索、BM25、RRF 融合与 Reranker 共享。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RetrievedDocument:
    """不可变检索结果对象。

    - ``dense_score``：向量检索余弦相似度（Chroma cosine: ``1 - distance``）
    - ``bm25_score``：BM25 原始相关性分值（仅用于排序比较，跨查询不可直接对比）
    - ``rrf_score``：RRF 融合分 ``sum(1 / (rrf_k + rank))``
    - ``rerank_score``：Reranker 原始相关性分值，**仅用于排序，不是概率/置信度**
    - ``sources``：召回来源标记，如 ``("dense", "bm25")``
    - ``distance``：Chroma 返回的原始距离（可选，保留用于排查与评估）
    """

    id: str
    content: str
    metadata: dict[str, Any]
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None  # 原始相关性分值，仅用于排序，非概率
    sources: tuple[str, ...] = ()  # 召回来源标记，如 ("dense", "bm25")
    distance: float | None = None

    # ---- 兼容属性（第二阶段 VectorHit / 调用方字段名） ----
    @property
    def document(self) -> str:
        return self.content

    @property
    def score(self) -> float:
        """展示/兼容用分值：优先 rerank → rrf → dense → bm25。"""
        for value in (self.rerank_score, self.rrf_score, self.dense_score, self.bm25_score):
            if value is not None:
                return float(value)
        return 0.0

    @property
    def document_id(self) -> int | None:
        try:
            return int(self.metadata.get("document_id"))
        except (TypeError, ValueError):
            return None

    @property
    def chunk_index(self) -> int | None:
        try:
            return int(self.metadata.get("chunk_index"))
        except (TypeError, ValueError):
            return None
