"""轻量向量索引：内存矩阵 + 余弦相似度，可由数据库重建。

框架默认使用 numpy 内存索引，适合万级分段的中小型知识库；
需要更大规模时可替换为 Chroma / FAISS / Milvus，保持 search/add/remove 接口即可。
"""

from __future__ import annotations

import threading
from collections.abc import Iterable

import numpy as np


class VectorStore:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._ids: list[int] = []
        self._doc_ids: list[int] = []
        self._matrix: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self._dim: int = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._ids)

    @property
    def dim(self) -> int:
        return self._dim

    def clear(self) -> None:
        with self._lock:
            self._ids = []
            self._doc_ids = []
            self._matrix = np.zeros((0, 0), dtype=np.float32)
            self._dim = 0

    def load(self, entries: Iterable[tuple[int, int, np.ndarray]]) -> None:
        """用 (chunk_id, document_id, vector) 全量重建索引。"""
        ids: list[int] = []
        doc_ids: list[int] = []
        vectors: list[np.ndarray] = []
        dim = 0
        for chunk_id, doc_id, vec in entries:
            vec = np.asarray(vec, dtype=np.float32).reshape(-1)
            if dim == 0:
                dim = int(vec.shape[0])
            if vec.shape[0] != dim:
                continue
            ids.append(int(chunk_id))
            doc_ids.append(int(doc_id))
            vectors.append(vec)
        with self._lock:
            self._ids = ids
            self._doc_ids = doc_ids
            self._dim = dim
            self._matrix = np.stack(vectors).astype(np.float32) if vectors else np.zeros((0, dim), dtype=np.float32)

    def add(self, entries: Iterable[tuple[int, int, np.ndarray]]) -> None:
        new_ids: list[int] = []
        new_doc_ids: list[int] = []
        new_vecs: list[np.ndarray] = []
        for chunk_id, doc_id, vec in entries:
            vec = np.asarray(vec, dtype=np.float32).reshape(-1)
            if self._dim == 0:
                self._dim = int(vec.shape[0])
            if vec.shape[0] != self._dim:
                raise ValueError(f"向量维度不匹配：期望 {self._dim}，实际 {vec.shape[0]}")
            new_ids.append(int(chunk_id))
            new_doc_ids.append(int(doc_id))
            new_vecs.append(vec)

        with self._lock:
            if not new_ids:
                return
            # 先移除同 id 旧向量，避免重复
            keep = [i for i, cid in enumerate(self._ids) if cid not in set(new_ids)]
            if len(keep) != len(self._ids):
                self._ids = [self._ids[i] for i in keep]
                self._doc_ids = [self._doc_ids[i] for i in keep]
                self._matrix = self._matrix[keep] if keep and self._dim else np.zeros((0, self._dim), dtype=np.float32)
            self._ids.extend(new_ids)
            self._doc_ids.extend(new_doc_ids)
            added = np.stack(new_vecs).astype(np.float32)
            if self._matrix.size == 0:
                self._matrix = added
            else:
                self._matrix = np.vstack([self._matrix, added])

    def remove_document(self, document_id: int) -> None:
        with self._lock:
            keep = [i for i, did in enumerate(self._doc_ids) if did != document_id]
            if len(keep) == len(self._doc_ids):
                return
            self._ids = [self._ids[i] for i in keep]
            self._doc_ids = [self._doc_ids[i] for i in keep]
            self._matrix = (
                self._matrix[keep]
                if keep and self._dim
                else np.zeros((0, self._dim), dtype=np.float32)
            )

    def remove_chunk(self, chunk_id: int) -> None:
        with self._lock:
            keep = [i for i, cid in enumerate(self._ids) if cid != chunk_id]
            if len(keep) == len(self._ids):
                return
            self._ids = [self._ids[i] for i in keep]
            self._doc_ids = [self._doc_ids[i] for i in keep]
            self._matrix = (
                self._matrix[keep]
                if keep and self._dim
                else np.zeros((0, self._dim), dtype=np.float32)
            )

    def search(
        self,
        query: np.ndarray,
        top_k: int = 5,
        min_score: float = 0.0,
        document_ids: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        """返回 [(chunk_id, score)]，按相似度降序。"""
        q = np.asarray(query, dtype=np.float32).reshape(-1)
        with self._lock:
            if not self._ids or self._dim == 0 or q.shape[0] != self._dim:
                return []
            scores = self._matrix @ q
            ids = list(self._ids)
            doc_ids = list(self._doc_ids)

        if document_ids is not None:
            mask = np.array([d in document_ids for d in doc_ids], dtype=bool)
            scores = np.where(mask, scores, -np.inf)

        k = max(1, min(int(top_k), len(ids)))
        if k < len(ids):
            top_idx = np.argpartition(-scores, k - 1)[:k]
        else:
            top_idx = np.arange(len(ids))
        top_idx = top_idx[np.argsort(-scores[top_idx])]

        results: list[tuple[int, float]] = []
        for idx in top_idx:
            score = float(scores[idx])
            if not np.isfinite(score):
                continue
            if score < min_score:
                continue
            results.append((ids[int(idx)], round(score, 4)))
        return results


# 全局单例：启动时由数据库重建
vector_store = VectorStore()
