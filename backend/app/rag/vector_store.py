"""Chroma 持久化向量存储。

封装 Chroma PersistentClient 与 Collection，提供：
- ``upsert`` / ``add``：批量写入或更新向量（稳定 ID：``str(chunk_id)``）
- ``query``：向量相似度检索，返回统一结构 ``RetrievedDocument``（文本、元数据、dense_score、distance）
- ``list_documents``：导出集合内全部文档，供 BM25 等派生索引构建/同步
- ``search``：兼容第一阶段的内存矩阵接口，返回 ``[(chunk_id, score)]``
- ``delete_ids`` / ``delete_by_metadata`` / ``remove_document`` / ``remove_chunk``：清理向量
- ``load``：全量替换；``sync``：按 SQLite 数据增量同步并清理陈旧向量

设计约定：
- 集合默认使用余弦距离 ``cosine``，Chroma 返回的 distance = 1 - cosine_similarity，
  因此统一相似度 score = 1 - distance（``l2`` 时用 1 / (1 + distance) 保持单调可比）。
- 客户端为进程级懒加载单例（按持久化目录缓存），集合句柄首次操作时创建。
- 元数据只保存 Chroma 支持的标量（str / int / float / bool），并自动补充 ``document_id``。
- 查询支持 ``where`` / ``where_document`` 过滤，为后续混合检索与重排预留扩展点。
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..config import get_settings
from .schemas import RetrievedDocument

logger = logging.getLogger(__name__)

_SUPPORTED_SPACES = {"cosine", "l2", "ip"}
_DELETE_BATCH_SIZE = 500


class VectorStoreError(RuntimeError):
    pass


@dataclass
class VectorRecord:
    """写入 Chroma 的向量记录：chunk id + 业务 metadata + 原文内容。"""

    id: int | str
    document_id: int
    vector: np.ndarray | Sequence[float]
    content: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


# 兼容别名：第二阶段调用方可能仍引用 VectorHit；现在统一返回 RetrievedDocument
VectorHit = RetrievedDocument


def normalize_where(where: dict[str, Any] | None) -> dict[str, Any] | None:
    """规范化 metadata 过滤条件：空条件返回 None，多字段等值条件转换为 $and。"""
    if not where:
        return None
    if not isinstance(where, dict):
        raise VectorStoreError("where 过滤条件必须为字典")
    if len(where) <= 1:
        return where
    # Chroma 1.x 顶层仅支持单个操作符；多字段等值过滤转换为 $and
    return {"$and": [{key: value} for key, value in where.items()]}


# ---------------------------------------------------------------------------
# Chroma 客户端单例（按持久化目录缓存，懒加载）
# ---------------------------------------------------------------------------
_CLIENT_CACHE: dict[str, Any] = {}
_CLIENT_LOCK = threading.Lock()


def _resolve_persist_dir(persist_dir: str) -> str:
    try:
        return str(Path(persist_dir).expanduser().resolve())
    except OSError:
        return str(Path(persist_dir).expanduser())


def _get_chroma_client(persist_dir: str) -> Any:
    key = _resolve_persist_dir(persist_dir)
    with _CLIENT_LOCK:
        cached = _CLIENT_CACHE.get(key)
        if cached is not None:
            return cached

        try:
            os.makedirs(key, exist_ok=True)
        except OSError as exc:
            logger.exception("创建 Chroma 持久化目录失败：%s", key)
            raise VectorStoreError(f"Chroma 持久化目录不可用（{key}）：{exc}") from exc

        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings

            client = chromadb.PersistentClient(
                path=key,
                settings=ChromaSettings(anonymized_telemetry=False, allow_reset=False),
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("初始化 Chroma 客户端失败：%s", key)
            raise VectorStoreError(
                f"Chroma 客户端初始化失败（{key}）：{exc}；请确认已安装 chromadb 且目录可写"
            ) from exc

        _CLIENT_CACHE[key] = client
        logger.info("Chroma 客户端已初始化：path=%s", key)
        return client


def reset_chroma_clients() -> None:
    """清空客户端缓存（测试/重连用），下次访问重新从持久化目录创建客户端。"""
    with _CLIENT_LOCK:
        _CLIENT_CACHE.clear()


def _sanitize_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    """只保留 Chroma 支持的标量 metadata，忽略 None 与嵌套结构。"""
    result: dict[str, Any] = {}
    for key, value in (metadata or {}).items():
        if value is None:
            continue
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, (str, bool, int, float)):
            result[str(key)] = value
        else:
            logger.warning("忽略不支持的 metadata 字段 %s（类型 %s）", key, type(value).__name__)
    return result


class VectorStore:
    def __init__(
        self,
        persist_dir: str | Path | None = None,
        collection_name: str | None = None,
        distance: str | None = None,
        client: Any | None = None,
    ) -> None:
        cfg = get_settings()
        raw_dir = persist_dir if persist_dir is not None else cfg.chroma_path
        self.persist_dir = str(Path(raw_dir).expanduser())
        self.collection_name = (collection_name or cfg.chroma_collection).strip()
        if not self.collection_name:
            raise VectorStoreError("CHROMA_COLLECTION_NAME 不能为空")
        self.distance = (distance or cfg.chroma_distance or "cosine").strip().lower()
        if self.distance not in _SUPPORTED_SPACES:
            raise VectorStoreError(
                f"不支持的 CHROMA_DISTANCE：{self.distance!r}（可选：cosine / l2 / ip）"
            )
        self._client = client
        self._collection: Any | None = None
        self._dim = 0
        self._version = 0
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # 客户端与集合
    # ------------------------------------------------------------------
    def _ensure_client(self) -> Any:
        if self._client is None:
            self._client = _get_chroma_client(self.persist_dir)
        return self._client

    def _get_collection(self, create: bool = False) -> Any | None:
        with self._lock:
            if self._collection is not None:
                return self._collection
            client = self._ensure_client()
            try:
                if create:
                    collection = client.get_or_create_collection(
                        name=self.collection_name,
                        metadata={"hnsw:space": self.distance},
                    )
                else:
                    collection = client.get_collection(name=self.collection_name)
            except Exception as exc:  # noqa: BLE001
                if not create:
                    try:
                        from chromadb.errors import NotFoundError
                    except Exception:  # noqa: BLE001
                        NotFoundError = ()  # type: ignore[assignment]
                    if isinstance(exc, NotFoundError):
                        logger.debug("Chroma 集合 %s 尚未创建", self.collection_name)
                        return None
                logger.exception("获取/创建 Chroma 集合失败：%s", self.collection_name)
                raise VectorStoreError(
                    f"Chroma 集合不可用（{self.collection_name}）：{exc}"
                ) from exc

            space = (
                ((getattr(collection, "configuration", None) or {}).get("hnsw") or {}).get("space")
            )
            if space and space != self.distance:
                logger.warning(
                    "Chroma 集合 %s 已存在且距离度量为 %s，与配置 %s 不一致，将沿用已有配置",
                    self.collection_name,
                    space,
                    self.distance,
                )
            self._collection = collection
            return collection

    def _resolve_collection_dim(self, collection: Any) -> int:
        if self._dim:
            return self._dim
        try:
            peek = collection.peek(limit=1)
            embeddings = peek.get("embeddings")
            if embeddings is not None and len(embeddings) > 0:
                self._dim = int(np.asarray(embeddings[0], dtype=np.float32).reshape(-1).shape[0])
        except Exception as exc:  # noqa: BLE001
            logger.debug("无法从集合推断向量维度：%s", exc)
        return self._dim

    # ------------------------------------------------------------------
    # 基础属性
    # ------------------------------------------------------------------
    @property
    def dim(self) -> int:
        with self._lock:
            if self._dim:
                return self._dim
            collection = self._get_collection(create=False)
            if collection is None:
                return 0
            return self._resolve_collection_dim(collection)

    @property
    def version(self) -> int:
        """集合变更版本号：写入/删除/清空/同步后递增，用于 BM25 等派生索引感知同步。"""
        with self._lock:
            return self._version

    def _bump_version(self) -> None:
        with self._lock:
            self._version += 1

    def count(self) -> int:
        with self._lock:
            collection = self._get_collection(create=False)
            if collection is None:
                return 0
            try:
                return int(collection.count())
            except Exception as exc:  # noqa: BLE001
                logger.exception("读取 Chroma 集合数量失败：%s", self.collection_name)
                raise VectorStoreError(f"读取向量数量失败：{exc}") from exc

    def __len__(self) -> int:
        return self.count()

    def list_documents(self) -> list[RetrievedDocument]:
        """导出集合内全部文档（content + metadata），用于 BM25 索引构建/重建。"""
        with self._lock:
            collection = self._get_collection(create=False)
            if collection is None:
                return []
            try:
                total = int(collection.count())
                if total == 0:
                    return []
                documents: list[RetrievedDocument] = []
                offset = 0
                batch = _DELETE_BATCH_SIZE
                while offset < total:
                    result = collection.get(
                        limit=min(batch, total - offset),
                        offset=offset,
                        include=["documents", "metadatas"],
                    )
                    ids = result.get("ids") or []
                    if not ids:
                        break
                    raw_docs = result.get("documents") or []
                    raw_metas = result.get("metadatas") or []
                    for idx, raw_id in enumerate(ids):
                        content = (
                            raw_docs[idx]
                            if idx < len(raw_docs) and raw_docs[idx] is not None
                            else ""
                        )
                        metadata = (
                            dict(raw_metas[idx])
                            if idx < len(raw_metas) and raw_metas[idx]
                            else {}
                        )
                        documents.append(
                            RetrievedDocument(
                                id=str(raw_id),
                                content=str(content),
                                metadata=metadata,
                            )
                        )
                    offset += len(ids)
                return documents
            except Exception as exc:  # noqa: BLE001
                logger.exception("Chroma 导出文档失败：%s", self.collection_name)
                raise VectorStoreError(f"导出向量文档失败：{exc}") from exc

    # ------------------------------------------------------------------
    # 写入 / 更新
    # ------------------------------------------------------------------
    def _coerce_records(self, entries: Iterable[VectorRecord | tuple]) -> list[VectorRecord]:
        records: list[VectorRecord] = []
        skipped = 0
        for entry in entries:
            if isinstance(entry, VectorRecord):
                record = entry
            else:
                try:
                    chunk_id, document_id, vector = entry  # type: ignore[misc]
                except (TypeError, ValueError):
                    skipped += 1
                    logger.warning("向量记录格式无效，已跳过：%r", entry)
                    continue
                record = VectorRecord(id=chunk_id, document_id=int(document_id), vector=vector)

            raw_id = record.id
            if raw_id is None:
                skipped += 1
                logger.warning("向量记录缺少 id，已跳过")
                continue
            record_id = str(raw_id).strip()
            if not record_id:
                skipped += 1
                logger.warning("向量记录 id 为空，已跳过")
                continue

            vector = np.asarray(record.vector, dtype=np.float32).reshape(-1)
            if vector.size == 0:
                skipped += 1
                logger.warning("向量记录 %s 为空向量，已跳过", record_id)
                continue
            if not np.all(np.isfinite(vector)):
                raise VectorStoreError(f"向量记录 {record_id} 包含 NaN/Inf")

            metadata = _sanitize_metadata(record.metadata)
            document_id = metadata.get("document_id", record.document_id)
            try:
                document_id = int(document_id)
            except (TypeError, ValueError) as exc:
                raise VectorStoreError(f"向量记录 {record_id} 的 document_id 无效：{document_id!r}") from exc
            metadata["document_id"] = document_id
            records.append(
                VectorRecord(
                    id=record_id,
                    document_id=document_id,
                    vector=vector,
                    content=str(record.content or ""),
                    metadata=metadata,
                )
            )

        if skipped:
            logger.warning("已跳过 %d 条无效向量记录", skipped)
        return records

    @staticmethod
    def _dedupe_records(records: list[VectorRecord]) -> list[VectorRecord]:
        unique: dict[str, VectorRecord] = {}
        duplicates = 0
        for record in records:
            if record.id in unique:
                duplicates += 1
            unique[record.id] = record
        if duplicates:
            logger.warning("写入批次包含 %d 个重复 ID，按后出现的记录覆盖", duplicates)
        return list(unique.values())

    def upsert(self, entries: Iterable[VectorRecord | tuple]) -> int:
        records = self._coerce_records(entries)
        if not records:
            logger.debug("upsert：无向量可写入（collection=%s）", self.collection_name)
            return 0
        records = self._dedupe_records(records)

        with self._lock:
            collection = self._get_collection(create=True)
            expected_dim = self._resolve_collection_dim(collection)
            batch_dim = int(records[0].vector.shape[0])
            if expected_dim and batch_dim != expected_dim:
                logger.error(
                    "向量维度不匹配：集合 %s 期望 %d，实际 %d",
                    self.collection_name,
                    expected_dim,
                    batch_dim,
                )
                raise VectorStoreError(
                    f"向量维度不匹配：期望 {expected_dim}，实际 {batch_dim}"
                    f"（collection={self.collection_name}）"
                )
            for record in records:
                if int(record.vector.shape[0]) != batch_dim:
                    raise VectorStoreError(
                        f"同一批次向量维度不一致：{record.id} 为 {record.vector.shape[0]}，"
                        f"首条为 {batch_dim}"
                    )

            try:
                collection.upsert(
                    ids=[record.id for record in records],
                    embeddings=[record.vector.tolist() for record in records],
                    documents=[record.content for record in records],
                    metadatas=[record.metadata for record in records],
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception(
                    "Chroma 写入失败（collection=%s，count=%d）",
                    self.collection_name,
                    len(records),
                )
                raise VectorStoreError(f"向量写入失败：{exc}") from exc

            self._dim = batch_dim
            self._bump_version()
            logger.info(
                "Chroma 写入/更新 %d 条向量（collection=%s）",
                len(records),
                self.collection_name,
            )
            return len(records)

    def add(self, entries: Iterable[VectorRecord | tuple]) -> int:
        """兼容旧接口：等价于 upsert。"""
        return self.upsert(entries)

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    def _distance_to_score(self, distance: float) -> float:
        if self.distance == "l2":
            return 1.0 / (1.0 + max(0.0, float(distance)))
        return 1.0 - float(distance)

    def query(
        self,
        query_vector: np.ndarray | Sequence[float],
        top_k: int = 5,
        where: dict[str, Any] | None = None,
        where_document: dict[str, Any] | None = None,
        min_score: float | None = None,
    ) -> list[RetrievedDocument]:
        """向量相似度查询，返回统一的 RetrievedDocument 列表（按相似度降序）。

        ``dense_score`` 为相似度分值（cosine 下为 1 - distance）；``min_score`` 阈值在
        本阶段（Dense 召回排序后）过滤，不参与后续 BM25 / RRF 分值比较。
        """
        vector = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if vector.size == 0 or not np.all(np.isfinite(vector)):
            logger.warning("查询向量为空或包含 NaN/Inf，返回空结果")
            return []
        try:
            k = max(1, int(top_k))
        except (TypeError, ValueError):
            logger.warning("非法 top_k=%r，使用默认值 5", top_k)
            k = 5

        normalized_where = normalize_where(where)
        normalized_where_document = normalize_where(where_document)

        with self._lock:
            collection = self._get_collection(create=False)
            if collection is None:
                logger.info("Chroma 集合 %s 不存在，查询返回空结果", self.collection_name)
                return []
            expected_dim = self._resolve_collection_dim(collection)
            if expected_dim and vector.shape[0] != expected_dim:
                logger.warning(
                    "查询向量维度不匹配：集合 %s 期望 %d，实际 %d，返回空结果",
                    self.collection_name,
                    expected_dim,
                    vector.shape[0],
                )
                return []

            try:
                total = int(collection.count())
                if total == 0:
                    logger.debug("Chroma 集合 %s 为空，查询返回空结果", self.collection_name)
                    return []
                result = collection.query(
                    query_embeddings=[vector.tolist()],
                    n_results=min(k, total),
                    where=normalized_where,
                    where_document=normalized_where_document,
                    include=["documents", "metadatas", "distances"],
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception(
                    "Chroma 查询失败（collection=%s，top_k=%d，where=%s）",
                    self.collection_name,
                    k,
                    normalized_where,
                )
                raise VectorStoreError(f"向量查询失败：{exc}") from exc

        ids = (result.get("ids") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        hits: list[RetrievedDocument] = []
        for idx, raw_id in enumerate(ids):
            distance = distances[idx] if idx < len(distances) else None
            if distance is None:
                logger.warning("查询结果 %s 缺少 distance，已跳过", raw_id)
                continue
            try:
                distance_value = float(distance)
            except (TypeError, ValueError):
                logger.warning("查询结果 %s 的 distance 无效（%r），已跳过", raw_id, distance)
                continue
            score = self._distance_to_score(distance_value)
            if min_score is not None and score < float(min_score):
                continue
            metadata = dict(metadatas[idx]) if idx < len(metadatas) and metadatas[idx] else {}
            content = documents[idx] if idx < len(documents) and documents[idx] is not None else ""
            hits.append(
                RetrievedDocument(
                    id=str(raw_id),
                    content=str(content),
                    metadata=metadata,
                    dense_score=round(score, 4),
                    sources=("dense",),
                    distance=distance_value,
                )
            )
        return hits

    def search(
        self,
        query: np.ndarray,
        top_k: int = 5,
        min_score: float = 0.0,
        document_ids: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        """兼容第一阶段接口：返回 [(chunk_id, score)]，按相似度降序。"""
        where: dict[str, Any] | None = None
        if document_ids is not None:
            ids = [int(doc_id) for doc_id in document_ids]
            if not ids:
                return []
            where = {"document_id": {"$in": ids}}

        hits = self.query(query, top_k=top_k, where=where)
        results: list[tuple[int, float]] = []
        for hit in hits:
            if hit.score < min_score:
                continue
            try:
                chunk_id = int(hit.id)
            except ValueError:
                logger.warning("非整数向量 ID %s 无法映射为 chunk_id，已跳过", hit.id)
                continue
            results.append((chunk_id, round(float(hit.score), 4)))
        return results

    # ------------------------------------------------------------------
    # 删除
    # ------------------------------------------------------------------
    @staticmethod
    def _collect_existing_ids(collection: Any, ids: list[str] | None = None) -> list[str]:
        if ids is None:
            result = collection.get(include=[])
            return list(result.get("ids") or [])
        existing: list[str] = []
        for start in range(0, len(ids), _DELETE_BATCH_SIZE):
            batch = ids[start : start + _DELETE_BATCH_SIZE]
            result = collection.get(ids=batch, include=[])
            existing.extend(result.get("ids") or [])
        return existing

    @staticmethod
    def _delete_ids_internal(collection: Any, ids: list[str]) -> None:
        for start in range(0, len(ids), _DELETE_BATCH_SIZE):
            collection.delete(ids=ids[start : start + _DELETE_BATCH_SIZE])

    def delete_ids(self, ids: int | str | Iterable[int | str] | None) -> int:
        """按 ID（单个或列表）删除向量；无效/不存在的 ID 安全忽略。"""
        if ids is None:
            logger.debug("delete_ids：ids 为空，忽略")
            return 0
        if isinstance(ids, (str, int)):
            raw_ids: list[Any] = [ids]
        else:
            try:
                raw_ids = list(ids)
            except TypeError:
                logger.warning("delete_ids：ids 参数格式无效，忽略：%r", ids)
                return 0

        valid: list[str] = []
        seen: set[str] = set()
        invalid = 0
        for raw in raw_ids:
            if raw is None:
                invalid += 1
                continue
            record_id = str(raw).strip()
            if not record_id:
                invalid += 1
                continue
            if record_id not in seen:
                seen.add(record_id)
                valid.append(record_id)
        if invalid:
            logger.warning("delete_ids：忽略 %d 个无效 ID", invalid)
        if not valid:
            logger.debug("delete_ids：没有有效 ID")
            return 0

        with self._lock:
            collection = self._get_collection(create=False)
            if collection is None:
                logger.info("Chroma 集合 %s 不存在，删除跳过", self.collection_name)
                return 0
            try:
                existing = self._collect_existing_ids(collection, valid)
                missing = len(valid) - len(existing)
                if missing:
                    logger.info("delete_ids：%d 个 ID 不存在，已忽略", missing)
                if not existing:
                    return 0
                self._delete_ids_internal(collection, existing)
            except Exception as exc:  # noqa: BLE001
                logger.exception("Chroma 按 ID 删除失败（collection=%s）", self.collection_name)
                raise VectorStoreError(f"按 ID 删除向量失败：{exc}") from exc
            self._bump_version()
            logger.info("Chroma 按 ID 删除 %d 条向量（collection=%s）", len(existing), self.collection_name)
            return len(existing)

    def delete_by_metadata(self, where: dict[str, Any] | None) -> int:
        """按 metadata 条件删除向量（如 document_id、source）；空条件安全忽略。"""
        if not where or not isinstance(where, dict):
            logger.warning("delete_by_metadata：where 条件为空或格式无效，已忽略")
            return 0
        normalized = normalize_where(where)
        with self._lock:
            collection = self._get_collection(create=False)
            if collection is None:
                logger.info("Chroma 集合 %s 不存在，按 metadata 删除跳过", self.collection_name)
                return 0
            try:
                result = collection.get(where=normalized, include=[])
                ids = list(result.get("ids") or [])
                if not ids:
                    logger.info("delete_by_metadata：未匹配到向量：%s", where)
                    return 0
                self._delete_ids_internal(collection, ids)
            except Exception as exc:  # noqa: BLE001
                logger.exception(
                    "Chroma 按 metadata 删除失败（collection=%s，where=%s）",
                    self.collection_name,
                    where,
                )
                raise VectorStoreError(f"按 metadata 删除向量失败：{exc}") from exc
            self._bump_version()
            logger.info(
                "Chroma 按 metadata 删除 %d 条向量（collection=%s，where=%s）",
                len(ids),
                self.collection_name,
                where,
            )
            return len(ids)

    def remove_document(self, document_id: int) -> int:
        return self.delete_by_metadata({"document_id": int(document_id)})

    def remove_chunk(self, chunk_id: int | str) -> int:
        return self.delete_ids([chunk_id])

    # ------------------------------------------------------------------
    # 清空 / 全量加载 / 增量同步
    # ------------------------------------------------------------------
    def clear(self) -> None:
        with self._lock:
            client = self._ensure_client()
            collection = self._get_collection(create=False)
            if collection is None:
                logger.debug("Chroma 集合 %s 不存在，clear 无需操作", self.collection_name)
                return
            try:
                client.delete_collection(name=self.collection_name)
            except Exception as exc:  # noqa: BLE001
                logger.exception("清空 Chroma 集合失败：%s", self.collection_name)
                raise VectorStoreError(f"清空向量集合失败：{exc}") from exc
            self._collection = None
            self._dim = 0
            self._bump_version()
            logger.info("Chroma 集合 %s 已清空", self.collection_name)

    def load(self, entries: Iterable[VectorRecord | tuple]) -> int:
        """兼容旧接口：用给定记录全量替换集合内容。"""
        records = self._coerce_records(entries)
        with self._lock:
            self.clear()
            return self.upsert(records)

    def sync(self, entries: Iterable[VectorRecord | tuple]) -> int:
        """以给定记录为准同步集合：补齐缺失 ID、清理陈旧 ID，返回期望记录总数。"""
        records = self._dedupe_records(self._coerce_records(entries))
        with self._lock:
            collection = self._get_collection(create=True)
            existing_ids = set(self._collect_existing_ids(collection))
            desired_ids = {record.id for record in records}
            stale_ids = sorted(existing_ids - desired_ids)
            if stale_ids:
                try:
                    self._delete_ids_internal(collection, stale_ids)
                except Exception as exc:  # noqa: BLE001
                    logger.exception("同步时清理陈旧向量失败（collection=%s）", self.collection_name)
                    raise VectorStoreError(f"清理陈旧向量失败：{exc}") from exc
                self._bump_version()
            missing = [record for record in records if record.id not in existing_ids]
            inserted = self.upsert(missing) if missing else 0
            logger.info(
                "Chroma 同步完成：新增 %d，清理陈旧 %d，当前期望 %d 条（collection=%s）",
                inserted,
                len(stale_ids),
                len(records),
                self.collection_name,
            )
            return len(records)


# 全局单例：构造时不做 IO，首次向量操作时懒加载 Chroma 客户端与集合
vector_store = VectorStore()
